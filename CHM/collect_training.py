"""Collect verified Colab weights and metrics for each completed training stage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from run_curriculum import STAGES


def run(*args):
    subprocess.run([str(a) for a in args],check=True)


def await_stage(session,name,folder):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"metrics.jsonl"
    temp=folder/"metrics.download"
    remote="/content/vectaix/"+name+"/metrics.jsonl"
    while True:
        result=subprocess.run(["colab","download","-s",session,remote,str(temp)],capture_output=True)
        if result.returncode==0:
            raw=temp.read_bytes()
            if raw and not raw.endswith(b"\n"):
                time.sleep(5)
                continue
            events=[json.loads(s) for s in raw.splitlines()]
            temp.replace(path)
            init=next((e for e in events if e["event"]=="initialize"),None)
            final=next((e for e in reversed(events) if e["event"]=="checkpoint"),None)
            if init and final and final["step"]==init["steps"]:
                if final["tokens"]!=init["parent_tokens"]+final["step"]*init["batch_tokens"]:
                    raise ValueError("Training log token count mismatch")
                return final
        time.sleep(60)


def verify_model(path):
    expected={"config.json","generation_config.json","model.safetensors","progress.json",
              "special_tokens_map.json","tokenizer.json","tokenizer_config.json"}
    entries=[line.split(None,1) for line in (path/"SHA256SUMS").read_text().splitlines()]
    if len(entries)!=len(expected) or {name for _,name in entries}!=expected:
        raise ValueError(f"Incomplete or unexpected model manifest in {path}")
    for digest,name in entries:
        with (path/name).open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                raise ValueError(f"Digest mismatch: {path/name}")


def archive(folder,dest):
    run("rclone","copy",folder,dest,"--immutable","--transfers","3")
    run("rclone","check",folder,dest,"--one-way")


def archive_final_model(folder,dest,drive,step):
    staged=drive+f"/recovery-checkpoints/tpu-final-{step:06}-model.safetensors"
    result=subprocess.run(["rclone","lsjson",staged,"--stat","--hash"],capture_output=True,text=True)
    if result.returncode:
        archive(folder,dest)
        return
    info=json.loads(result.stdout)
    weight=folder/"model.safetensors"
    with weight.open("rb") as f:
        checksum=hashlib.file_digest(f,"md5").hexdigest()
    if info["Size"]!=weight.stat().st_size or info["Hashes"]["md5"]!=checksum:
        raise ValueError("Drive weight staging and verified Transformers export differ")
    run("rclone","copyto",staged,dest+"/model.safetensors","--immutable")
    run("rclone","copy",folder,dest,"--exclude","/model.safetensors","--immutable")
    run("rclone","check",folder,dest,"--one-way")


def single_file(src,dst):
    run("rclone","copyto",src,dst,"--immutable")
    remote_hash=subprocess.check_output(["rclone","md5sum",dst],text=True).split()[0]
    with src.open("rb") as stream:
        if hashlib.file_digest(stream,"md5").hexdigest()!=remote_hash:
            raise ValueError(f"Drive digest mismatch: {src.name}")


def archive_logs(folder,drive):
    target=drive+"/training-logs/"+folder.name
    filters=["--max-depth","1","--include","/metrics.jsonl","--include","/first-execution.jsonl",
             "--include","/export-parity.npz"]
    run("rclone","copy",folder,target,"--immutable",*filters)
    run("rclone","check",folder,target,"--one-way",*filters)


def final_receipt(stage, event):
    metrics = [json.loads(row) for row in (stage / "metrics.jsonl").read_bytes().splitlines()]
    final = next(row for row in reversed(metrics) if row["event"] == "checkpoint")
    return next(row for row in reversed(metrics) if row["event"] == event and row["step"] == final["step"])


def durable_file(stage, event, drive):
    receipt = final_receipt(stage, event)
    artifact = receipt["artifact"]
    if Path(artifact).name != artifact:
        raise ValueError("Invalid checkpoint artifact name")
    if receipt["storage"] == "workstation":
        file = Path("runs/recovery-mirror") / artifact
    else:
        file = Path(".cache/drive-checkpoints") / artifact
        file.parent.mkdir(parents=True, exist_ok=True)
        if not file.is_file():
            tmp = file.with_suffix(".download")
            run("rclone", "copyto", drive + "/recovery-checkpoints/" + artifact, tmp,
                "--multi-thread-streams", "8", "--multi-thread-cutoff", "32M")
            tmp.replace(file)
    with file.open("rb") as content:
        if file.stat().st_size != receipt["bytes"] or hashlib.file_digest(content, "md5").hexdigest() != receipt["md5"]:
            raise ValueError("Checkpoint artifact differs from the persisted receipt")
    return file


def archive_native(stage, file, drive):
    receipt = final_receipt(stage, "durable_checkpoint")
    target = drive + "/native/" + stage.name + "/latest.pkl"
    if receipt["storage"] == "private_drive":
        run("rclone", "copyto", drive + "/recovery-checkpoints/" + receipt["artifact"], target, "--immutable")
        remote_md5 = subprocess.check_output(["rclone", "md5sum", target], text=True).split()[0]
        if remote_md5 != receipt["md5"]:
            raise ValueError("Drive native copy differs from the trainer receipt")
    else:
        single_file(file, target)


def unpack(file, model, stage, step_name):
    model.parent.mkdir(parents=True, exist_ok=True)
    tmp = model.parent / (model.name + ".unpacking")
    tmp.mkdir(exist_ok=True)
    with tarfile.open(file) as tar:
        for member in tar:
            parts = member.name.rstrip("/").split("/")
            if parts == [step_name] and member.isdir():
                continue
            if len(parts) == 2 and parts[0] == step_name and Path(parts[1]).name == parts[1] and member.isfile():
                with (tmp / parts[1]).open("wb") as out:
                    shutil.copyfileobj(tar.extractfile(member), out, length=2**20)
            elif member.name == "export-parity.npz" and member.isfile():
                (stage / member.name).write_bytes(tar.extractfile(member).read())
            elif member.name != "metrics.jsonl" or not member.isfile():
                raise ValueError("Unexpected model archive member")
    verify_model(tmp)
    os.replace(tmp, model)


def main(session,drive):
    stages=["tpu-main",*(s[0] for s in STAGES)]
    transfers=[]
    with ThreadPoolExecutor(3) as workers:
        for name in stages:
            folder=Path("runs")/name
            receipt=await_stage(session,name,folder)
            step_name=f"hf-step-{receipt['step']:06}"
            final=name==stages[-1]
            model=Path("models/Vectaix-Chem-1B") if final else folder/step_name
            if not model.exists():
                unpack(durable_file(folder,"durable_export",drive),model,folder,step_name)
            verify_model(model)
            if json.loads((model/"progress.json").read_text())["tokens"]!=receipt["tokens"]:
                raise ValueError("Exported model lineage differs from runtime metrics")
            print(name,receipt["tokens"],model,flush=True)
            target=drive+("/models/Vectaix-Chem-1B" if final else "/checkpoints/"+name)
            if final:
                transfers.append(workers.submit(archive_final_model,model,target,drive,receipt["step"]))
            else:
                transfers.append(workers.submit(archive,model,target))
            transfers.append(workers.submit(archive_logs,folder,drive))
            if name in ("tpu-main","tpu-final"):
                native=folder/"native-final.pkl"
                if not native.exists():
                    os.link(durable_file(folder,"durable_checkpoint",drive),native)
                transfers.append(workers.submit(archive_native,folder,native,drive))
        for transfer in transfers:
            transfer.result()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--session",required=True)
    parser.add_argument("--drive",required=True)
    a=parser.parse_args()
    main(a.session,a.drive.rstrip("/"))
