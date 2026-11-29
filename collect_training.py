"""Collect verified Colab weights and metrics for each completed training stage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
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
    manifest=(path/"SHA256SUMS").read_text().splitlines()
    for line in manifest:
        digest,name=line.split(None,1)
        with (path/name).open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                raise ValueError(f"Digest mismatch: {path/name}")


def archive(folder,dest):
    run("rclone","copy",folder,dest,"--immutable","--transfers","3")
    run("rclone","check",folder,dest,"--one-way")


def single_file(src,dst):
    run("rclone","copyto",src,dst,"--immutable")
    remote_hash=subprocess.check_output(["rclone","md5sum",dst],text=True).split()[0]
    with src.open("rb") as stream:
        if hashlib.file_digest(stream,"md5").hexdigest()!=remote_hash:
            raise ValueError(f"Drive digest mismatch: {src.name}")


def main(session,drive):
    stages=["tpu-main",*(s[0] for s in STAGES)]
    transfers=[]
    with ThreadPoolExecutor(3) as workers:
        for name in stages:
            folder=Path("runs")/name
            receipt=await_stage(session,name,folder)
            remote="/content/vectaix/"+name
            step_name=f"hf-step-{receipt['step']:06}"
            final=name==stages[-1]
            model=Path("models/Vectaix-Chem-1B") if final else folder/step_name
            if not model.exists():
                run(sys.executable,"colab_io.py",session,"model",remote+"/"+step_name,model)
            verify_model(model)
            if json.loads((model/"progress.json").read_text())["tokens"]!=receipt["tokens"]:
                raise ValueError("Exported model lineage differs from runtime metrics")
            print(name,receipt["tokens"],model,flush=True)
            target=drive+("/models/Vectaix-Chem-1B" if final else "/checkpoints/"+name)
            transfers.append(workers.submit(archive,model,target))
            transfers.append(workers.submit(single_file,folder/"metrics.jsonl",drive+"/training-logs/"+name+"/metrics.jsonl"))
            if name!="tpu-main":
                probe=folder/"export-parity.npz"
                run("colab","download","-s",session,remote+"/export-parity.npz",probe)
                transfers.append(workers.submit(single_file,probe,drive+"/training-logs/"+name+"/export-parity.npz"))
            if name in ("tpu-main","tpu-final"):
                native=folder/"native-final.pkl"
                if not native.exists():
                    run(sys.executable,"colab_io.py",session,"pull",remote+"/latest.pkl",native)
                transfers.append(workers.submit(single_file,native,drive+"/native/"+name+"/latest.pkl"))
        for transfer in transfers:
            transfer.result()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--session",required=True)
    parser.add_argument("--drive",required=True)
    a=parser.parse_args()
    main(a.session,a.drive.rstrip("/"))
