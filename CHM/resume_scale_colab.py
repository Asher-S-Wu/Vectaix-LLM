"""Run with colab exec on a replacement GPU after the previous trainer has stopped."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile


PROJECT = "gdrive:Vectaix-Chem-1B"
RUN = PROJECT + "/runs/a100-scale-v1"
SOURCE_SHA = "365bf847ebc0b0c073c44bcb665bdf6aa38b2d4b543c6f4440947e6b5af7e557"
TRAINER_SHA = "befef91ce5da33ff053c421763789f7fc4fd5ede85c96d1ac97437358cd4e173"
CONTENT = Path("/content")


def copy_file(src, dst):
    subprocess.run(["rclone", "copyto", src, str(dst), "--drive-chunk-size", "64M",
                    "--log-level", "ERROR"], check=True)


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def corpus(name):
    folder = CONTENT/"data_local"/name
    folder.mkdir(parents=True, exist_ok=True)
    src = f"{PROJECT}/corpora/{name}"
    copy_file(src + "/manifest.json", folder/"manifest.json")
    manifest = json.loads((folder/"manifest.json").read_bytes())
    if name == "h100-scale-v1":
        files = {s["file"]: s["sha256"] for s in manifest["shards"]}
        files["val.bin"] = manifest["val_sha256"]
    else:
        files = {n: manifest["sha256"][n] for n in ("train.bin", "val.bin")}
    command = ["rclone", "copy", src, str(folder), "--transfers", "8", "--log-level", "ERROR"]
    for n in files:
        command += ["--include", "/" + n]
    subprocess.run(command, check=True)
    for n, sha in files.items():
        verify(folder/n, sha)
    print("Verified corpus", name, len(files), flush=True)


def resume():
    config = Path.home()/".config/rclone/rclone.conf"
    config.parent.mkdir(parents=True, exist_ok=True)
    uploaded = CONTENT/"rclone.conf"
    if uploaded.is_file():
        uploaded.chmod(0o600)
        uploaded.replace(config)
    if not shutil.which("rclone"):
        subprocess.run(["apt-get", "-qq", "update"], check=True)
        subprocess.run(["apt-get", "-qq", "-y", "install", "rclone"], check=True)
    probe = subprocess.check_output([sys.executable, "-c",
        "import torch; assert torch.cuda.is_bf16_supported(including_emulation=False); "
        "print(torch.cuda.get_device_properties(0).total_memory)"], text=True)
    memory = int(probe.strip())
    micro = 8 if memory >= 75 * 1024**3 else 4
    if memory < 38 * 1024**3:
        raise RuntimeError("This resume configuration requires a 40 GB or larger GPU")
    if shutil.disk_usage(CONTENT).free < 60 * 1024**3:
        raise RuntimeError("The training run requires 60 GiB of available VM storage")
    work = CONTENT/"vectaix"
    work.mkdir(exist_ok=True)
    archive = work/"scale-source.zip"
    copy_file(PROJECT + "/reproducibility/a100-scale-v1-source-" + SOURCE_SHA[:12] + ".zip", archive)
    verify(archive, SOURCE_SHA)
    with ZipFile(archive) as z:
        (work/"test_scale_resume.py").write_bytes(z.read("resume/test_scale_resume.py"))
    trainer = work/"train_h100.py"
    copy_file(PROJECT + "/reproducibility/train_h100-" + TRAINER_SHA + ".py", trainer)
    verify(trainer, TRAINER_SHA)
    parent = CONTENT/"parent_model"
    subprocess.run(["rclone", "copy", PROJECT + "/models/Vectaix-Chem-1B", str(parent),
                    "--transfers", "4", "--log-level", "ERROR"], check=True)
    names = ("h100-scale-v1", "stage1", "specialist", "extension", "papers", "curriculum", "domain")
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(corpus, names))
    out = CONTENT/"runs/a100-scale-v1"
    out.mkdir(parents=True, exist_ok=True)
    copy_file(RUN + "/latest.pt", out/"latest.pt")
    copy_file(RUN + "/metrics.jsonl", out/"metrics.jsonl")
    subprocess.run([sys.executable, "-m", "unittest", "-v", "test_scale_resume"], cwd=work, check=True)
    cmd = [sys.executable, "-u", str(work/"train_h100.py"), "--resume", "--parent-hf", str(parent),
           "--data-root", str(CONTENT/"data_local"), "--out", str(out), "--rclone-out", RUN,
           "--length", "2048", "--micro", str(micro), "--accum", str(128 // micro), "--steps", "7630",
           "--lr", "3e-4", "--warmup", "200", "--new-ratio", "0.8", "--seed", "20261130",
           "--val-blocks", "64", "--log-every", "10", "--save-every", "200"]
    with (out.parent/"a100-scale-v1.log").open("a", encoding="utf-8") as log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError(f"Training exited with status {process.returncode}")


if __name__ == "__main__":
    resume()
