"""Score preregistered Vectaix checkpoints inside a Colab evaluation worker."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
import transformers

from train_h100 import verify_hf_dir


PROJECT = "gdrive:Vectaix-Chem-1B"
RUN = PROJECT + "/runs/a100-scale-v1"
INPUTS = PROJECT + "/evaluation-inputs/scale-v1"
RESULTS = PROJECT + "/evaluation/scale-v1"
STEPS = (0, 200, 1000, 2000, 4000, 6000, 7630)
PANEL_CODE = "66d8e134668b03420e2515c8dc5fe26025563d95945232e2587497c3235a3bdf"
TEXT_EVAL = "f76f44831d5dc497f92d30696d33a19277fc6573825f6184ab50a32ce4a6d90b"


def rclone(*args):
    subprocess.run(["rclone", *map(str, args), "--log-level", "ERROR"], check=True)


def fetch_verified(name, local, digest):
    rclone("copyto", INPUTS + "/" + name, local)
    with Path(local).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Evaluation source digest mismatch: {name}")


def prepare_panel():
    from zipfile import ZipFile

    fetch_verified(f"panel-code-{PANEL_CODE[:12]}.zip", "panel-code.zip", PANEL_CODE)
    with ZipFile("panel-code.zip") as archive:
        for name in ("validation_passages.py", "research/primary-text-overlap.json"):
            archive.extract(name)
    fetch_verified(f"text_eval-{TEXT_EVAL}.py", "text_eval.py", TEXT_EVAL)
    rclone("copyto", INPUTS + "/primary-panel.json", "primary-panel.json")


def score(step, final):
    name = f"hf-step-{step:06d}"
    source = RUN + "/" + name if step else PROJECT + "/models/Vectaix-Chem-1B"
    model = Path(name if step else "parent")
    rclone("copy", source, model, "--transfers", "4", "--drive-chunk-size", "64M")
    verify_hf_dir(model)
    progress = json.loads((model/"progress.json").read_bytes())
    tokens = 243982336 + step * 262144
    if progress["tokens"] != tokens or (step and progress["step"] != step):
        raise ValueError(f"Checkpoint identity mismatch in {source}")
    sha = next(line.split()[0] for line in (model/"SHA256SUMS").read_text().splitlines()
               if line.split()[1] == "model.safetensors")
    out = Path("scores") / f"step-{step:06d}"
    out.mkdir(parents=True, exist_ok=True)
    target = RESULTS + "/" + out.name
    commands = [["text_eval.py", "--primary-panel", "primary-panel.json"]]
    if final:
        commands.extend([["evaluate.py"], ["qm9_eval.py", "score"], ["harness_eval.py"],
                         ["chinese_chemistry_eval.py", "score"], ["chembench_eval.py"]])
    for command in commands:
        subprocess.run([sys.executable, "-u", *command, "--model", str(model), "--out", str(out)], check=True)
        rclone("copy", out, target, "--exclude", "*.partial")
    panel = json.loads((out/"text-scores.json").read_bytes())
    reference = json.loads(Path("research/primary-text-overlap.json").read_bytes())
    if panel["weights"] != [["model.safetensors", sha]] or panel["panel_sha256"] != reference["panel_sha256"]:
        raise ValueError("Reported model or panel differs from its manifest")
    identity = dict(step=step, tokens=tokens, source=source, weights_sha256=sha, confirmed_benchmarks=final,
                    panel=panel["groups"]["all"], torch=torch.__version__, transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(0))
    path = out/"evaluation-identity.json"
    path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    rclone("copyto", path, target + "/" + path.name)
    print(json.dumps(identity), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", type=int, choices=STEPS, required=True)
    parser.add_argument("--final-benchmarks", action="store_true")
    args = parser.parse_args()
    if args.final_benchmarks and args.steps != [7630]:
        parser.error("The confirmatory benchmark run is fixed to step 7630")
    prepare_panel()
    for step in args.steps:
        score(step, args.final_benchmarks)
