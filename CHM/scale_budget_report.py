"""Compare the preregistered Colab checkpoints on the same evaluation passages."""
import argparse
import json
import math
import subprocess

import numpy as np

from budget_curve import summarize


PROJECT = "gdrive:Vectaix-Chem-1B"
RESULTS = PROJECT + "/evaluation/scale-v1"
STEPS = (0, 200, 1000, 2000, 4000, 6000, 7630)
PANEL_SHA = "a329afde3bf10feeca48802c062cf90ed26cd262315999215cf592ba002d4f2c"


def read(path):
    return subprocess.check_output(["rclone", "cat", path, "--log-level", "ERROR"])


def load_step(step):
    folder = RESULTS + f"/step-{step:06d}"
    identity = json.loads(read(folder + "/evaluation-identity.json"))
    score = json.loads(read(folder + "/text-scores.json"))
    rows = sorted((json.loads(line) for line in read(folder + "/text-passages.jsonl").splitlines()),
                  key=lambda row: (row["family"], row["id"]))
    keys = [(r["family"], r["id"], r["bytes"]) for r in rows]
    nll = np.array([r["nll"] for r in rows], dtype=np.float64)
    tokens = 243982336 + step * 262144
    digest = identity["weights_sha256"]
    if (identity["step"] != step or identity["tokens"] != tokens or score["panel_sha256"] != PANEL_SHA
            or score["weights"] != [["model.safetensors", digest]] or len(set(k[:2] for k in keys)) != 531
            or len(keys) != 531 or sum(k[2] for k in keys) != 225187 or not np.isfinite(nll).all()
            or not math.isclose(nll.sum() / (math.log(2) * 225187), score["groups"]["all"]["bits_per_byte"])):
        raise ValueError(f"Misaligned model, passages or scores at step {step}")
    return tokens, keys, nll, identity["source"], digest


def paired_change(keys, nll, labels):
    sizes = np.array([k[2] for k in keys])
    families = np.array([k[0] for k in keys])
    groups = [np.flatnonzero(families == family) for family in sorted(set(families))]
    changes = nll[1:] - nll[0]
    estimates = changes.sum(1) / (math.log(2) * sizes.sum())
    rng = np.random.default_rng(41702)
    replicates = []
    for _ in range(2000):
        sample = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        replicates.append(changes[:, sample].sum(1) / (math.log(2) * sizes[sample].sum()))
    intervals = np.quantile(replicates, [0.025, 0.975], axis=0).T
    return {str(label): {"bits_per_byte_minus_parent": float(delta), "paired_percentile_95": ci.tolist()}
            for label, delta, ci in zip(labels, estimates, intervals, strict=True)}


def report(last_step):
    steps = STEPS[:STEPS.index(last_step) + 1]
    runs = [load_step(s) for s in steps]
    keys = runs[0][1]
    if any(r[1] != keys for r in runs):
        raise ValueError("Passage identities or byte counts differ between models")
    audit = json.loads(read(PROJECT + "/evaluation-inputs/scale-v1/primary-panel-scale-overlap.json"))
    excluded = set(map(tuple, audit["exclude"]))
    clean = [i for i, k in enumerate(keys) if k[:2] not in excluded]
    if (audit["panel_sha256"] != PANEL_SHA or len(clean) != audit["clean_passages"]
            or len(clean) + len(excluded) != len(keys)):
        raise ValueError("Training overlap audit and evaluation panel differ")
    tokens = np.array([r[0] for r in runs])
    nll = np.array([r[2] for r in runs])
    result = dict(steps=steps, panel_sha256=PANEL_SHA, corpus_manifest_sha256=audit["corpus_manifest_sha256"],
                  training_docs_scanned=audit["train_documents"], excluded=sorted(excluded))
    for name, indices in (("all_passages", list(range(len(keys)))), ("unmatched_passages", clean)):
        selected = [keys[i] for i in indices]
        losses = nll[:, indices]
        summary = {"passages": len(selected), "bytes": sum(k[2] for k in selected),
                   "paired_change": paired_change(selected, losses, steps[1:])}
        if last_step == STEPS[-1]:
            summary.update(summarize([f"step-{s:06d}" for s in steps], runs, tokens, selected, losses))
        result[name] = summary
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    subprocess.run(["rclone", "rcat", RESULTS + f"/budget-through-{last_step:06d}.json", "--log-level", "ERROR"],
                   input=content.encode(), check=True)
    print(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, required=True, choices=STEPS[1:])
    report(parser.parse_args().through)
