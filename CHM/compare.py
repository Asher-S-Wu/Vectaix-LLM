"""Audit paired benchmark records and compare chemical accuracy with parameter cost."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

TASKS = ("MMLU/college_chemistry", "MMLU/high_school_chemistry", "ChemBench-SC/micro", "ARC-Challenge")


def read(path):
    result = json.loads((path / "scores.json").read_text(encoding="utf-8"))
    if result["diagnostics_only"]:
        raise ValueError("A diagnostic subset cannot be compared with a full run.")
    with (path / "predictions.jsonl").open(encoding="utf-8") as stream:
        items = [json.loads(line) for line in stream]
    keys = [(r["subject"], r["id"], r["gold"], r["options"]) for r in items]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate item IDs")
    outcomes = {}
    for task in TASKS:
        subset = [r for r in items if r["subject"] == task or
                  (task == "ChemBench-SC/micro" and r["subject"].startswith("ChemBench-SC/"))]
        correct = np.array([r["predicted"] == r["gold"] for r in subset], dtype=int)
        score = result["scores"][task]
        if len(correct) != score["total"] or correct.sum() != score["correct"] or not np.isclose(correct.mean(), score["accuracy"]):
            raise ValueError(f"Incorrect summary in {path} for {task}")
        outcomes[task] = correct
    return result, keys, outcomes


def compare(candidate, out, references=None):
    out.mkdir(parents=True, exist_ok=True)
    if references is None:
        names = ("SmolLM2-135M", "Qwen2.5-0.5B", "Qwen3-0.6B-Base", "pythia-1b", "galactica-1.3b")
        references = [Path("runs/eval") / name for name in names]
    paths = [candidate, *references]
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Each run needs a distinct name in the comparison table")
    runs = [read(p) for p in paths]
    first, keys, measured = runs[0]
    rng = np.random.default_rng(3407)
    rows, pairs = [], []
    for path, (result, other_keys, outcomes) in zip(paths, runs):
        if other_keys != keys or result["protocol"] != first["protocol"]:
            raise ValueError("The evaluated items, option order metadata, or protocol differ.")
        row = {"run": path.name, "parameters":result["parameters"]}
        row.update({k:round(100*v.mean(), 3) for k,v in outcomes.items()})
        row["batch1_seconds_128_to_160"] = result["inference_cost"]["median_seconds"]
        row["inference_device"] = result["inference_cost"]["gpu"]
        rows.append(row)
        if path == candidate:
            continue
        for task in TASKS:
            diff = measured[task] - outcomes[task]
            same = (diff == 0).sum()
            wins = (diff == 1).sum()
            losses = (diff == -1).sum()
            counts = rng.multinomial(len(diff), np.array([wins,losses,same])/len(diff), size=10000)
            ci = np.quantile((counts[:,0]-counts[:,1])/len(diff), [.025,.975])
            pairs.append(dict(reference=path.name, task=task, wins=int(wins), losses=int(losses), ties=int(same),
                              delta_percentage_points=round(100*diff.mean(),3), paired_bootstrap95_pp=(100*ci).round(3).tolist()))
    for row in rows:
        row["dominated_on_size_and_ChemBench_SC_by"] = ", ".join(
            other["run"] for other in rows if other["parameters"] <= row["parameters"]
            and other["ChemBench-SC/micro"] >= row["ChemBench-SC/micro"]
            and (other["parameters"] < row["parameters"] or other["ChemBench-SC/micro"] > row["ChemBench-SC/micro"]))
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "paired-differences.json").write_text(json.dumps(pairs,indent=2),encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--references", nargs="+", type=Path, help="Full reference runs to compare with the candidate")
    args = parser.parse_args()
    compare(args.candidate,args.out,args.references)
