"""Score three complete analytical chemistry task families with ChemBench 0.3.0."""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
from chembench.prompter import CompletionPrompter, PrompterPipeline
from chembench.task import Task
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines import tokenizer_path
from evaluate import evaluation_lock
from sources import CACHE, CHEM


FAMILIES = {"molecular_structure": 17, "number_1h_nmr_shifts": 50, "xray_crystallography": 11}


def tasks():
    selected = []
    for row in pq.read_table(CACHE / "eval/cb_analytical_chemistry.parquet").to_pylist():
        if row["name"] not in FAMILIES:
            continue
        examples = []
        for raw in row["examples"]:
            ex = {"input": raw["input"]}
            if raw["target"] is not None:
                ex["target"] = raw["target"]
            if raw["target_scores"] is not None:
                ex["target_scores"] = json.loads(raw["target_scores"])
            examples.append(ex)
        selected.append(Task(examples=examples, **{k: row[k] for k in
                             ("name", "description", "keywords", "metrics", "preferred_score", "uuid")}))
    selected.sort(key=lambda t: t._uuid)
    if len({t._uuid for t in selected}) != 78 or any(sum(t._name == n for t in selected) != c for n, c in FAMILIES.items()):
        raise ValueError("Analytical chemistry panel differs from the pinned snapshot")
    return selected


class LocalGeneration:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path(path), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16).cuda().eval()

    @torch.inference_mode()
    def generate(self, prompts, **kwargs):
        responses = []
        for messages in prompts:
            text = "\n".join(m["content"] for m in messages)
            inputs = self.tokenizer(text, return_tensors="pt", return_token_type_ids=False).to("cuda")
            length = inputs.input_ids.shape[1]
            if length + 32 > 2048:
                raise ValueError("Prompt exceeds the preregistered context")
            ids = self.model.generate(**inputs, max_new_tokens=32, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
            result = self.tokenizer.decode(ids[0, length:], skip_special_tokens=True)
            responses.append({"role": "assistant", "content": result})
        return responses


def prompter_for(transport):
    config = PrompterPipeline()
    for key, value in (("llm_refusal", "keyword"), ("llm_refusal_retries", 0), ("llm_extractor_max_tokens", 32)):
        config.add_arg(key, value)
    prompter = CompletionPrompter("local/transformers", pipeline=config)
    prompter.model = transport
    prompter.llm_extractor.model = transport
    return prompter


def run(path, output):
    selected = tasks()
    prompter = prompter_for(LocalGeneration(path))
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    with (output/"chembench-analytical-items.jsonl").open("w", encoding="utf-8") as file:
        for task in selected:
            report = prompter.report(task, model_kwargs={"temperature": 0, "max_tokens": 32})
            result = report.results[0]
            correct = result["metrics"].get("all_correct")
            error = result["metrics"].get("mae")
            correct = bool(correct) if isinstance(correct, (float, int, bool)) and math.isfinite(correct) else False
            mae = float(error) if task._preferred_score == "mae" and isinstance(error, (float, int)) and math.isfinite(error) else None
            row = dict(uuid=task._uuid, family=task._name, all_correct=correct, numeric_absolute_error=mae,
                       parsed_output=result.get("parsed_output"), self_extraction=result.get("llm_extraction", False),
                       refusal=result["triggered_refusal"], completion=result["completion"])
            if isinstance(row["parsed_output"], float) and not math.isfinite(row["parsed_output"]):
                row["parsed_output"] = None
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + "\n")
            file.flush()
            rows.append(row)
    family = defaultdict(list)
    for r in rows:
        family[r["family"]].append(r)
    numeric = [r["numeric_absolute_error"] for r in rows if r["numeric_absolute_error"] is not None]
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        with file.open("rb") as f:
            weights[file.name] = hashlib.file_digest(f, "sha256").hexdigest()
    result = dict(protocol="chembench-0.3.0-completion-analytical-78-v1", dataset_revision=CHEM,
        package=importlib.metadata.version("chembench"), panel_sha256=hashlib.sha256("\n".join(t._uuid for t in selected).encode()).hexdigest(),
        weights=weights, generation="greedy 32 new tokens; local self-extraction; keyword refusal detection, no retries",
        total=len(rows), correct=sum(r["all_correct"] for r in rows),
        by_family={n:dict(total=len(rs),correct=sum(r["all_correct"] for r in rs)) for n,rs in family.items()},
        self_extractions=sum(r["self_extraction"] for r in rows),refusals=sum(r["refusal"] for r in rows),
        numeric_parsed=len(numeric),numeric_mae_on_parsed=statistics.mean(numeric) if numeric else None)
    (output/"chembench-analytical-scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(result,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with evaluation_lock():
        run(a.model,a.out)
