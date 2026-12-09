"""Frozen zero-shot comparisons for base models; no network calls or decoding heuristics."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import time

import pyarrow.parquet as pq
import torch
from filelock import FileLock
from transformers import AutoModelForCausalLM, AutoTokenizer

from sources import CACHE, SCHOOL
from baselines import tokenizer_path

CHEMBENCH_FIELDS = ("analytical_chemistry", "general_chemistry", "inorganic_chemistry", "materials_science", "organic_chemistry", "physical_chemistry")
PROTOCOL = "v1-zero-shot-letter-loglikelihood"


def evaluation_lock():
    return FileLock(CACHE/"evaluation-gpu.lock")


def weight_digests(model):
    weights=[*model.glob("*.safetensors"),*model.glob("pytorch_model*.bin")]
    if not weights:
        raise FileNotFoundError(f"No model weight files in {model}")
    identity=[]
    for path in sorted(weights):
        with path.open("rb") as stream:
            identity.append([path.name, hashlib.file_digest(stream,"sha256").hexdigest()])
    return identity


def questions():
    base = CACHE / "eval"
    for subject in SCHOOL:
        for i, row in enumerate(pq.read_table(base / f"mmlu_{subject}_test.parquet").to_pylist()):
            yield "MMLU/" + subject, str(i), row["question"], row["choices"], row["answer"]
    for row in pq.read_table(base / "arc_test.parquet").to_pylist():
        opts = row["choices"]
        yield "ARC-Challenge", row["id"], row["question"], opts["text"], opts["label"].index(row["answerKey"])
    for subject in CHEMBENCH_FIELDS:
        for row in pq.read_table(base / f"cb_{subject}.parquet").to_pylist():
            for j, example in enumerate(row["examples"]):
                scores = json.loads(example["target_scores"] or "{}")
                if not 2 <= len(scores) <= 10 or sum(v == 1 for v in scores.values()) != 1 or any(v not in (0,1) for v in scores.values()):
                    continue
                question = example["input"]
                context = " ".join([question, *scores])
                if re.search(r"https?://|\[.*?(?:image|figure).*?\]|\\includegraphics|<img\b", context, flags=re.I):
                    continue
                ident = f"{row['uuid']}/{j}"
                opts = sorted(scores)
                random.Random(ident).shuffle(opts)
                yield "ChemBench-SC/" + subject, ident, question, opts, next(i for i, x in enumerate(opts) if scores[x] == 1)


def prompt(question, options):
    answers = "\n".join(f"{chr(65+i)}. {v}" for i, v in enumerate(options))
    return f"Question: {question.strip()}\n{answers}\nAnswer:"


@torch.inference_mode()
def candidate_scores(model, tok, items, device):
    groups = []
    flat = []
    for _, _, q, options, _ in items:
        prefix = tok.encode(prompt(q, options), add_special_tokens=False)
        if tok.bos_token_id is not None and tok.bos_token_id != tok.eos_token_id:
            prefix.insert(0, tok.bos_token_id)
        suffixes = [tok.encode(" " + chr(65+i), add_special_tokens=False) for i in range(len(options))]
        if len(prefix) + max(map(len, suffixes)) > 2048:
            raise ValueError("Input exceeds the pre-registered 2048-token evaluation context.")
        groups.append((prefix, suffixes))
        if all(len(s) == 1 for s in suffixes):
            flat.append(prefix)
        else:
            flat.extend([prefix + s[:-1] for s in suffixes])
    # Right padding preserves absolute positions, including rotary and GPT-NeoX embeddings.
    results = []
    for start in range(0, len(flat), 4):
        seqs = flat[start:start+4]
        length = max(map(len, seqs))
        ids = torch.full((len(seqs), length), tok.eos_token_id, device=device, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, seq in enumerate(seqs):
            ids[i,:len(seq)] = torch.tensor(seq, device=device)
            mask[i,:len(seq)] = 1
        logits = model(ids, attention_mask=mask, use_cache=False).logits
        # Only continuation tokens are scored, so retain the trailing positions needed for them.
        max_suffix = max(len(s) for _, ss in groups for s in ss)
        for i, seq in enumerate(seqs):
            results.append(logits[i,max(0,len(seq)-max_suffix):len(seq)].float().log_softmax(-1).cpu())
        del logits
    cursor = 0
    for prefix, suffixes in groups:
        if all(len(s) == 1 for s in suffixes):
            scores = [results[cursor][-1,s[0]].item() for s in suffixes]
            cursor += 1
        else:
            scores = []
            for s in suffixes:
                distribution = results[cursor][-len(s):]
                scores.append(sum(distribution[j,token].item() for j, token in enumerate(s)))
                cursor += 1
        yield scores


def predict(model,tok,items,device):
    for scores in candidate_scores(model,tok,items,device):
        yield max(range(len(scores)),key=scores.__getitem__)


def summary(rows):
    total = len(rows)
    n = sum(r["predicted"] == r["gold"] for r in rows)
    p = n / total
    z = 1.959964
    center = (p + z*z/(2*total))/(1+z*z/total)
    offset = z*math.sqrt(p*(1-p)/total+z*z/(4*total**2))/(1+z*z/total)
    return dict(correct=n, total=total, accuracy=p, wilson95=[center-offset, center+offset],
                uniform_chance=sum(1/r["options"] for r in rows)/total)


@torch.inference_mode()
def inference_cost(model, tok, device):
    passage = "A chemist compares the measured spectrum with a predicted spectrum. "
    prefix = tok.encode(passage * 32, add_special_tokens=False)[:128]
    inputs = torch.tensor([prefix], device=device)
    mask = torch.ones_like(inputs)
    times = []
    for trial in range(4):
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        output = model.generate(inputs, attention_mask=mask, min_new_tokens=32, max_new_tokens=32,
                                do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if trial:
            times.append(time.perf_counter() - start)
        assert output.shape[-1] == 160
    return dict(input_tokens=128, generated_tokens=32, batch=1, median_seconds=statistics.median(times),
                measured_times=times, gpu=torch.cuda.get_device_name() if device.type=="cuda" else str(device),
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else None,
                torch=torch.__version__, dtype=str(model.dtype))


def run(args):
    tok = AutoTokenizer.from_pretrained(tokenizer_path(args.model), local_files_only=True,trust_remote_code=args.use_model_code)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,torch_dtype=dtype,trust_remote_code=args.use_model_code).to(device).eval()
    items = list(questions())
    if args.limit:
        items = items[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    groups = defaultdict(list)
    partial = args.out / "predictions.partial"
    with partial.open("w", encoding="utf-8") as stream:
        for i in range(0, len(items), args.batch):
            batch = items[i:i+args.batch]
            for (subject, ident, _, choices, gold), pred in zip(batch, predict(model, tok, batch, device), strict=True):
                record = dict(subject=subject, id=ident, predicted=pred, gold=gold, options=len(choices))
                groups[subject].append(record)
                all_rows.append(record)
                stream.write(json.dumps(record) + "\n")
            if i % 200 == 0:
                print(f"{i+len(batch)}/{len(items)}", flush=True)
    partial.replace(args.out / "predictions.jsonl")
    for prefix in ("ChemBench-SC", "MMLU"):
        subset = [r for r in all_rows if r["subject"].startswith(prefix+"/")]
        if subset:
            groups[prefix + "/micro"] = subset
    report = dict(protocol=PROTOCOL, model=args.model.name, weights=weight_digests(args.model), inference_cost=inference_cost(model,tok,device),
                  parameters=sum(p.numel() for p in model.parameters()),
                  diagnostics_only=bool(args.limit), scores={k:summary(v) for k,v in groups.items()})
    (args.out / "scores.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["scores"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--use-model-code",action="store_true",help="Load the local, revision-pinned vendor implementation for the chemistry reference.")
    with evaluation_lock():
        run(p.parse_args())
