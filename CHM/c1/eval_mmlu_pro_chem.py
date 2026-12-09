"""External OOD Chemistry Benchmark Evaluation: TIGER-Lab/MMLU-Pro (Chemistry subset, 10-option MCQ).

Evaluates compact <=10B models & Vectaix C1 Heterogeneous Fusion + Calibrated Decision Verifier
under an identical batched BF16 greedy/stochastic protocol (max_new_tokens=1536):
  - qwen3.5-4b-nothink / qwen3.5-4b-think
  - qwen3.5-9b-nothink / qwen3.5-9b-think
  - chemdfm-v1.5-8b
  - vectaix-c1 (4.21B)
  - vectaix-c1-pro (8.95B)
  - vectaix-c1-fusion-vote (5-member panel: Pro greedy + 2x Pro T=0.6 + C1 greedy + 1x C1 T=0.6)
  - vectaix-c1-fusion-decision-bon & vectaix-c1-fusion-decision-wvote (calibrated T*=3.4327 verifier)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

LETTERS = "ABCDEFGHIJ"
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
ANSWER_TAG_RE = re.compile(r"\[ANSWER\]([^\[\]]+)\[/ANSWER\]", re.IGNORECASE | re.DOTALL)
LETTER_TAIL_RE = re.compile(r"(?:answer(?:\s+is)?|correct\s+option(?:\s+is)?|option)\s*[:：]?\s*\(?([A-J])\)?", re.IGNORECASE)

DECISION_SYSTEM_PROMPT = (
    "You are Vectaix C1 Decision, a calibrated bilingual chemistry reasoning verifier and decision gate. "
    "Inspect the chemistry question and candidate response for physical, mathematical, stoichiometric, unit, "
    "and format correctness, then emit exactly one verdict: ACCEPT (verified correct), REJECT (chemistry, math, "
    "unit, or format error), or ABSTAIN (missing required parameters, ill-posed prompt, or unreliable numerical guess)."
)
DECISION_T_STAR = 3.4327


def build_question_prompt(item: dict[str, Any]) -> str:
    opts = item["options"]
    lines = [f"{LETTERS[i]}) {opt}" for i, opt in enumerate(opts)]
    return (
        "Solve the following 10-option chemistry problem carefully. "
        "State your final answer letter (A through J) strictly inside [ANSWER] and [/ANSWER] tags at the end, "
        "for example: [ANSWER]D[/ANSWER].\n\n"
        f"Question: {item['question'].strip()}\n\n"
        "Options:\n" + "\n".join(lines)
    )


def extract_letter(text: str, n_opts: int) -> tuple[str, bool]:
    valid = set(LETTERS[:n_opts])
    m = ANSWER_TAG_RE.findall(text)
    if m:
        cand = re.findall(r"[A-J]", m[-1].upper())
        if cand and cand[-1] in valid:
            return cand[-1], True
    mb = BOXED_RE.findall(text)
    if mb:
        cand = re.findall(r"[A-J]", mb[-1].upper())
        if cand and cand[-1] in valid:
            return cand[-1], False
    mt = LETTER_TAIL_RE.findall(text[-400:])
    if mt and mt[-1].upper() in valid:
        return mt[-1].upper(), False
    return "", False


def split_thinking(text: str) -> str:
    if "</think>" in text:
        tail = text.split("</think>", 1)[1].strip()
        if tail:
            return tail
    return text.strip()


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half = math.log(0.5)
    log_n_fact = math.lgamma(n + 1)
    p_tail = sum(math.exp(log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half) for i in range(k + 1))
    return min(1.0, 2.0 * p_tail)


def bootstrap_ci(vec: list[int], n_boot: int = 10000, seed: int = 42) -> list[float]:
    arr = np.asarray(vec, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


@torch.inference_mode()
def run_model_pass(
    model_path: str,
    items: list[dict[str, Any]],
    out_jsonl: Path,
    *,
    style: str,  # "vectaix_think", "qwen_think", "qwen_nothink", "native"
    batch_size: int = 32,
    max_new_tokens: int = 1536,
    temperature: float = 0.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if out_jsonl.is_file():
        existing = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(existing) == len(items):
            acc = sum(1 for r in existing if r["correct"]) / len(existing)
            print(f"[mmlu-pro] Reusing cached {out_jsonl.name} ({len(existing)} items, acc={acc:.4f})", flush=True)
            return existing

    print(f"[mmlu-pro] Loading {model_path} (style={style}, T={temperature}, seed={seed}, bsz={batch_size})...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    model.eval()

    prompts = []
    for it in items:
        q = build_question_prompt(it)
        if style == "vectaix_think":
            prompts.append(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n")
        elif style == "qwen_think":
            prompts.append(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=True))
        elif style == "qwen_nothink":
            prompts.append(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
        else:
            prompts.append(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True))

    records: list[dict[str, Any]] = []
    eos_ids = tok.eos_token_id
    eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple, set)) else ({eos_ids} if eos_ids is not None else set())
    pad_id = tok.pad_token_id

    for start in range(0, len(items), batch_size):
        b_items = items[start : start + batch_size]
        b_prompts = prompts[start : start + batch_size]
        enc = tok(b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096)
        enc = {k: v.to("cuda", non_blocking=True) for k, v in enc.items()}
        in_len = int(enc["input_ids"].shape[1])

        gen_kw: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
            "pad_token_id": pad_id,
            "eos_token_id": eos_ids,
        }
        if temperature > 0.0:
            torch.manual_seed(seed + start)
            torch.cuda.manual_seed_all(seed + start)
            gen_kw.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
        else:
            gen_kw["do_sample"] = False

        out_ids = model.generate(**enc, **gen_kw)
        gen_only = out_ids[:, in_len:]

        for idx, it in enumerate(b_items):
            seq = gen_only[idx].tolist()
            trimmed = []
            for tid in seq:
                if tid in eos_set:
                    break
                if pad_id is not None and tid == pad_id:
                    continue
                trimmed.append(tid)
            raw = tok.decode(trimmed, skip_special_tokens=True)
            final_txt = split_thinking(raw)
            pred, strict_tag = extract_letter(final_txt, len(it["options"]))
            gold = str(it["answer"]).strip().upper()
            records.append(
                {
                    "question_id": int(it["question_id"]),
                    "gold": gold,
                    "pred": pred,
                    "strict_tag": strict_tag,
                    "correct": pred == gold,
                    "gen_tokens": len(trimmed),
                    "final_text": final_txt[-600:],
                }
            )
        if (start // batch_size) % 8 == 0 or start + batch_size >= len(items):
            done = len(records)
            acc_so_far = sum(1 for r in records if r["correct"]) / done
            print(f"[mmlu-pro]   {out_jsonl.stem}: {done}/{len(items)} acc={acc_so_far:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    del model
    torch.cuda.empty_cache()
    return records


@torch.inference_mode()
def score_with_decision(
    decision_dir: str,
    items: list[dict[str, Any]],
    member_records: list[list[dict[str, Any]]],
    out_scores_json: Path,
    batch_size: int = 32,
) -> list[list[float]]:
    if out_scores_json.is_file():
        return json.loads(out_scores_json.read_text(encoding="utf-8"))

    print(f"[mmlu-pro] Scoring {len(items)} x {len(member_records)} candidates with Vectaix C1 Decision (T*={DECISION_T_STAR})...", flush=True)
    tok = AutoTokenizer.from_pretrained(decision_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        decision_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()
    v_ids = [tok.encode(v, add_special_tokens=False)[0] for v in ("ACCEPT", "REJECT", "ABSTAIN")]

    flat_prompts = []
    for i, it in enumerate(items):
        q = build_question_prompt(it)
        for mrec in member_records:
            cand = mrec[i]["final_text"].strip()
            user_body = f"[Question]\n{q}\n\n[Candidate Response]\n{cand}"
            p = (
                f"<|im_start|>system\n{DECISION_SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_body}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\nVerdict:\n"
            )
            flat_prompts.append(p)

    flat_scores: list[float] = []
    for start in range(0, len(flat_prompts), batch_size):
        enc = tok(flat_prompts[start : start + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=2560)
        enc = {k: v.to("cuda", non_blocking=True) for k, v in enc.items()}
        out = model(**enc, use_cache=False)
        last_logits = out.logits[:, -1, v_ids].float() / DECISION_T_STAR
        probs = F.softmax(last_logits, dim=-1)[:, 0].cpu().tolist()
        flat_scores.extend(float(x) for x in probs)

    k_mem = len(member_records)
    scores_2d = [flat_scores[i * k_mem : (i + 1) * k_mem] for i in range(len(items))]
    out_scores_json.write_text(json.dumps(scores_2d), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return scores_2d


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Vectaix C1 + Baselines on MMLU-Pro Chemistry (1,132 10-option items).")
    p.add_argument("--data-jsonl", type=Path, required=True)
    p.add_argument("--models-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    items = [json.loads(ln) for ln in args.data_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[mmlu-pro] Loaded {len(items)} MMLU-Pro Chemistry questions (10-option MCQ)", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs: dict[str, list[dict[str, Any]]] = {}
    # 1. Public <=10B Baselines
    runs["qwen3.5-4b-nothink"] = run_model_pass("Qwen/Qwen3.5-4B", items, args.out_dir / "qwen3.5-4b-nothink.jsonl", style="qwen_nothink", batch_size=args.batch_size)
    runs["qwen3.5-4b-think"] = run_model_pass("Qwen/Qwen3.5-4B", items, args.out_dir / "qwen3.5-4b-think.jsonl", style="qwen_think", batch_size=args.batch_size)
    runs["qwen3.5-9b-nothink"] = run_model_pass("Qwen/Qwen3.5-9B", items, args.out_dir / "qwen3.5-9b-nothink.jsonl", style="qwen_nothink", batch_size=max(16, args.batch_size - 8))
    runs["qwen3.5-9b-think"] = run_model_pass("Qwen/Qwen3.5-9B", items, args.out_dir / "qwen3.5-9b-think.jsonl", style="qwen_think", batch_size=max(16, args.batch_size - 8))
    runs["chemdfm-v1.5-8b"] = run_model_pass("OpenDFM/ChemDFM-v1.5-8B", items, args.out_dir / "chemdfm-v1.5-8b.jsonl", style="native", batch_size=args.batch_size)

    # 2. Vectaix C1 Solo + 5-Member Heterogeneous Panel
    c1_dir = str(args.models_root / "vectaix-c1")
    pro_dir = str(args.models_root / "vectaix-c1-pro")
    dec_dir = str(args.models_root / "vectaix-c1-decision")

    runs["vectaix-c1-solo"] = run_model_pass(c1_dir, items, args.out_dir / "vectaix-c1-solo.jsonl", style="vectaix_think", batch_size=args.batch_size)
    c1_s1 = run_model_pass(c1_dir, items, args.out_dir / "vectaix-c1-t06-s1.jsonl", style="vectaix_think", batch_size=args.batch_size, temperature=0.6, seed=101)
    runs["vectaix-c1-pro-solo"] = run_model_pass(pro_dir, items, args.out_dir / "vectaix-c1-pro-solo.jsonl", style="vectaix_think", batch_size=max(16, args.batch_size - 8))
    pro_s1 = run_model_pass(pro_dir, items, args.out_dir / "vectaix-c1-pro-t06-s1.jsonl", style="vectaix_think", batch_size=max(16, args.batch_size - 8), temperature=0.6, seed=201)
    pro_s2 = run_model_pass(pro_dir, items, args.out_dir / "vectaix-c1-pro-t06-s2.jsonl", style="vectaix_think", batch_size=max(16, args.batch_size - 8), temperature=0.6, seed=202)

    panel = [runs["vectaix-c1-pro-solo"], pro_s1, pro_s2, runs["vectaix-c1-solo"], c1_s1]
    dec_scores = score_with_decision(dec_dir, items, panel, args.out_dir / "decision_scores.json", batch_size=args.batch_size)

    # Compute Fusion Vote, Decision-BoN, Decision-WVote, and Oracle
    vote_vec, bon_vec, wvote_vec, oracle_vec = [], [], [], []
    for i, it in enumerate(items):
        gold = str(it["answer"]).strip().upper()
        preds = [m[i]["pred"] for m in panel]
        scs = dec_scores[i]
        # Majority Vote
        valid = [p for p in preds if p]
        v_pred = Counter(valid).most_common(1)[0][0] if valid else ""
        vote_vec.append(1 if v_pred == gold else 0)
        # Decision-BoN
        best_j = max(range(len(panel)), key=lambda j: scs[j])
        bon_vec.append(1 if preds[best_j] == gold else 0)
        # Decision-WVote
        w_acc: dict[str, float] = defaultdict(float)
        for p, s in zip(preds, scs):
            if p:
                w_acc[p] += s
        wv_pred = max(w_acc.items(), key=lambda kv: kv[1])[0] if w_acc else ""
        wvote_vec.append(1 if wv_pred == gold else 0)
        oracle_vec.append(1 if any(p == gold for p in preds) else 0)

    # Assemble complete statistical summary
    vecs: dict[str, list[int]] = {k: [1 if r["correct"] else 0 for r in v] for k, v in runs.items()}
    vecs["vectaix-c1-fusion-vote"] = vote_vec
    vecs["vectaix-c1-fusion-decision-bon"] = bon_vec
    vecs["vectaix-c1-fusion-decision-wvote"] = wvote_vec
    vecs["vectaix-c1-panel-oracle"] = oracle_vec

    summary: dict[str, Any] = {"dataset": "TIGER-Lab/MMLU-Pro (chemistry)", "n_items": len(items), "results": {}}
    for name, v in vecs.items():
        summary["results"][name] = {
            "accuracy": round(sum(v) / len(v), 4),
            "solved": sum(v),
            "total": len(v),
            "ci_95": bootstrap_ci(v),
        }
    # Pairwise McNemar tests
    mcn: dict[str, Any] = {}
    for a, b in [
        ("vectaix-c1-fusion-vote", "vectaix-c1-pro-solo"),
        ("vectaix-c1-fusion-decision-wvote", "vectaix-c1-pro-solo"),
        ("vectaix-c1-fusion-vote", "qwen3.5-9b-nothink"),
        ("vectaix-c1-fusion-vote", "qwen3.5-9b-think"),
        ("vectaix-c1-fusion-vote", "chemdfm-v1.5-8b"),
        ("vectaix-c1-pro-solo", "qwen3.5-9b-nothink"),
        ("vectaix-c1-pro-solo", "qwen3.5-9b-think"),
        ("vectaix-c1-solo", "qwen3.5-4b-nothink"),
        ("vectaix-c1-solo", "qwen3.5-4b-think"),
    ]:
        va, vb = vecs[a], vecs[b]
        w = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        l = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        mcn[f"{a}__vs__{b}"] = {
            "delta_pp": round((sum(va) - sum(vb)) / len(va) * 100.0, 2),
            "wins": w,
            "losses": l,
            "p_value": exact_mcnemar_two_sided(w, l),
        }
    summary["mcnemar"] = mcn
    out_fp = args.out_dir / "summary_mmlu_pro_chem.json"
    out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== MMLU-PRO CHEMISTRY (1,132 10-OPTION) COMPLETE ===", flush=True)
    print(json.dumps(summary["results"], indent=2), flush=True)


if __name__ == "__main__":
    main()
