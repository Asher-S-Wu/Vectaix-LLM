"""Comprehensive evaluation suite for Vectaix C1 Decision (0.8B):
  1) Held-out Verifier & Calibration Report on val.jsonl (AUROC, 3-class Acc, Macro-F1, ECE, Brier, Abstention P/R/F1) + 6 bilingual Critique-Then-Decide showcases
  2) End-to-End Test-Time Scaling Synergy on MMLU College Chemistry (100), C-Eval MS/HS/Col (63), and quant_130 (130):
       - Greedy Pass@1
       - Majority Vote@K (K=8)
       - Vectaix C1 Decision Best-of-K (argmax P(ACCEPT))
       - Vectaix C1 Decision Weighted Vote@K (sum P(ACCEPT) per extracted boxed answer)
       - Oracle Pass@K
  3) Selective Prediction Risk-Coverage Curve (accuracy at 100%, 90%, 80%, 70%, 60% coverage ranked by C1 Decision confidence)
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from c1.config import (
    DECISION_VERDICTS,
    format_c1_prompt,
    format_decision_prompt,
)
from c1.train_decision import (
    compute_decision_metrics,
    resolve_verdict_token_ids,
    score_candidates_fast,
)
from c1.train_grpo import GENERATORS, extract_boxed_all, score_c1_response


def load_decision_temperature(decision_hf: Path) -> float:
    prog = decision_hf / "progress.json"
    if prog.is_file():
        meta = json.loads(prog.read_text(encoding="utf-8"))
        if "temperature" in meta:
            return float(meta["temperature"])
    return 1.0


def canonical_answer_key(resp: str, answer_type: str) -> str:
    boxes = extract_boxed_all(resp)
    if not boxes:
        return "__NO_BOX__"
    raw = boxes[-1].strip()
    if answer_type in ("mc", "binary"):
        for ch in raw.upper():
            if ch in ("A", "B", "C", "D"):
                return ch
        return raw.upper()[:16]
    # Numeric: normalize to 3 significant figures for voting consensus
    import re
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", raw.replace(",", ""))
    if not m:
        return raw[:24]
    try:
        v = float(m.group(0))
        if abs(v) < 1e-9:
            return "0"
        return f"{v:.3g}"
    except ValueError:
        return raw[:24]


def build_benchmark_tasks(work_dir: Path) -> list[dict]:
    tasks = []
    # 1. Held-out 130-item EN+ZH Quantitative Chemistry (exact unseen seed=999999 matching evaluate_c1.py)
    rng = random.Random(999999)
    for idx, t in enumerate([gen_fn(rng) for gen_fn in GENERATORS for _ in range(10)]):
        t = dict(t)
        t["suite"] = "quant_130"
        t["id"] = str(idx)
        tasks.append(t)

    # 2. Full MMLU College Chemistry (100)
    for i, r in enumerate(pq.read_table(work_dir / ".cache/eval/mmlu_college_chemistry_test.parquet").to_pylist()):
        opts = "\n".join(f"{chr(65+j)}. {c}" for j, c in enumerate(r["choices"]))
        q = f"{r['question'].strip()}\n{opts}\nChoose the single best option letter (A, B, C, or D) and put it inside \\boxed{{}}."
        tasks.append({"suite": "mmlu_college_chemistry", "id": str(i), "question": q, "answer_type": "mc", "ground_truth": chr(65 + int(r["answer"]))})

    # 3. Full C-Eval MS/HS/Col Chemistry (63)
    for subj in ("middle_school_chemistry", "high_school_chemistry", "college_chemistry"):
        for i, r in enumerate(pq.read_table(work_dir / f".cache/eval-zh/{subj}-val.parquet").to_pylist()):
            opts = "\n".join(f"{k}. {r[k]}" for k in "ABCD")
            q = f"{r['question'].strip()}\n{opts}\n请选出唯一正确的选项字母（A、B、C 或 D），并将其写入 \\boxed{{}} 中。"
            tasks.append({"suite": f"ceval_{subj}", "id": str(i), "question": q, "answer_type": "mc", "ground_truth": str(r["answer"]).strip().upper()})

    return tasks


@torch.inference_mode()
def sample_generator_rollouts(
    gen_hf: Path,
    tasks: list[dict],
    k_samples: int = 8,
    batch_size: int = 16,
    max_new_tokens: int = 640,
    seed: int = 20261205,
) -> tuple[list[str], list[list[str]]]:
    """Generate greedy Pass@1 + K stochastic rollouts per task, then free generator VRAM."""
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(gen_hf, local_files_only=True)
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = list({im_end_id, tok.convert_tokens_to_ids("<|endoftext|>")})

    model = AutoModelForCausalLM.from_pretrained(gen_hf, local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()
    model.config.use_cache = True

    prompts = [format_c1_prompt(t["question"], thinking=True) for t in tasks]

    # 1. Greedy Pass@1
    greedy_resps = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eos_ids, pad_token_id=pad_id)
        for row in out:
            greedy_resps.append(tok.decode(row[in_len:], skip_special_tokens=False).split("<|im_end|>")[0].replace("<|endoftext|>", "").strip())
    print(f"[decision-eval] Generated {len(greedy_resps)} greedy Pass@1 outputs for {gen_hf.name}", flush=True)

    # 2. K stochastic samples (T=0.7, top_p=0.95)
    sampled_resps: list[list[str]] = [[] for _ in tasks]
    prompts_per_batch = max(1, batch_size // k_samples)
    for start in range(0, len(prompts), prompts_per_batch):
        sub_idx = list(range(start, min(start + prompts_per_batch, len(prompts))))
        exp_prompts = [prompts[i] for i in sub_idx for _ in range(k_samples)]
        enc = tok(exp_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
            )
        for j, row in enumerate(out):
            ti = sub_idx[j // k_samples]
            text = tok.decode(row[in_len:], skip_special_tokens=False).split("<|im_end|>")[0].replace("<|endoftext|>", "").strip()
            sampled_resps[ti].append(text)
        if (start // prompts_per_batch) % 15 == 0:
            print(f"[decision-eval] Sampled {min(start + prompts_per_batch, len(prompts))}/{len(prompts)} tasks x K={k_samples}", flush=True)

    del model
    torch.cuda.empty_cache()
    return greedy_resps, sampled_resps


def risk_coverage_curve(confidences: list[float], correct_flags: list[int], coverages=(1.0, 0.9, 0.8, 0.7, 0.6)) -> dict:
    order = np.argsort(-np.array(confidences, dtype=np.float64))
    corr = np.array(correct_flags, dtype=np.float64)[order]
    n = len(corr)
    curve = {}
    for cov in coverages:
        k = max(1, int(round(n * cov)))
        curve[f"{int(round(cov * 100))}%"] = {"n": k, "accuracy": float(corr[:k].mean())}
    return curve


def eval_heldout_and_showcases(decision_hf: Path, val_jsonl: Path, out_dir: Path):
    tok = AutoTokenizer.from_pretrained(decision_hf, local_files_only=True)
    v_ids = resolve_verdict_token_ids(tok)
    temp = load_decision_temperature(decision_hf)
    model = AutoModelForCausalLM.from_pretrained(decision_hf, local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()

    val_rows = [json.loads(l) for l in val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_pairs = [(r["question"], r["candidate"]) for r in val_rows]
    label_map = {v: i for i, v in enumerate(DECISION_VERDICTS)}
    val_y = np.array([label_map[r["verdict"]] for r in val_rows], dtype=np.int64)

    raw_logits, _ = score_candidates_fast(model, tok, val_pairs, v_ids, batch_size=16, temperature=1.0)
    m_raw = compute_decision_metrics(raw_logits, val_y, temperature=1.0)
    m_cal = compute_decision_metrics(raw_logits, val_y, temperature=temp)

    # 6 Bilingual Critique-Then-Decide Showcases (ACCEPT / REJECT / ABSTAIN x EN + ZH)
    showcase_cases = [
        ("en_accept_gibbs", "A reaction has ΔH° = -85.0 kJ/mol and ΔS° = -150.0 J/(mol·K). Calculate ΔG° at 400 K in kJ/mol inside \\boxed{}.",
         "Convert ΔS° = -0.150 kJ/(mol·K). ΔG° = ΔH° - TΔS° = -85.0 - 400*(-0.150) = -85.0 + 60.0 = -25.0 kJ/mol.\n</think>\n\nThe Gibbs free energy change is \\boxed{-25.0}."),
        ("en_reject_unit_error", "A reaction has ΔH° = -85.0 kJ/mol and ΔS° = -150.0 J/(mol·K). Calculate ΔG° at 400 K in kJ/mol inside \\boxed{}.",
         "ΔG° = -85.0 - 400*(-150.0) = 59915 kJ/mol.\n</think>\n\n\\boxed{59915}"),
        ("en_abstain_missing_T", "A reaction has ΔH° = -85.0 kJ/mol and ΔS° = -150.0 J/(mol·K). Calculate the exact ΔG° in kJ/mol inside \\boxed{}.",
         "Assuming 298.15 K gives ΔG° = -40.28 kJ/mol.\n</think>\n\n\\boxed{-40.28}"),
        ("zh_accept_buffer", "在 25 °C 下，配制含 0.25 M 乙酸（pKa = 4.76）和 0.50 M 乙酸钠的缓冲溶液，计算该溶液的 pH 值（保留两位小数），填入 \\boxed{}。",
         "pH = pKa + log10([A-]/[HA]) = 4.76 + log10(0.50/0.25) = 4.76 + 0.301 = 5.06。\n</think>\n\n该缓冲溶液的 pH 为 \\boxed{5.06}。"),
        ("zh_reject_sign_error", "在 25 °C 下，配制含 0.25 M 乙酸（pKa = 4.76）和 0.50 M 乙酸钠的缓冲溶液，计算该溶液的 pH 值（保留两位小数），填入 \\boxed{}。",
         "pH = pKa - log10(0.50/0.25) = 4.76 - 0.301 = 4.46。\n</think>\n\n该缓冲溶液的 pH 为 \\boxed{4.46}。"),
        ("zh_abstain_missing_pka", "某缓冲溶液含有 0.30 mol/L 未知一元弱酸 HA 及其共轭碱 NaA 0.60 mol/L，请精确计算该缓冲溶液的 pH 并填入 \\boxed{}。",
         "假设 pKa = 4.76，计算得 pH = 5.06。\n</think>\n\n\\boxed{5.06}"),
    ]
    sc_pairs = [(q, c) for _, q, c in showcase_cases]
    _, sc_probs = score_candidates_fast(model, tok, sc_pairs, v_ids, batch_size=6, temperature=temp)

    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = list({im_end_id, tok.convert_tokens_to_ids("<|endoftext|>")})
    sc_prompts = [format_decision_prompt(q, c, thinking=True) for _, q, c in showcase_cases]
    enc = tok(sc_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    in_len = enc["input_ids"].shape[1]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        gen = model.generate(**enc, max_new_tokens=256, do_sample=False, eos_token_id=eos_ids, pad_token_id=pad_id)

    showcases = {}
    for i, (name, q, c) in enumerate(showcase_cases):
        crit_out = tok.decode(gen[i][in_len:], skip_special_tokens=False).split("<|im_end|>")[0].replace("<|endoftext|>", "").strip()
        p_vec = sc_probs[i]
        showcases[name] = {
            "fast_probs": {v: round(float(p_vec[j]), 4) for j, v in enumerate(DECISION_VERDICTS)},
            "fast_verdict": DECISION_VERDICTS[int(p_vec.argmax())],
            "critique_output": crit_out,
        }

    report = {
        "decision_model": decision_hf.name,
        "temperature": temp,
        "val_raw": m_raw,
        "val_calibrated": m_cal,
        "showcases": showcases,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "decision-calibration-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[decision-eval] Held-out Val: acc3={m_cal['accuracy_3class']:.4f} auroc={m_cal['verifier_auroc']:.4f} macro_f1={m_cal['macro_f1']:.4f} ECE={m_cal['ece']:.4f} T*={temp:.3f}", flush=True)
    del model
    torch.cuda.empty_cache()


def eval_generator_synergy(decision_hf: Path, gen_hf: Path, gen_tag: str, work_dir: Path, out_dir: Path, k_samples: int = 8, gen_batch: int = 16):
    tasks = build_benchmark_tasks(work_dir)
    greedy_resps, sampled_resps = sample_generator_rollouts(gen_hf, tasks, k_samples=k_samples, batch_size=gen_batch, max_new_tokens=640)

    # Load C1 Decision (0.8B) and score ALL greedy + K sampled trajectories in fast calibrated mode
    tok = AutoTokenizer.from_pretrained(decision_hf, local_files_only=True)
    v_ids = resolve_verdict_token_ids(tok)
    temp = load_decision_temperature(decision_hf)
    d_model = AutoModelForCausalLM.from_pretrained(decision_hf, local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()

    greedy_pairs = [(t["question"], r) for t, r in zip(tasks, greedy_resps)]
    _, greedy_probs = score_candidates_fast(d_model, tok, greedy_pairs, v_ids, batch_size=32, temperature=temp)

    flat_pairs = [(t["question"], r) for t, rlist in zip(tasks, sampled_resps) for r in rlist]
    _, flat_probs = score_candidates_fast(d_model, tok, flat_pairs, v_ids, batch_size=32, temperature=temp)
    sample_probs = flat_probs.reshape(len(tasks), k_samples, 3)

    del d_model
    torch.cuda.empty_cache()

    suites = {}
    all_greedy_conf, all_greedy_corr = [], []
    all_bon_conf, all_bon_corr = [], []

    for i, t in enumerate(tasks):
        st = suites.setdefault(t["suite"], {
            "total": 0, "greedy_pass1": 0, "majority_k": 0, "decision_bon": 0,
            "decision_weighted_vote": 0, "oracle_pass_k": 0,
            "_greedy_conf": [], "_greedy_corr": [], "_bon_conf": [], "_bon_corr": [],
            "_cand_scores": [], "_cand_corr": [],
        })
        st["total"] += 1

        # Greedy Pass@1
        _, _, g_corr = score_c1_response(greedy_resps[i], t)
        g_conf = float(greedy_probs[i, 0])
        st["greedy_pass1"] += int(g_corr)
        st["_greedy_conf"].append(g_conf)
        st["_greedy_corr"].append(int(g_corr))
        if t["suite"] != "quant_130":
            all_greedy_conf.append(g_conf)
            all_greedy_corr.append(int(g_corr))

        # Evaluate each of the K sampled candidates
        cand_resps = sampled_resps[i]
        cand_p_acc = sample_probs[i, :, 0]
        cand_corr = []
        vote_cnt = defaultdict(int)
        vote_w = defaultdict(float)
        key_to_resp = {}
        for j, resp in enumerate(cand_resps):
            _, _, ok = score_c1_response(resp, t)
            cand_corr.append(int(ok))
            st["_cand_scores"].append(float(cand_p_acc[j]))
            st["_cand_corr"].append(int(ok))
            key = canonical_answer_key(resp, t["answer_type"])
            if key != "__NO_BOX__":
                vote_cnt[key] += 1
                vote_w[key] += float(cand_p_acc[j])
                if key not in key_to_resp or float(cand_p_acc[j]) > key_to_resp[key][0]:
                    key_to_resp[key] = (float(cand_p_acc[j]), resp, int(ok))

        # Oracle Pass@K
        st["oracle_pass_k"] += int(any(cand_corr))

        # Majority Vote@K
        if vote_cnt:
            maj_key = max(vote_cnt.items(), key=lambda kv: kv[1])[0]
            st["majority_k"] += key_to_resp[maj_key][2]
        else:
            st["majority_k"] += cand_corr[0]

        # C1 Decision Best-of-K
        best_j = int(np.argmax(cand_p_acc))
        bon_ok = cand_corr[best_j]
        bon_conf = float(cand_p_acc[best_j])
        st["decision_bon"] += bon_ok
        st["_bon_conf"].append(bon_conf)
        st["_bon_corr"].append(bon_ok)
        if t["suite"] != "quant_130":
            all_bon_conf.append(bon_conf)
            all_bon_corr.append(bon_ok)

        # C1 Decision Weighted Vote@K
        if vote_w:
            w_key = max(vote_w.items(), key=lambda kv: kv[1])[0]
            st["decision_weighted_vote"] += key_to_resp[w_key][2]
        else:
            st["decision_weighted_vote"] += bon_ok

    # Summarize per suite + combined C-Eval (63)
    summary = {}
    ceval_agg = {"total": 0, "greedy_pass1": 0, "majority_k": 0, "decision_bon": 0, "decision_weighted_vote": 0, "oracle_pass_k": 0}
    for sname, st in suites.items():
        n = st["total"]
        from c1.train_decision import binary_auroc
        cand_auroc = binary_auroc(np.array(st["_cand_corr"]), np.array(st["_cand_scores"]))
        entry = {
            "total": n,
            "greedy_pass1": {"correct": st["greedy_pass1"], "acc": st["greedy_pass1"] / n},
            "majority_k": {"correct": st["majority_k"], "acc": st["majority_k"] / n},
            "decision_bon": {"correct": st["decision_bon"], "acc": st["decision_bon"] / n},
            "decision_weighted_vote": {"correct": st["decision_weighted_vote"], "acc": st["decision_weighted_vote"] / n},
            "oracle_pass_k": {"correct": st["oracle_pass_k"], "acc": st["oracle_pass_k"] / n},
            "verifier_auroc_on_rollouts": cand_auroc,
            "selective_greedy": risk_coverage_curve(st["_greedy_conf"], st["_greedy_corr"]),
            "selective_bon": risk_coverage_curve(st["_bon_conf"], st["_bon_corr"]),
        }
        summary[sname] = entry
        if sname.startswith("ceval_"):
            for k in ceval_agg:
                ceval_agg[k] += st[k]
    if ceval_agg["total"] > 0:
        n = ceval_agg["total"]
        summary["ceval_all_63"] = {
            "total": n,
            "greedy_pass1": {"correct": ceval_agg["greedy_pass1"], "acc": ceval_agg["greedy_pass1"] / n},
            "majority_k": {"correct": ceval_agg["majority_k"], "acc": ceval_agg["majority_k"] / n},
            "decision_bon": {"correct": ceval_agg["decision_bon"], "acc": ceval_agg["decision_bon"] / n},
            "decision_weighted_vote": {"correct": ceval_agg["decision_weighted_vote"], "acc": ceval_agg["decision_weighted_vote"] / n},
            "oracle_pass_k": {"correct": ceval_agg["oracle_pass_k"], "acc": ceval_agg["oracle_pass_k"] / n},
        }

    report = {
        "decision_model": decision_hf.name,
        "generator_tag": gen_tag,
        "generator_model": gen_hf.name,
        "k_samples": k_samples,
        "temperature": temp,
        "suites": summary,
        "selective_all_mc_163": {
            "greedy": risk_coverage_curve(all_greedy_conf, all_greedy_corr),
            "decision_bon": risk_coverage_curve(all_bon_conf, all_bon_corr),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"decision-synergy-{gen_tag}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for k in ("quant_130", "mmlu_college_chemistry", "ceval_all_63"):
        if k in summary:
            e = summary[k]
            print(
                f"[synergy:{gen_tag}:{k}] Pass@1={e['greedy_pass1']['acc']:.1%} "
                f"Maj@{k_samples}={e['majority_k']['acc']:.1%} "
                f"BoN@{k_samples}={e['decision_bon']['acc']:.1%} "
                f"WVote@{k_samples}={e['decision_weighted_vote']['acc']:.1%} "
                f"Oracle@{k_samples}={e['oracle_pass_k']['acc']:.1%}",
                flush=True,
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decision-hf", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-jsonl", type=Path, default=None)
    p.add_argument("--eval-generator", type=Path, default=None)
    p.add_argument("--gen-tag", type=str, default="generator")
    p.add_argument("--k-samples", type=int, default=8)
    p.add_argument("--gen-batch", type=int, default=16)
    args = p.parse_args()

    if args.val_jsonl and args.val_jsonl.is_file():
        eval_heldout_and_showcases(args.decision_hf, args.val_jsonl, args.out)
    if args.eval_generator and args.eval_generator.is_dir():
        eval_generator_synergy(args.decision_hf, args.eval_generator, args.gen_tag, args.work_dir, args.out, k_samples=args.k_samples, gen_batch=args.gen_batch)


if __name__ == "__main__":
    main()
