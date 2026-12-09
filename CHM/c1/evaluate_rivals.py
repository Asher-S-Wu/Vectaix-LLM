"""Apples-to-apples head-to-head frozen chemistry benchmark evaluator for public <=13B open-source rivals.
Evaluates each rival on the EXACT same frozen suites as Vectaix C1:
  - text_eval (531 chemistry passages bits/byte)
  - evaluate.py (ChemBench-SC 770 + MMLU 0-shot + ARC-Challenge)
  - chinese_chemistry_eval.py (C-Eval MS/HS/Col + CMMLU HS)
  - qm9_eval.py (512 isomer pairs) + tmQMg (256 transition-metal pairs)
  - harness_eval.py (MMLU 5-shot + ARC norm)
  - chembench_eval.py (78 analytical generation: NMR / Structure / XRD)
  - Dual-budget CoT/Thinking suites (quant_130 + MMLU College 100 + C-Eval 63) at BOTH 640-tok and 2048-tok budgets
    using each rival's native chat template, reporting BOTH strict \\boxed{} accuracy and relaxed extraction accuracy.
"""
import argparse
import json
from pathlib import Path
import random
import re
import shutil
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from c1.evaluate_c1 import resolve_local_model, run_sub, run_tmqmg
from c1.train_grpo import GENERATORS, NUM_RE, extract_boxed_all, score_c1_response

RIVAL_REGISTRY = {
    "qwen3.5-9b-2048": {"repo": "Qwen/Qwen3.5-9B", "thinking_only": True, "budgets": [2048], "batch": 8, "trust_remote_code": False},
    "qwen3-8b": {"repo": "Qwen/Qwen3-8B", "thinking_only": False, "budgets": [640, 2048], "batch": 8, "trust_remote_code": False},
    "deepseek-r1-qwen-7b": {"repo": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "thinking_only": False, "budgets": [640, 2048], "batch": 8, "trust_remote_code": False},
    "chemdfm-v1.5-8b": {"repo": "OpenDFM/ChemDFM-v1.5-8B", "thinking_only": False, "budgets": [640, 2048], "batch": 8, "trust_remote_code": False},
    "chemdfm-13b": {"repo": "OpenDFM/ChemDFM-13B-v1.0", "thinking_only": False, "budgets": [640, 2048], "batch": 4, "trust_remote_code": False},
    "chemllm-7b-dpo": {"repo": "AI4Chem/ChemLLM-7B-Chat-1_5-DPO", "thinking_only": False, "budgets": [640, 2048], "batch": 8, "trust_remote_code": True},
}


def format_rival_prompt(tok, question: str) -> str:
    msgs = [{"role": "user", "content": question.strip()}]
    if getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"Human: {question.strip()}\nAssistant: "


def score_relaxed(resp: str, task: dict) -> bool:
    """Fair relaxed extraction if a rival answers correctly without \\boxed{}."""
    _, _, strict_ok = score_c1_response(resp, task)
    if strict_ok:
        return True
    tail = resp.split("</think>")[-1].strip() if "</think>" in resp else resp[-300:]
    if task["answer_type"] in ("mc", "binary"):
        m = re.findall(r"(?:answer|option|choice|选|答案)[^A-D]{0,16}\b([ABCD])\b", tail, flags=re.IGNORECASE)
        if m and m[-1].upper() == task["ground_truth"]:
            return True
        m2 = re.findall(r"\b([ABCD])\b", tail[-60:])
        return bool(m2 and m2[-1].upper() == task["ground_truth"])
    if task["answer_type"] == "numeric":
        nums = NUM_RE.findall(tail.replace(",", ""))
        if not nums:
            return False
        try:
            val = float(nums[-1])
            gt = float(task["ground_truth"])
            return abs(val - gt) <= max(task.get("abs_tol", 0.02), abs(gt) * task.get("rel_tol", 0.02))
        except ValueError:
            return False
    return False


@torch.inference_mode()
def run_rival_thinking(work_dir: Path, model_dir: Path, out_dir: Path, budgets: list[int], batch_size: int = 8, trust_remote_code: bool = False):
    import pyarrow.parquet as pq

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=trust_remote_code)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, trust_remote_code=trust_remote_code
    ).to("cuda").eval()
    model.config.use_cache = True

    rng = random.Random(999999)
    quant_tasks = [gen_fn(rng) for gen_fn in GENERATORS for _ in range(10)]
    mc_tasks = []
    for i, r in enumerate(pq.read_table(work_dir / ".cache/eval/mmlu_college_chemistry_test.parquet").to_pylist()):
        opts = "\n".join(f"{chr(65+j)}. {c}" for j, c in enumerate(r["choices"]))
        q = f"{r['question'].strip()}\n{opts}\nChoose the single best option letter (A, B, C, or D) and put it inside \\boxed{{}}."
        mc_tasks.append({"suite": "mmlu_college_chemistry", "id": str(i), "question": q, "answer_type": "mc", "ground_truth": chr(65 + int(r["answer"]))})
    for subj in ("middle_school_chemistry", "high_school_chemistry", "college_chemistry"):
        for i, r in enumerate(pq.read_table(work_dir / f".cache/eval-zh/{subj}-val.parquet").to_pylist()):
            opts = "\n".join(f"{k}. {r[k]}" for k in "ABCD")
            q = f"{r['question'].strip()}\n{opts}\n请选出唯一正确的选项字母（A、B、C 或 D），并将其写入 \\boxed{{}} 中。"
            mc_tasks.append({"suite": f"ceval_{subj}", "id": str(i), "question": q, "answer_type": "mc", "ground_truth": str(r["answer"]).strip().upper()})

    def _gen(prompts: list[str], max_new: int) -> list[str]:
        outs = []
        for s in range(0, len(prompts), batch_size):
            enc = tok(prompts[s : s + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_l = enc["input_ids"].shape[1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for row in g:
                outs.append(tok.decode(row[in_l:], skip_special_tokens=True))
        return outs

    q_prompts = [format_rival_prompt(tok, t["question"]) for t in quant_tasks]
    mc_prompts = [format_rival_prompt(tok, t["question"]) for t in mc_tasks]

    for b in budgets:
        rpath = out_dir / f"thinking-eval-report-{b}.json"
        if rpath.is_file():
            continue
        q_resps = _gen(q_prompts, b)
        q_strict = q_relax = 0
        for t, resp in zip(quant_tasks, q_resps):
            _, _, sc = score_c1_response(resp, t)
            q_strict += int(sc)
            q_relax += int(score_relaxed(resp, t))
        mc_resps = _gen(mc_prompts, b)
        suites = {}
        for t, resp in zip(mc_tasks, mc_resps):
            _, _, sc = score_c1_response(resp, t)
            rl = score_relaxed(resp, t)
            st = suites.setdefault(t["suite"], {"total": 0, "strict_correct": 0, "relaxed_correct": 0})
            st["total"] += 1
            st["strict_correct"] += int(sc)
            st["relaxed_correct"] += int(rl)
        for v in suites.values():
            v["strict_acc"] = v["strict_correct"] / v["total"]
            v["relaxed_acc"] = v["relaxed_correct"] / v["total"]
        rep = {
            "model": model_dir.name,
            "max_new_tokens": b,
            "quant_130": {"total": len(quant_tasks), "strict_correct": q_strict, "strict_acc": q_strict / len(quant_tasks), "relaxed_correct": q_relax, "relaxed_acc": q_relax / len(quant_tasks)},
            "mc_thinking": suites,
        }
        rpath.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        mc_summary = {k: f"{v['strict_correct']}/{v['total']} (rel={v['relaxed_correct']})" for k, v in suites.items()}
        print(f"[rival:{model_dir.name}:b={b}] quant130={q_strict}/{len(quant_tasks)} (relax={q_relax}) mc={json.dumps(mc_summary)}", flush=True)

    del model
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--rival", type=str, required=True, choices=sorted(RIVAL_REGISTRY.keys()))
    p.add_argument("--cache-root", type=Path, default=Path("/content/hf_cache_rivals"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cleanup-cache", action="store_true")
    args = p.parse_args()

    spec = RIVAL_REGISTRY[args.rival]
    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = resolve_local_model(spec["repo"], args.cache_root)

    if not spec["thinking_only"]:
        if not (args.out / "text-scores.json").is_file():
            run_sub(args.work_dir, ["text_eval.py", "--primary-panel", "primary-panel.json", "--model", str(model_dir), "--out", str(args.out)], f"{args.rival}-text")
        if not (args.out / "scores.json").is_file():
            run_sub(args.work_dir, ["evaluate.py", "--model", str(model_dir), "--out", str(args.out)], f"{args.rival}-zeroshot")
        if not (args.out / "chinese-chemistry-scores.json").is_file():
            run_sub(args.work_dir, ["chinese_chemistry_eval.py", "score", "--model", str(model_dir), "--out", str(args.out)], f"{args.rival}-zh")
        if not (args.out / "qm9-scores.json").is_file():
            run_sub(args.work_dir, ["qm9_eval.py", "score", "--model", str(model_dir), "--out", str(args.out)], f"{args.rival}-qm9")
        if not (args.out / "tmqmg-scores.json").is_file():
            try:
                run_tmqmg(args.work_dir, model_dir, args.out)
            except Exception as e:
                print(f"[rival-warn] tmqmg failed for {args.rival}: {e}", flush=True)
        if not (args.out / "harness-scores.json").is_file():
            run_sub(args.work_dir, ["harness_eval.py", "--model", str(model_dir), "--out", str(args.out)], f"{args.rival}-harness")
        if not (args.out / "chembench-analytical-scores.json").is_file():
            run_sub(args.work_dir, ["chembench_eval.py", "--model", str(model_dir), "--out", str(args.out)], f"{args.rival}-chembench-analytical")

    run_rival_thinking(args.work_dir, model_dir, args.out, budgets=spec["budgets"], batch_size=spec["batch"], trust_remote_code=spec["trust_remote_code"])

    if args.cleanup_cache and model_dir.is_dir():
        shutil.rmtree(model_dir, ignore_errors=True)
    print(f"[rival] COMPLETED {args.rival} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
