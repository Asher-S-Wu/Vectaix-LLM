"""Publication-grade frozen + Thinking-mode evaluator for Vectaix C1 (supports Raw Base, Official Instruct, +CPT, +SFT, +GRPO)."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from c1.config import format_c1_prompt
from c1.train_grpo import GENERATORS, extract_boxed_all, score_c1_response


def resolve_local_model(model_ref: str, cache_root: Path) -> Path:
    p = Path(model_ref)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    safe = model_ref.replace("/", "__")
    dst = cache_root / safe
    snapshot_download(repo_id=model_ref, local_dir=str(dst))
    return dst


def run_sub(work_dir: Path, cmd: list[str], label: str) -> int:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    res = subprocess.run([sys.executable, "-u", *cmd], cwd=str(work_dir), capture_output=True, text=True)
    print(res.stdout[-2500:], flush=True)
    if res.returncode != 0:
        print(f"[ERROR] {label} rc={res.returncode}:\n{res.stderr[-2000:]}", flush=True)
    return res.returncode


def run_tmqmg(work_dir: Path, model_dir: Path, out_dir: Path):
    sys.path.insert(0, str(work_dir))
    from evaluate import candidate_scores

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16).cuda().eval()

    pairs = [json.loads(l) for l in (work_dir / "data/tmqmg-eval/pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    q_text = "Which of these two transition-metal complexes has the larger HOMO-LUMO orbital energy gap? The structures are given as SMILES."
    rows = []
    for start in range(0, len(pairs), 32):
        batch = pairs[start : start + 32]
        prompts = []
        for p in batch:
            sa, sb = p["a"]["smiles"], p["b"]["smiles"]
            prompts.append(("tmQMg-gap", "", q_text, [sa, sb], None))
            prompts.append(("tmQMg-gap", "", q_text, [sb, sa], None))
        ll = list(candidate_scores(model, tok, prompts, torch.device("cuda")))
        for i, p in enumerate(batch):
            ab, ba = ll[i * 2 : i * 2 + 2]
            logodds = (ab[0] - ab[1]) - (ba[0] - ba[1])
            gold = float(p["a"]["reference_gap"]) > float(p["b"]["reference_gap"])
            score = 0.5 if logodds == 0 else float((logodds > 0) == gold)
            rows.append({"pair": p.get("pair", start + i), "score": score, "gold_a_larger": gold})
    scores = np.array([r["score"] for r in rows])
    rng = np.random.default_rng(472606)
    lo, hi = np.quantile(rng.choice(scores, (10000, len(scores))).mean(1), [0.025, 0.975])
    rep = {
        "protocol": "tmqmg-gap-ranking-v1",
        "model": model_dir.name,
        "pairs": len(rows),
        "accuracy": float(scores.mean()),
        "bootstrap95": [float(lo), float(hi)],
        "exact_ties": int((scores == 0.5).sum()),
    }
    (out_dir / "tmqmg-scores.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[tmqmg]", json.dumps(rep), flush=True)
    del model
    torch.cuda.empty_cache()


@torch.inference_mode()
def generate_batched(model, tok, prompts: list[str], im_end_id: int, max_new_tokens: int = 640, batch_size: int = 16) -> list[str]:
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
    eos_ids = list({im_end_id, tok.convert_tokens_to_ids("<|endoftext|>")})
    outputs = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
            )
        for row in gen_ids:
            outputs.append(tok.decode(row[in_len:], skip_special_tokens=False).split("<|im_end|>")[0])
    return outputs


def run_thinking_suite(work_dir: Path, model_dir: Path, out_dir: Path, batch_size: int = 16, max_new_tokens: int = 640, report_name: str = "thinking-eval-report.json"):
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16).cuda().eval()

    # 1. Held-out 130-item EN+ZH Deterministic Quantitative Chemistry Suite (unseen seed=999999)
    rng = random.Random(999999)
    quant_tasks = [gen_fn(rng) for gen_fn in GENERATORS for _ in range(10)]
    q_prompts = [format_c1_prompt(t["question"], thinking=True) for t in quant_tasks]
    q_resps = generate_batched(model, tok, q_prompts, im_end_id, max_new_tokens=max_new_tokens, batch_size=batch_size)
    by_src = {}
    q_ok = q_fmt = 0
    for t, resp in zip(quant_tasks, q_resps):
        _, fmt_ok, corr = score_c1_response(resp, t)
        q_ok += int(corr)
        q_fmt += int(fmt_ok)
        st = by_src.setdefault(t["source"], {"total": 0, "correct": 0, "fmt_ok": 0})
        st["total"] += 1
        st["correct"] += int(corr)
        st["fmt_ok"] += int(fmt_ok)
    quant_rep = {
        "total": len(quant_tasks),
        "correct": q_ok,
        "accuracy": q_ok / len(quant_tasks),
        "format_rate": q_fmt / len(quant_tasks),
        "by_source": by_src,
    }
    print(f"[thinking:quant_130] acc={q_ok}/{len(quant_tasks)} ({quant_rep['accuracy']:.1%}) fmt={quant_rep['format_rate']:.1%}", flush=True)

    # 2. Full MMLU College Chemistry (100) + Full C-Eval MS/HS/Col Chemistry (63) in Thinking Mode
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

    mc_prompts = [format_c1_prompt(t["question"], thinking=True) for t in mc_tasks]
    mc_resps = generate_batched(model, tok, mc_prompts, im_end_id, max_new_tokens=max_new_tokens, batch_size=batch_size)
    suites = {}
    for t, resp in zip(mc_tasks, mc_resps):
        _, fmt_ok, corr = score_c1_response(resp, t)
        st = suites.setdefault(t["suite"], {"total": 0, "correct": 0, "fmt_ok": 0, "boxed": 0})
        st["total"] += 1
        st["correct"] += int(corr)
        st["fmt_ok"] += int(fmt_ok)
        st["boxed"] += int(bool(extract_boxed_all(resp)))
    for v in suites.values():
        v["accuracy"] = v["correct"] / v["total"]
    print("[thinking:mc]", json.dumps({k: f"{v['correct']}/{v['total']} ({v['accuracy']:.1%}, fmt={v['fmt_ok']})" for k, v in suites.items()}), flush=True)

    # 3. 6 Bilingual EN+ZH Qualitative Showcases (Think + Direct)
    showcase_specs = [
        ("en_think_gibbs", True, "A reaction has Delta H = -85.0 kJ/mol and Delta S = -150.0 J/(mol*K). Calculate Delta G at 400 K in kJ/mol inside \\boxed{}."),
        ("zh_think_buffer", True, "在 25 °C 下，配制含 0.25 M 乙酸（pKa = 4.76）和 0.50 M 乙酸钠的缓冲溶液，计算该溶液的 pH 值（保留两位小数），并将结果写入 \\boxed{}。"),
        ("en_think_cft", True, "Explain concisely why [Fe(CN)6]4- is diamagnetic whereas [Fe(H2O)6]2+ is paramagnetic with 4 unpaired electrons."),
        ("zh_think_organic", True, "比较苯酚、乙醇和乙酸在水中的酸性强弱，从共轭碱稳定性角度简明解释。"),
        ("en_direct", False, "State the Henderson-Hasselbalch equation and define each term concisely."),
        ("zh_direct", False, "简要说明勒夏特列原理的核心内容。"),
    ]
    sc_prompts = [format_c1_prompt(q, thinking=th) for _, th, q in showcase_specs]
    sc_resps = generate_batched(model, tok, sc_prompts, im_end_id, max_new_tokens=512, batch_size=6)
    showcases = {
        k: {"thinking": th, "question": q, "response": r}
        for (k, th, q), r in zip(showcase_specs, sc_resps)
    }

    report = {"model": model_dir.name, "max_new_tokens": max_new_tokens, "quant_130": quant_rep, "mc_thinking": suites, "showcase": showcases}
    (out_dir / report_name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    del model
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--cache-root", type=Path, default=Path("/content/hf_cache_eval"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--skip-text", action="store_true")
    p.add_argument("--skip-chembench-analytical", action="store_true")
    p.add_argument("--run-thinking", action="store_true")
    p.add_argument("--thinking-max-new", type=int, default=640)
    p.add_argument("--thinking-report-name", type=str, default="thinking-eval-report.json")
    p.add_argument("--gen-batch", type=int, default=16)
    args = p.parse_args()

    model_dir = resolve_local_model(args.model, args.cache_root)
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.skip_text and not (args.out / "text-scores.json").is_file():
        run_sub(args.work_dir, ["text_eval.py", "--primary-panel", "primary-panel.json", "--model", str(model_dir), "--out", str(args.out)], f"{args.tag}-text")
    if not (args.out / "scores.json").is_file():
        run_sub(args.work_dir, ["evaluate.py", "--model", str(model_dir), "--out", str(args.out)], f"{args.tag}-zeroshot")
    if not (args.out / "chinese-chemistry-scores.json").is_file():
        run_sub(args.work_dir, ["chinese_chemistry_eval.py", "score", "--model", str(model_dir), "--out", str(args.out)], f"{args.tag}-zh")
    if not (args.out / "qm9-scores.json").is_file():
        run_sub(args.work_dir, ["qm9_eval.py", "score", "--model", str(model_dir), "--out", str(args.out)], f"{args.tag}-qm9")
    if not (args.out / "tmqmg-scores.json").is_file():
        run_tmqmg(args.work_dir, model_dir, args.out)
    if not (args.out / "harness-scores.json").is_file():
        run_sub(args.work_dir, ["harness_eval.py", "--model", str(model_dir), "--out", str(args.out)], f"{args.tag}-harness")
    if not args.skip_chembench_analytical and not (args.out / "chembench-analytical-scores.json").is_file():
        run_sub(args.work_dir, ["chembench_eval.py", "--model", str(model_dir), "--out", str(args.out)], f"{args.tag}-chembench-analytical")
    if args.run_thinking and not (args.out / args.thinking_report_name).is_file():
        run_thinking_suite(args.work_dir, model_dir, args.out, batch_size=args.gen_batch, max_new_tokens=args.thinking_max_new, report_name=args.thinking_report_name)

    print(f"[c1-eval] Completed stage '{args.tag}' -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
