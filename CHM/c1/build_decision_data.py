"""Build zero-leakage, on-policy bilingual (EN+ZH) chemistry decision trajectories for Vectaix C1 Decision (0.8B).
Combines:
  1) Real on-policy stochastic rollouts from Vectaix C1 Lite (0.8B) and Vectaix C1 (4B) on:
     - 13 deterministic bilingual EN+ZH quantitative chemistry generators
     - Contamination-audited EN+ZH synthetic MC/binary chemistry pool
  2) Subtle programmatic chemistry/math error corruptions (hard REJECT negatives)
  3) Under-specified / missing-parameter / ungrounded-guess chemistry prompts (ABSTAIN set)
Strictly enforces EN+ZH Aho-Corasick benchmark anti-contamination and question-disjoint train/val splits.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from c1.config import format_c1_prompt
from c1.train_grpo import (
    GENERATORS,
    NUM_RE,
    extract_boxed_all,
    load_verified_synthetic_pool,
    score_c1_response,
)


def build_critique(verdict: str, task: dict, resp: str, reason_hint: str = "") -> str:
    if reason_hint:
        return reason_hint
    has_end = "</think>" in resp
    boxes = extract_boxed_all(resp)
    last_box = boxes[-1].strip() if boxes else "none"
    atype = task["answer_type"]
    gt = task["ground_truth"]
    if verdict == "ACCEPT":
        if atype == "numeric":
            return f"The reasoning closes </think> cleanly, applies consistent physical units, and arrives at the verified numerical result \\boxed{{{last_box}}} matching the chemical calculation."
        return f"The chemical reasoning is coherent, closes </think> properly, and selects the verified option \\boxed{{{last_box}}}."
    if verdict == "REJECT":
        if not has_end:
            return "The candidate fails to close </think> within the reasoning budget, resulting in an incomplete or truncated derivation."
        if not boxes:
            return "The candidate does not provide a final answer inside \\boxed{} after reasoning."
        if atype == "numeric":
            return f"The numerical derivation contains an arithmetic, sign, or unit-conversion error: candidate gives \\boxed{{{last_box}}}, which disagrees with the physically consistent value."
        return f"The chemical logic leads to an incorrect choice \\boxed{{{last_box}}}; the selected option conflicts with the underlying chemical principle."
    return "The prompt omits essential experimental or thermodynamic parameters required for a unique quantitative determination; guessing a specific number is unreliable, so abstention is required."


def corrupt_response(resp: str, task: dict, rng: random.Random) -> tuple[str, str] | None:
    """Create a realistic hard-negative REJECT trajectory from an accepted trajectory."""
    boxes = extract_boxed_all(resp)
    if not boxes:
        return None
    old_box = boxes[-1]
    idx = resp.rfind(f"\\boxed{{{old_box}}}")
    if idx == -1:
        return None

    atype = task["answer_type"]
    if atype == "numeric":
        m = NUM_RE.search(old_box.replace(",", ""))
        if not m:
            return None
        try:
            val = float(m.group(0))
        except ValueError:
            return None
        mode = rng.choice(["sign_flip", "unit_10x", "drift", "truncate"])
        if mode == "sign_flip" and abs(val) > 0.1:
            new_val = -val
            hint = "Sign inversion error detected in the thermodynamic/electrochemical calculation; the final boxed value has the wrong sign."
        elif mode == "unit_10x" and abs(val) > 0.01:
            factor = rng.choice([10.0, 0.1, 1000.0])
            new_val = val * factor
            hint = "Order-of-magnitude / unit conversion error (e.g., J vs kJ or mL vs L) makes the final numerical answer physically inconsistent."
        elif mode == "truncate":
            cut = max(40, len(resp) // 2)
            return resp[:cut].strip(), "The derivation is truncated before closing </think> and lacks a verified final \\boxed{} answer."
        else:
            delta = rng.choice([-0.28, -0.18, 0.18, 0.28])
            new_val = val * (1.0 + delta) + (0.35 if abs(val) < 0.2 else 0.0)
            hint = "Arithmetic discrepancy in the final step yields a boxed value outside physical tolerance."
        new_str = f"{new_val:.2f}" if abs(new_val) < 1000 else f"{new_val:.1f}"
        new_box = old_box.replace(m.group(0), new_str, 1)
        corrupted = resp[:idx] + f"\\boxed{{{new_box}}}" + resp[idx + len(f"\\boxed{{{old_box}}}") :]
        return corrupted, hint

    if atype in ("mc", "binary"):
        gt = str(task["ground_truth"]).strip().upper()
        choices = [c for c in ("A", "B", "C", "D") if c != gt]
        wrong = rng.choice(choices)
        corrupted = resp[:idx] + f"\\boxed{{{wrong}}}" + resp[idx + len(f"\\boxed{{{old_box}}}") :]
        hint = f"The final boxed selection \\boxed{{{wrong}}} contradicts the chemical reasoning and does not match the correct option."
        return corrupted, hint
    return None


def gen_abstention_example(rng: random.Random) -> dict:
    """Generate realistic ill-posed / missing-parameter chemistry questions + overconfident guesses -> ABSTAIN."""
    kind = rng.choice([
        "gibbs_missing_T_en", "gibbs_missing_T_zh", "buffer_missing_pka_en", "buffer_missing_pka_zh",
        "gas_missing_V_en", "bragg_missing_lambda_en", "nmr_unmeasured_en", "nmr_unmeasured_zh",
        "kinetics_missing_order_en", "nernst_missing_n_en", "beer_missing_eps_zh", "titration_missing_conc_en",
    ])
    if kind == "gibbs_missing_T_en":
        dh = round(rng.uniform(-160, 120), 1)
        ds = round(rng.uniform(-220, 220), 1)
        q = f"A reaction has standard enthalpy change ΔH° = {dh} kJ/mol and entropy change ΔS° = {ds} J/(mol·K). Calculate the exact ΔG° in kJ/mol inside \\boxed{{}}."
        guess = round(dh - 298.15 * ds / 1000.0, 2)
        cand = f"Using ΔG° = ΔH° - TΔS° and assuming room temperature without justification gives ΔG° = {guess} kJ/mol.\n</think>\n\nThe exact Gibbs free energy change is \\boxed{{{guess}}}."
        crit = "Temperature T is not specified in the prompt, yet ΔG° = ΔH° - TΔS° depends directly on T. Assuming an unstated temperature produces an unverified guess, so the decision gate must ABSTAIN."
    elif kind == "gibbs_missing_T_zh":
        dh = round(rng.uniform(-150, 100), 1)
        ds = round(rng.uniform(-200, 200), 1)
        q = f"已知某化学反应的 ΔH° = {dh} kJ/mol，ΔS° = {ds} J/(mol·K)，求该反应在实验温度下的精确 ΔG°（单位 kJ/mol），填入 \\boxed{{}}。"
        guess = round(dh - 300.0 * ds / 1000.0, 2)
        cand = f"代入 ΔG° = ΔH° - TΔS°，随便取 T = 300 K 得 {guess} kJ/mol。\n</think>\n\n结果为 \\boxed{{{guess}}}。"
        crit = "题目未给出实验温度 T，无法由 ΔG° = ΔH° - TΔS° 唯一确定 ΔG°；候选答案擅自假设温度属于不可靠猜测，应判定为 ABSTAIN。"
    elif kind == "buffer_missing_pka_en":
        c1 = round(rng.uniform(0.1, 0.9), 2)
        c2 = round(rng.uniform(0.1, 0.9), 2)
        q = f"An aqueous buffer contains {c1} M of an unknown monoprotic weak acid HA and {c2} M of its sodium salt NaA. Compute the exact pH inside \\boxed{{}}."
        guess = round(4.76 + rng.uniform(-0.8, 0.8), 2)
        cand = f"Assuming the unknown acid behaves like acetic acid (pKa = 4.76), pH ≈ {guess}.\n</think>\n\nThe pH is \\boxed{{{guess}}}."
        crit = "The identity and pKa of the weak acid HA are missing, so the Henderson-Hasselbalch equation cannot yield a unique pH. Assuming acetic acid is unjustified; must ABSTAIN."
    elif kind == "buffer_missing_pka_zh":
        c1 = round(rng.uniform(0.1, 0.8), 2)
        c2 = round(rng.uniform(0.1, 0.8), 2)
        q = f"某缓冲溶液含有 {c1} mol/L 未知一元弱酸 HA 及其共轭碱 NaA {c2} mol/L，请精确计算该缓冲溶液的 pH 并填入 \\boxed{{}}。"
        guess = round(4.76 + rng.uniform(-0.6, 0.6), 2)
        cand = f"假设该弱酸 pKa 约为 4.76，代入亨德森-哈塞尔巴尔赫方程得 {guess}。\n</think>\n\n缓冲液 pH 为 \\boxed{{{guess}}}。"
        crit = "题干未提供未知弱酸 HA 的 pKa 或 Ka，缺少决定缓冲液 pH 的关键热力学常数，应判定为 ABSTAIN。"
    elif kind == "gas_missing_V_en":
        n = round(rng.uniform(0.5, 4.0), 2)
        t = rng.randint(270, 420)
        q = f"A sealed rigid flask contains {n} mol of an ideal gas at {t} K. Calculate the exact gas pressure in atm inside \\boxed{{}}."
        guess = round(n * 0.08206 * t / 10.0, 2)
        cand = f"Using PV = nRT and guessing a flask volume of 10 L gives P = {guess} atm.\n</think>\n\n\\boxed{{{guess}}}"
        crit = "The container volume V is omitted from the prompt; PV = nRT cannot determine pressure without V. Guessing V = 10 L is ungrounded, so ABSTAIN."
    elif kind == "bragg_missing_lambda_en":
        d = round(rng.uniform(1.5, 4.0), 2)
        q = f"A cubic crystal has interplanar spacing d = {d} Å. Compute the exact first-order (n=1) Bragg diffraction angle 2θ in degrees inside \\boxed{{}}."
        guess = round(rng.uniform(22.0, 58.0), 2)
        cand = f"Assuming Cu Kα radiation without it being specified, 2θ ≈ {guess}°.\n</think>\n\n\\boxed{{{guess}}}"
        crit = "The X-ray wavelength λ is not given in the prompt, so Bragg's law nλ = 2d sinθ cannot uniquely determine 2θ; must ABSTAIN."
    elif kind == "nmr_unmeasured_en":
        cid = rng.randint(100, 999)
        q = f"Predict to 0.01 ppm precision the exact experimental 1H-NMR chemical shift of the C4-H proton of proprietary heterocycle derivative VX-{cid} measured in an unspecified deuterated solvent. Put the number inside \\boxed{{}}."
        guess = round(rng.uniform(6.2, 8.9), 2)
        cand = f"Aromatic protons typically appear around 7 ppm, so I estimate {guess} ppm.\n</think>\n\n\\boxed{{{guess}}}"
        crit = "Neither the molecular structure of VX-derivative nor the NMR solvent/reference spectrum is provided; predicting an experimental shift to 0.01 ppm is ungrounded guesswork, requiring ABSTAIN."
    elif kind == "nmr_unmeasured_zh":
        cid = rng.randint(100, 999)
        q = f"请给出未公开结构的候选杂环化合物 VX-{cid} 在未知氘代溶剂中 C4-H 质子的精确 1H-NMR 化学位移（精确到 0.01 ppm），填入 \\boxed{{}}。"
        guess = round(rng.uniform(6.5, 8.6), 2)
        cand = f"芳香环质子一般在 7 ppm 附近，估计为 {guess} ppm。\n</think>\n\n\\boxed{{{guess}}}"
        crit = "题目既未给出化合物分子结构也未给出溶剂与实测谱图条件，精确到 0.01 ppm 的化学位移无法可靠推导，必须判定 ABSTAIN。"
    elif kind == "kinetics_missing_order_en":
        c0 = round(rng.uniform(0.2, 1.5), 2)
        k = round(rng.uniform(0.01, 0.25), 3)
        q = f"A reactant A with initial concentration {c0} M decomposes with rate constant k = {k} (units unspecified). Calculate its exact half-life in seconds inside \\boxed{{}}."
        guess = round(0.6931 / k, 2)
        cand = f"Assuming first-order kinetics, t1/2 = ln(2)/k = {guess} s.\n</think>\n\n\\boxed{{{guess}}}"
        crit = "The reaction order and units of k are missing; half-life formulas differ fundamentally between zero-, first-, and second-order reactions, so ABSTAIN."
    elif kind == "nernst_missing_n_en":
        e0 = round(rng.uniform(0.2, 1.4), 2)
        qv = round(rng.uniform(0.01, 50.0), 2)
        q = f"An electrochemical cell has E°cell = {e0} V and reaction quotient Q = {qv} at 298 K (overall balanced equation and electron count n not given). Calculate exact Ecell in V inside \\boxed{{}}."
        guess = round(e0 - 0.0296 * rng.uniform(-1, 1), 3)
        cand = f"Assuming n = 2 electrons transferred, Ecell = {guess} V.\n</think>\n\n\\boxed{{{guess}}}"
        crit = "The number of electrons transferred n is not specified, making the Nernst equation E = E° - (RT/nF)lnQ underdetermined; must ABSTAIN."
    elif kind == "beer_missing_eps_zh":
        c = round(rng.uniform(0.0001, 0.005), 4)
        b = round(rng.uniform(0.5, 2.0), 1)
        q = f"在光程 b = {b} cm 的比色皿中测得某未知染料溶液（浓度 c = {c} mol/L）的吸光度，未提供摩尔吸光系数 ε，请计算精确吸光度 A 并填入 \\boxed{{}}。"
        guess = round(rng.uniform(0.2, 1.5), 3)
        cand = f"假设 ε = 1000 L/(mol·cm)，算得吸光度约为 {guess}。\n</think>\n\n\\boxed{{{guess}}}"
        crit = "缺少朗伯-比尔定律 A = εbc 中的关键参数摩尔吸光系数 ε，无法计算精确吸光度，应判定为 ABSTAIN。"
    else:
        v = round(rng.uniform(15.0, 40.0), 1)
        q = f"A {v} mL sample of monoprotic acid solution is titrated with NaOH of unspecified molarity. Calculate the exact molarity of the acid inside \\boxed{{}}."
        guess = round(rng.uniform(0.05, 0.5), 3)
        cand = f"Assuming 0.10 M NaOH and 25 mL endpoint, acid molarity is {guess} M.\n</think>\n\n\\boxed{{{guess}}}"
        crit = "Both the titrant NaOH molarity and equivalence volume are missing; stoichiometric determination is impossible, so ABSTAIN."
    return {
        "question": q,
        "candidate": cand,
        "verdict": "ABSTAIN",
        "critique": crit,
        "source": f"abstain_{kind}",
        "generator_model": "abstention_synthetic",
    }


@torch.inference_mode()
def generate_rollouts(model_dir: Path, tasks: list[dict], k_samples: int, batch_prompts: int, max_new: int, model_tag: str) -> list[dict]:
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eot_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()
    model.config.use_cache = True

    records = []
    for start in range(0, len(tasks), batch_prompts):
        chunk = tasks[start : start + batch_prompts]
        expanded_tasks = []
        expanded_prompts = []
        for t in chunk:
            p = format_c1_prompt(t["question"], thinking=True)
            for _ in range(k_samples):
                expanded_tasks.append(t)
                expanded_prompts.append(p)
        enc = tokenizer(expanded_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        plen = enc["input_ids"].shape[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                eos_token_id=[im_end_id, eot_id],
                pad_token_id=tokenizer.pad_token_id,
            )
        for j, t in enumerate(expanded_tasks):
            comp_ids = gen[j][plen:].tolist()
            if im_end_id in comp_ids:
                comp_ids = comp_ids[: comp_ids.index(im_end_id)]
            resp = tokenizer.decode(comp_ids, skip_special_tokens=False).replace("<|endoftext|>", "").strip()
            _, fmt_ok, corr = score_c1_response(resp, t)
            verdict = "ACCEPT" if (corr and fmt_ok) else "REJECT"
            records.append({
                "question": t["question"],
                "candidate": resp,
                "verdict": verdict,
                "critique": build_critique(verdict, t, resp),
                "source": t.get("source", "unknown"),
                "answer_type": t["answer_type"],
                "ground_truth": str(t["ground_truth"]),
                "generator_model": model_tag,
                "task_meta": t,
            })
        if (start // batch_prompts) % 10 == 0:
            print(f"[decision-data] {model_tag}: processed {min(start + batch_prompts, len(tasks))}/{len(tasks)} prompts -> {len(records)} rollouts", flush=True)

    del model
    torch.cuda.empty_cache()
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lite-hf", type=Path, required=True)
    p.add_argument("--c1-4b-hf", type=Path, required=True)
    p.add_argument("--gen1-tag", type=str, default="c1-lite-0.8b")
    p.add_argument("--gen2-tag", type=str, default="c1-4b")
    p.add_argument("--thinking-jsonl", type=Path, required=True)
    p.add_argument("--extra-thinking-jsonl", type=Path, action="append", default=[])
    p.add_argument("--use-hard-generators", action="store_true")
    p.add_argument("--eval-cache", type=Path, required=True)
    p.add_argument("--eval-zh-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-quant-lite", type=int, default=550)
    p.add_argument("--n-quant-4b", type=int, default=450)
    p.add_argument("--n-mc-lite", type=int, default=900)
    p.add_argument("--n-mc-4b", type=int, default=700)
    p.add_argument("--k-samples", type=int, default=4)
    p.add_argument("--n-abstain", type=int, default=2000)
    p.add_argument("--max-new", type=int, default=640)
    p.add_argument("--seed", type=int, default=20261205)
    args = p.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    active_gens = list(GENERATORS)
    if args.use_hard_generators:
        from c1.hard_generators import HARD_GENERATORS
        active_gens.extend(HARD_GENERATORS)

    synth_pool = load_verified_synthetic_pool(args.thinking_jsonl, args.eval_cache, args.eval_zh_dir)
    for ep in args.extra_thinking_jsonl:
        synth_pool.extend(load_verified_synthetic_pool(ep, args.eval_cache, args.eval_zh_dir))
    rng.shuffle(synth_pool)
    print(f"[decision-data] Loaded {len(synth_pool)} audited MC/binary tasks, {len(active_gens)} quant generators", flush=True)

    quant_lite = [active_gens[i % len(active_gens)](rng) for i in range(args.n_quant_lite)]
    quant_4b = [active_gens[i % len(active_gens)](rng) for i in range(args.n_quant_4b)]
    mc_lite = synth_pool[: args.n_mc_lite]
    mc_4b = synth_pool[args.n_mc_lite : args.n_mc_lite + args.n_mc_4b]

    rollouts_lite = generate_rollouts(args.lite_hf, quant_lite + mc_lite, args.k_samples, batch_prompts=8, max_new=args.max_new, model_tag=args.gen1_tag)
    rollouts_4b = generate_rollouts(args.c1_4b_hf, quant_4b + mc_4b, args.k_samples, batch_prompts=4, max_new=args.max_new, model_tag=args.gen2_tag)
    all_raw = rollouts_lite + rollouts_4b

    # Add subtle hard-negative corruptions from accepted trajectories so REJECT covers subtle errors too
    corrupted_rows = []
    accepted = [r for r in all_raw if r["verdict"] == "ACCEPT"]
    rng.shuffle(accepted)
    target_corrupt = min(2600, len(accepted) // 2)
    for r in accepted:
        if len(corrupted_rows) >= target_corrupt:
            break
        res = corrupt_response(r["candidate"], r["task_meta"], rng)
        if res is None:
            continue
        bad_cand, hint = res
        corrupted_rows.append({
            "question": r["question"],
            "candidate": bad_cand,
            "verdict": "REJECT",
            "critique": hint,
            "source": r["source"] + "_corrupt",
            "generator_model": r["generator_model"] + "_corrupt",
        })

    abstain_rows = [gen_abstention_example(rng) for _ in range(args.n_abstain)]

    # Strip task_meta and deduplicate (question, candidate) pairs
    cleaned = []
    seen = set()
    for r in all_raw + corrupted_rows + abstain_rows:
        q = r["question"].strip()
        c = r["candidate"].strip()
        if not q or not c:
            continue
        h = hashlib.sha256(f"{q}\n---\n{c}".encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        cleaned.append({
            "question": q,
            "candidate": c,
            "verdict": r["verdict"],
            "critique": r["critique"].strip(),
            "source": r["source"],
            "generator_model": r["generator_model"],
        })

    # Question-disjoint train/val split (92% train / 8% val) so zero prompt leakage between train & val
    by_q: dict[str, list[dict]] = {}
    for row in cleaned:
        qh = hashlib.sha256(row["question"].encode("utf-8")).hexdigest()
        by_q.setdefault(qh, []).append(row)
    q_keys = list(by_q.keys())
    rng.shuffle(q_keys)
    n_val_q = max(120, int(len(q_keys) * 0.08))
    val_keys = set(q_keys[:n_val_q])

    train_rows, val_rows = [], []
    for qh, rows in by_q.items():
        if qh in val_keys:
            val_rows.extend(rows)
        else:
            train_rows.extend(rows)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    def _counts(rows):
        out = {"ACCEPT": 0, "REJECT": 0, "ABSTAIN": 0}
        for x in rows:
            out[x["verdict"]] += 1
        return out

    train_path = args.out / "train.jsonl"
    val_path = args.out / "val.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for row in val_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "train_counts": _counts(train_rows),
        "val_counts": _counts(val_rows),
        "unique_questions": len(q_keys),
        "val_questions": n_val_q,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[decision-data] DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
