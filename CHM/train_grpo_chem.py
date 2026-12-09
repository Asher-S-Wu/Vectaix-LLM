"""Phase 4B Verifiable Chemistry RLVR (GRPO) trainer for Vectaix-Chem-1B-Thinking."""
import argparse
import json
import math
from pathlib import Path
import random
import re
import shutil
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaForCausalLM

from build_scale_corpus import build_chinese_guard, build_english_guard, zh_norm
from corpus import norm
from train_h100 import EXPECTED_PARAMS, sha256_file


def en_overlap(text: str, en_guard) -> bool:
    padded = " " + norm(text) + " "
    return any(True for _ in en_guard.iter(padded))


NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)


def extract_boxed_all(text: str) -> list[str]:
    results = []
    idx = 0
    marker = "\\boxed{"
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1].strip())
            idx = i
        else:
            break
    return results


# ---------------------------------------------------------------------------
# 100% Deterministic Parametric Quantitative Chemistry Problem Generators
# ---------------------------------------------------------------------------

def gen_buffer_ph(rng: random.Random):
    acids = [
        ("acetic acid", 4.76),
        ("formic acid", 3.75),
        ("lactic acid", 3.86),
        ("benzoic acid", 4.20),
        ("propanoic acid", 4.87),
        ("hypochlorous acid", 7.53),
        ("dihydrogen phosphate (H2PO4-)", 7.21),
    ]
    name, pka = rng.choice(acids)
    c_ha = round(rng.uniform(0.08, 0.65), 2)
    c_a = round(rng.uniform(0.08, 0.65), 2)
    ph = pka + math.log10(c_a / c_ha)
    q = (
        f"Calculate the pH at 25 C of an aqueous buffer containing {c_ha:.2f} M {name} "
        f"(pKa = {pka:.2f}) and {c_a:.2f} M of its conjugate base. "
        "Give the numerical pH rounded to 2 decimal places inside \\boxed{}."
    )
    return {"question": q, "answer_type": "numeric", "ground_truth": round(ph, 2), "abs_tol": 0.04, "rel_tol": 0.015, "source": "gen_buffer_ph"}


def gen_ideal_gas(rng: random.Random):
    n = round(rng.uniform(0.25, 4.50), 2)
    t_c = rng.randint(0, 180)
    t_k = t_c + 273.15
    v = round(rng.uniform(2.0, 25.0), 2)
    p = (n * 0.082057 * t_k) / v
    q = (
        f"An ideal gas sample of {n:.2f} mol occupies {v:.2f} L at {t_c} C. "
        "Using R = 0.08206 L*atm/(mol*K), calculate the pressure in atm (rounded to 2 decimal places) inside \\boxed{}."
    )
    return {"question": q, "answer_type": "numeric", "ground_truth": round(p, 2), "abs_tol": 0.03, "rel_tol": 0.02, "source": "gen_ideal_gas"}


def gen_thermo_gibbs(rng: random.Random):
    dh = round(rng.uniform(-220.0, 180.0), 1)  # kJ/mol
    ds = round(rng.uniform(-240.0, 240.0), 1)  # J/(mol*K)
    temp = rng.choice([298, 300, 350, 400, 500, 600])
    dg = dh - temp * (ds / 1000.0)
    q = (
        f"A reaction has standard enthalpy change Delta H = {dh:.1f} kJ/mol and standard entropy change "
        f"Delta S = {ds:.1f} J/(mol*K). Calculate the standard Gibbs free energy change Delta G (in kJ/mol) "
        f"at T = {temp} K. Give the final number in kJ/mol inside \\boxed{{}}."
    )
    return {"question": q, "answer_type": "numeric", "ground_truth": round(dg, 2), "abs_tol": 0.2, "rel_tol": 0.02, "source": "gen_thermo_gibbs"}


def gen_kinetics_halflife(rng: random.Random):
    t_half = round(rng.uniform(4.0, 45.0), 1)
    n0 = round(rng.uniform(0.40, 2.50), 2)
    mult = rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    t = round(t_half * mult, 1)
    nt = n0 * (0.5 ** (t / t_half))
    q = (
        f"A first-order decomposition reaction has a half-life of {t_half:.1f} min. "
        f"Starting from an initial concentration of {n0:.2f} M, calculate the remaining concentration (in M) "
        f"after {t:.1f} min. Put the numerical result in M inside \\boxed{{}}."
    )
    return {"question": q, "answer_type": "numeric", "ground_truth": round(nt, 4), "abs_tol": 0.01, "rel_tol": 0.025, "source": "gen_kinetics"}


def gen_electrochem_cell(rng: random.Random):
    couples = [
        ("Ag+/Ag", 0.80), ("Cu2+/Cu", 0.34), ("Fe3+/Fe2+", 0.77),
        ("Ni2+/Ni", -0.25), ("Zn2+/Zn", -0.76), ("Fe2+/Fe", -0.44),
        ("Pb2+/Pb", -0.13), ("Sn2+/Sn", -0.14), ("Mg2+/Mg", -2.37),
    ]
    c1, c2 = rng.sample(couples, 2)
    cath, an = (c1, c2) if c1[1] > c2[1] else (c2, c1)
    e_cell = cath[1] - an[1]
    q = (
        f"A galvanic cell operates at 298 K using the {cath[0]} (E0 = {cath[1]:+.2f} V) and "
        f"{an[0]} (E0 = {an[1]:+.2f} V) half-cells under standard conditions. "
        "Calculate the standard cell potential E0_cell in volts (V) and put the number inside \\boxed{}."
    )
    return {"question": q, "answer_type": "numeric", "ground_truth": round(e_cell, 2), "abs_tol": 0.02, "rel_tol": 0.015, "source": "gen_electrochem"}


def gen_ihd(rng: random.Random):
    c = rng.randint(4, 14)
    n = rng.randint(0, 3)
    hal = rng.randint(0, 2)
    o = rng.randint(0, 4)
    ihd = rng.randint(0, min(8, c))
    h = 2 * c + 2 + n - hal - 2 * ihd
    if h < 0:
        ihd = 0
        h = 2 * c + 2 + n - hal
    parts = [f"C{c}", f"H{h}"]
    if n > 0:
        parts.append(f"N{n}" if n > 1 else "N")
    if o > 0:
        parts.append(f"O{o}" if o > 1 else "O")
    if hal > 0:
        parts.append(f"Cl{hal}" if hal > 1 else "Cl")
    formula = "".join(parts)
    q = (
        f"Calculate the index of hydrogen deficiency (degree of unsaturation, IHD) for the neutral organic molecule "
        f"with molecular formula {formula}. Give the integer value inside \\boxed{{}}."
    )
    return {"question": q, "answer_type": "numeric", "ground_truth": float(ihd), "abs_tol": 0.01, "rel_tol": 0.001, "source": "gen_ihd"}


def gen_bragg(rng: random.Random):
    lam = rng.choice([1.5406, 0.7107])  # Cu K-alpha or Mo K-alpha in Angstrom
    theta_deg = rng.choice([12.0, 15.0, 18.0, 20.0, 22.5, 25.0, 30.0, 35.0])
    d = lam / (2.0 * math.sin(math.radians(theta_deg)))
    q = (
        f"In an X-ray diffraction experiment using wavelength lambda = {lam:.4f} A, a first-order (n = 1) "
        f"diffraction peak is observed at theta = {theta_deg:.1f} degrees (2theta = {2*theta_deg:.1f} degrees). "
        "Use Bragg's law to calculate the interplanar spacing d in Angstroms (A) inside \\boxed{}."
    )
    return {"question": q, "answer_type": "numeric", "ground_truth": round(d, 3), "abs_tol": 0.02, "rel_tol": 0.02, "source": "gen_bragg"}


def gen_stoich(rng: random.Random):
    m_caco3 = round(rng.uniform(5.0, 40.0), 1)  # M = 100.09 g/mol
    n_co2 = m_caco3 / 100.09
    v_stp = n_co2 * 22.414
    q = (
        f"Pure calcium carbonate (CaCO3, molar mass 100.09 g/mol) of mass {m_caco3:.1f} g reacts completely "
        "with excess hydrochloric acid: CaCO3 + 2 HCl -> CaCl2 + H2O + CO2. "
        "Calculate the volume of CO2 gas produced at STP (22.414 L/mol), in liters (L), inside \\boxed{}."
    )
    return {"question": q, "answer_type": "numeric", "ground_truth": round(v_stp, 2), "abs_tol": 0.05, "rel_tol": 0.02, "source": "gen_stoich"}


GENERATORS = [
    gen_buffer_ph,
    gen_ideal_gas,
    gen_thermo_gibbs,
    gen_kinetics_halflife,
    gen_electrochem_cell,
    gen_ihd,
    gen_bragg,
    gen_stoich,
]


def load_verified_synthetic_pool(thinking_jsonl: Path | None, eval_cache: Path, eval_zh_dir: Path | None):
    if not thinking_jsonl or not thinking_jsonl.is_file():
        return []
    en_guard = build_english_guard(eval_cache)
    zh_guard = build_chinese_guard(eval_zh_dir) if (eval_zh_dir and eval_zh_dir.is_dir()) else None
    pool = []
    with thinking_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            atype = rec.get("answer_type", "")
            gt = (rec.get("ground_truth") or "").strip().upper()
            q = (rec.get("question") or "").strip()
            if atype not in ("mc", "binary"):
                continue
            if gt not in ("A", "B", "C", "D"):
                continue
            if en_overlap(q, en_guard):
                continue
            if zh_guard is not None and any(True for _ in zh_guard.iter(zh_norm(q))):
                continue
            pool.append({"question": q, "answer_type": atype, "ground_truth": gt, "source": f"synth_{atype}"})
    return pool


def score_response(response: str, task: dict) -> tuple[float, bool, bool]:
    # Format check: well-formed <think>...</think> + \boxed{...}
    m_think = THINK_RE.search(response)
    m_boxes = extract_boxed_all(response)
    fmt_ok = False
    if m_think and m_boxes:
        think_body = m_think.group(1).strip()
        if 25 <= len(think_body) <= 2200 and response.index("</think>") < response.rfind("\\boxed{"):
            fmt_ok = True

    correct = False
    if m_boxes:
        extracted = m_boxes[-1].strip()
        if task["answer_type"] in ("mc", "binary"):
            m_let = re.search(r"\b([ABCD])\b", extracted.upper())
            if m_let and m_let.group(1) == task["ground_truth"]:
                correct = True
        elif task["answer_type"] == "numeric":
            m_num = NUM_RE.search(extracted.replace(",", ""))
            if m_num:
                try:
                    val = float(m_num.group(0))
                    gt = float(task["ground_truth"])
                    if abs(val - gt) <= max(task.get("abs_tol", 0.02), abs(gt) * task.get("rel_tol", 0.02)):
                        correct = True
                except ValueError:
                    pass

    reward = (0.15 if fmt_ok else 0.0) + (0.85 if correct else 0.0)
    return reward, fmt_ok, correct


def sequence_logprobs(model, full_ids, prompt_lens, pad_id):
    attn = (full_ids != pad_id).long()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=full_ids, attention_mask=attn, use_cache=False).logits
    logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    targets = full_ids[:, 1:]
    tok_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    bsz, seqlen = targets.shape
    mask = torch.zeros((bsz, seqlen), dtype=torch.bool, device=full_ids.device)
    for i, plen in enumerate(prompt_lens):
        comp_mask = (targets[i] != pad_id)
        if plen > 0:
            comp_mask[: max(0, plen - 1)] = False
        mask[i] = comp_mask
    return tok_logp, mask


def export_sharded_hf(model, tokenizer, base_hf, out_dir, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {
        k: v.detach().to("cpu", torch.bfloat16).contiguous()
        for k, v in model.state_dict().items()
        if k != "lm_head.weight"
    }
    model.save_pretrained(out_dir, state_dict=cpu_state, max_shard_size="95MB", safe_serialization=True)
    del cpu_state
    tokenizer.save_pretrained(out_dir)
    if (base_hf / "generation_config.json").is_file():
        shutil.copyfile(base_hf / "generation_config.json", out_dir / "generation_config.json")
    (out_dir / "progress.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    lines = [
        f"{sha256_file(p)}  {p.name}\n"
        for p in sorted(f for f in out_dir.iterdir() if f.is_file() and f.name != "SHA256SUMS")
    ]
    (out_dir / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init-hf", type=Path, required=True)
    p.add_argument("--thinking-jsonl", type=Path, default=None)
    p.add_argument("--eval-cache", type=Path, required=True)
    p.add_argument("--eval-zh-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--grad-micro", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=560)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261202)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.init_hf, local_files_only=True)
    tokenizer.padding_side = "left"
    pad_id = tokenizer.eos_token_id
    tokenizer.pad_token_id = pad_id

    synth_pool = load_verified_synthetic_pool(args.thinking_jsonl, args.eval_cache, args.eval_zh_dir)
    print(f"[grpo] Loaded {len(synth_pool)} contamination-audited synthetic MC/binary tasks + {len(GENERATORS)} parametric quant generators.", flush=True)

    policy = LlamaForCausalLM.from_pretrained(args.init_hf, local_files_only=True, attn_implementation="sdpa").to(device="cuda", dtype=torch.float32)
    if sum(x.numel() for x in policy.parameters()) != EXPECTED_PARAMS:
        raise ValueError("Unexpected parameter count")

    ref_model = LlamaForCausalLM.from_pretrained(args.init_hf, local_files_only=True, attn_implementation="sdpa").to(device="cuda", dtype=torch.bfloat16)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    optim = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    metrics_path = args.out / "grpo_metrics.jsonl"
    t_start = time.monotonic()

    for step in range(1, args.steps + 1):
        t0 = time.monotonic()
        tasks = []
        for _ in range(args.prompts_per_step):
            if synth_pool and rng.random() < 0.45:
                tasks.append(rng.choice(synth_pool))
            else:
                tasks.append(rng.choice(GENERATORS)(rng))

        bos_str = tokenizer.bos_token or ""
        prompts = [f"{bos_str}### User [mode:think]\n{t['question']}\n\n### Assistant\n" for t in tasks]
        expanded_prompts = []
        expanded_tasks = []
        for pr, tk in zip(prompts, tasks):
            for _ in range(args.group_size):
                expanded_prompts.append(pr)
                expanded_tasks.append(tk)

        enc = tokenizer(expanded_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
        input_len = enc["input_ids"].shape[1]

        policy.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gen_ids = policy.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                eos_token_id=pad_id,
                pad_token_id=pad_id,
            )

        rewards = []
        fmt_hits = 0
        acc_hits = 0
        comp_lens = []
        for i in range(len(expanded_tasks)):
            comp_tokens = gen_ids[i, input_len:]
            valid_len = int((comp_tokens != pad_id).sum().item())
            comp_lens.append(valid_len)
            text = tokenizer.decode(comp_tokens, skip_special_tokens=True)
            r, fmt_ok, corr = score_response(text, expanded_tasks[i])
            rewards.append(r)
            fmt_hits += int(fmt_ok)
            acc_hits += int(corr)

        # Compute group-relative advantages
        advantages = torch.zeros(len(rewards), dtype=torch.float32, device="cuda")
        active_indices = []
        for g_idx in range(args.prompts_per_step):
            s = g_idx * args.group_size
            e = s + args.group_size
            grp = torch.tensor(rewards[s:e], dtype=torch.float32, device="cuda")
            std = grp.std()
            if std > 1e-5:
                advantages[s:e] = (grp - grp.mean()) / (std + 1e-6)
                active_indices.extend(range(s, e))

        # Policy update via GRPO on active groups
        policy.train()
        kl_vals = []
        loss_vals = []
        if active_indices:
            optim.zero_grad(set_to_none=True)
            prompt_lens_all = [input_len] * len(expanded_tasks)
            chunks = [active_indices[j : j + args.grad_micro] for j in range(0, len(active_indices), args.grad_micro)]
            for ch in chunks:
                sub_ids = gen_ids[ch]
                sub_adv = advantages[ch]
                sub_plens = [prompt_lens_all[k] for k in ch]
                with torch.no_grad():
                    ref_lp, mask = sequence_logprobs(ref_model, sub_ids, sub_plens, pad_id)
                pol_lp, _ = sequence_logprobs(policy, sub_ids, sub_plens, pad_id)

                # Unbiased per-token KL(policy || ref)
                diff = (ref_lp - pol_lp).clamp(-20.0, 20.0)
                per_tok_kl = torch.exp(diff) - diff - 1.0
                # REINFORCE/GRPO surrogate (on-policy, ratio=1 -> -adv * pol_lp) + KL penalty
                per_tok_loss = -(sub_adv.unsqueeze(1) * pol_lp) + args.kl_beta * per_tok_kl
                denom = mask.float().sum().clamp(min=1.0)
                loss = (per_tok_loss * mask.float()).sum() / denom
                (loss / len(chunks)).backward()

                kl_vals.append(float((per_tok_kl * mask.float()).sum().item() / denom.item()))
                loss_vals.append(float(loss.detach().item()))

            grad = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True).item())
            optim.step()
        else:
            grad = 0.0

        row = {
            "step": step,
            "reward": round(sum(rewards) / len(rewards), 4),
            "acc": round(acc_hits / len(rewards), 4),
            "fmt": round(fmt_hits / len(rewards), 4),
            "active_frac": round(len(active_indices) / len(rewards), 3),
            "kl": round(sum(kl_vals) / max(1, len(kl_vals)), 4),
            "loss": round(sum(loss_vals) / max(1, len(loss_vals)), 4),
            "grad": round(grad, 4),
            "avg_len": round(sum(comp_lens) / len(comp_lens), 1),
            "sec": round(time.monotonic() - t0, 1),
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")
        if step % 5 == 0 or step == 1 or step == args.steps:
            print(json.dumps(row), flush=True)

        if step % args.save_every == 0 or step == args.steps:
            meta = {
                "stage": f"{args.out.name}-step-{step:04d}",
                "init_hf": str(args.init_hf),
                "grpo_step": step,
                "reward": row["reward"],
                "acc": row["acc"],
                "fmt": row["fmt"],
                "elapsed_s": round(time.monotonic() - t_start, 1),
            }
            export_sharded_hf(policy, tokenizer, args.init_hf, args.out / f"hf-step-{step:04d}", meta)
            for old in args.out.glob("hf-step-*"):
                if old.is_dir() and old.name != f"hf-step-{step:04d}":
                    shutil.rmtree(old)
            print(f"[grpo] Saved checkpoint hf-step-{step:04d}", flush=True)


if __name__ == "__main__":
    main()
