"""Full-parameter Verifiable Chemistry RLVR (GRPO) for Vectaix C1 (Qwen3.5 native Hybrid Thinking format)."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_scale_corpus import build_chinese_guard, build_english_guard, zh_norm
from corpus import norm
from c1.config import export_verified_c1_hf, format_c1_prompt

NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def en_overlap(text: str, en_guard) -> bool:
    return any(True for _ in en_guard.iter(" " + norm(text) + " "))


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
# 12 Deterministic Bilingual (EN + ZH) Quantitative Chemistry Generators
# ---------------------------------------------------------------------------

def gen_buffer_ph(rng: random.Random):
    acids = [("acetic acid", 4.76), ("formic acid", 3.75), ("lactic acid", 3.86),
             ("benzoic acid", 4.20), ("propanoic acid", 4.87), ("hypochlorous acid", 7.53), ("H2PO4-", 7.21)]
    name, pka = rng.choice(acids)
    c_ha = round(rng.uniform(0.08, 0.65), 2)
    c_a = round(rng.uniform(0.08, 0.65), 2)
    ph = pka + math.log10(c_a / c_ha)
    q = (f"Calculate the pH at 25 C of an aqueous buffer containing {c_ha:.2f} M {name} (pKa = {pka:.2f}) "
         f"and {c_a:.2f} M of its conjugate base. Give the numerical pH rounded to 2 decimal places inside \\boxed{{}}.")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(ph, 2), "abs_tol": 0.04, "rel_tol": 0.015, "source": "gen_buffer_ph"}


def gen_buffer_ph_zh(rng: random.Random):
    acids = [("乙酸", 4.76), ("甲酸", 3.75), ("苯甲酸", 4.20), ("丙酸", 4.87), ("次氯酸", 7.53)]
    name, pka = rng.choice(acids)
    c_ha = round(rng.uniform(0.10, 0.60), 2)
    c_a = round(rng.uniform(0.10, 0.60), 2)
    ph = pka + math.log10(c_a / c_ha)
    q = (f"在 25 °C 下，配制含 {c_ha:.2f} M {name}（pKa = {pka:.2f}）与 {c_a:.2f} M 其共轭碱的缓冲溶液，"
         "计算该缓冲溶液的 pH 值（保留两位小数），并将最终数值写入 \\boxed{} 中。")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(ph, 2), "abs_tol": 0.04, "rel_tol": 0.015, "source": "gen_buffer_ph_zh"}


def gen_ideal_gas(rng: random.Random):
    n = round(rng.uniform(0.25, 4.50), 2)
    t_c = rng.randint(0, 180)
    v = round(rng.uniform(2.0, 25.0), 2)
    p = (n * 0.082057 * (t_c + 273.15)) / v
    q = (f"An ideal gas sample of {n:.2f} mol occupies {v:.2f} L at {t_c} C. "
         "Using R = 0.08206 L*atm/(mol*K), calculate the pressure in atm (rounded to 2 decimal places) inside \\boxed{}.")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(p, 2), "abs_tol": 0.03, "rel_tol": 0.02, "source": "gen_ideal_gas"}


def gen_thermo_gibbs(rng: random.Random):
    dh = round(rng.uniform(-220.0, 180.0), 1)
    ds = round(rng.uniform(-240.0, 240.0), 1)
    temp = rng.choice([298, 300, 350, 400, 500, 600])
    dg = dh - temp * (ds / 1000.0)
    q = (f"A reaction has Delta H = {dh:.1f} kJ/mol and Delta S = {ds:.1f} J/(mol*K). "
         f"Calculate Delta G (in kJ/mol) at T = {temp} K and put the final number inside \\boxed{{}}.")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(dg, 2), "abs_tol": 0.2, "rel_tol": 0.02, "source": "gen_thermo_gibbs"}


def gen_thermo_gibbs_zh(rng: random.Random):
    dh = round(rng.uniform(-200.0, 160.0), 1)
    ds = round(rng.uniform(-220.0, 220.0), 1)
    temp = rng.choice([298, 300, 350, 400, 500])
    dg = dh - temp * (ds / 1000.0)
    q = (f"某反应的标准焓变 ΔH° = {dh:.1f} kJ/mol，标准熵变 ΔS° = {ds:.1f} J/(mol·K)。"
         f"计算在 T = {temp} K 时的标准吉布斯自由能变 ΔG°（单位 kJ/mol），将数值写入 \\boxed{{}}。")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(dg, 2), "abs_tol": 0.2, "rel_tol": 0.02, "source": "gen_thermo_gibbs_zh"}


def gen_kinetics_halflife(rng: random.Random):
    t_half = round(rng.uniform(4.0, 45.0), 1)
    n0 = round(rng.uniform(0.40, 2.50), 2)
    mult = rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    t = round(t_half * mult, 1)
    nt = n0 * (0.5 ** (t / t_half))
    q = (f"A first-order decomposition has half-life {t_half:.1f} min. Starting from {n0:.2f} M, "
         f"calculate the remaining concentration (in M) after {t:.1f} min inside \\boxed{{}}.")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(nt, 4), "abs_tol": 0.01, "rel_tol": 0.025, "source": "gen_kinetics"}


def gen_electrochem_cell(rng: random.Random):
    couples = [("Ag+/Ag", 0.80), ("Cu2+/Cu", 0.34), ("Fe3+/Fe2+", 0.77), ("Ni2+/Ni", -0.25),
               ("Zn2+/Zn", -0.76), ("Fe2+/Fe", -0.44), ("Pb2+/Pb", -0.13), ("Mg2+/Mg", -2.37)]
    c1, c2 = rng.sample(couples, 2)
    cath, an = (c1, c2) if c1[1] > c2[1] else (c2, c1)
    q = (f"A galvanic cell at 298 K uses {cath[0]} (E0 = {cath[1]:+.2f} V) and {an[0]} (E0 = {an[1]:+.2f} V) "
         "half-cells under standard conditions. Calculate E0_cell in V inside \\boxed{}.")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(cath[1] - an[1], 2), "abs_tol": 0.02, "rel_tol": 0.015, "source": "gen_electrochem"}


def gen_nernst(rng: random.Random):
    e0 = round(rng.uniform(0.40, 1.60), 2)
    n_e = rng.choice([1, 2])
    q_val = rng.choice([0.001, 0.01, 0.1, 10.0, 100.0, 1000.0])
    e = e0 - (0.05916 / n_e) * math.log10(q_val)
    q = (f"At 298 K, an electrochemical cell with n = {n_e} electrons transferred has E0_cell = {e0:.2f} V "
         f"and reaction quotient Q = {q_val:g}. Using E = E0 - (0.05916/n)*log10(Q), calculate E in V (to 3 decimal places) inside \\boxed{{}}.")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(e, 3), "abs_tol": 0.015, "rel_tol": 0.015, "source": "gen_nernst"}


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
    if n > 0: parts.append(f"N{n}" if n > 1 else "N")
    if o > 0: parts.append(f"O{o}" if o > 1 else "O")
    if hal > 0: parts.append(f"Cl{hal}" if hal > 1 else "Cl")
    formula = "".join(parts)
    if rng.random() < 0.4:
        q = f"计算中性有机分子 {formula} 的不饱和度（IHD），将整数结果写入 \\boxed{{}} 中。"
    else:
        q = f"Calculate the index of hydrogen deficiency (IHD) for the neutral molecule {formula}. Put the integer inside \\boxed{{}}."
    return {"question": q, "answer_type": "numeric", "ground_truth": float(ihd), "abs_tol": 0.01, "rel_tol": 0.001, "source": "gen_ihd"}


def gen_bragg(rng: random.Random):
    lam = rng.choice([1.5406, 0.7107])
    theta_deg = rng.choice([12.0, 15.0, 18.0, 20.0, 22.5, 25.0, 30.0, 35.0])
    d = lam / (2.0 * math.sin(math.radians(theta_deg)))
    q = (f"In XRD with wavelength lambda = {lam:.4f} A, a first-order (n = 1) peak appears at theta = {theta_deg:.1f} degrees. "
         "Use Bragg's law to calculate the interplanar spacing d in Angstroms (A) inside \\boxed{}.")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(d, 3), "abs_tol": 0.02, "rel_tol": 0.02, "source": "gen_bragg"}


def gen_stoich(rng: random.Random):
    m_caco3 = round(rng.uniform(5.0, 40.0), 1)
    v_stp = (m_caco3 / 100.09) * 22.414
    q = (f"Pure CaCO3 (molar mass 100.09 g/mol) of mass {m_caco3:.1f} g reacts completely with excess HCl: "
         "CaCO3 + 2 HCl -> CaCl2 + H2O + CO2. Calculate the CO2 volume at STP (22.414 L/mol) in liters (L) inside \\boxed{}.")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(v_stp, 2), "abs_tol": 0.05, "rel_tol": 0.02, "source": "gen_stoich"}


def gen_beer_lambert(rng: random.Random):
    eps = rng.choice([1200, 2500, 4000, 6500, 8000, 12500])
    b_cm = rng.choice([0.5, 1.0, 2.0])
    conc = round(rng.uniform(0.00002, 0.00018), 5)
    abs_val = eps * b_cm * conc
    q = (f"A solution has molar absorptivity epsilon = {eps} L/(mol*cm) and concentration c = {conc:.5f} mol/L "
         f"in a cuvette of path length b = {b_cm:.1f} cm. Calculate the absorbance A = epsilon*b*c inside \\boxed{{}}.")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(abs_val, 3), "abs_tol": 0.015, "rel_tol": 0.02, "source": "gen_beer_lambert"}


def gen_freezing_point(rng: random.Random):
    solutes = [("glucose (non-electrolyte, i = 1)", 1), ("NaCl (ideal strong electrolyte, i = 2)", 2),
               ("CaCl2 (ideal strong electrolyte, i = 3)", 3)]
    name, i_van = rng.choice(solutes)
    molality = round(rng.uniform(0.15, 1.20), 2)
    dtf = i_van * 1.86 * molality
    tf = -dtf
    q = (f"Calculate the freezing point (in C) of an aqueous {molality:.2f} molal solution of {name}, "
         "given Kf(water) = 1.86 C/m and normal freezing point 0.00 C. Put the freezing point in C inside \\boxed{}.")
    return {"question": q, "answer_type": "numeric", "ground_truth": round(tf, 2), "abs_tol": 0.04, "rel_tol": 0.02, "source": "gen_freezing_point"}


GENERATORS = [
    gen_buffer_ph, gen_buffer_ph_zh, gen_ideal_gas, gen_thermo_gibbs, gen_thermo_gibbs_zh,
    gen_kinetics_halflife, gen_electrochem_cell, gen_nernst, gen_ihd, gen_bragg, gen_stoich,
    gen_beer_lambert, gen_freezing_point,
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
            if atype not in ("mc", "binary") or gt not in ("A", "B", "C", "D"):
                continue
            if en_overlap(q, en_guard):
                continue
            if zh_guard is not None and any(True for _ in zh_guard.iter(zh_norm(q))):
                continue
            pool.append({"question": q, "answer_type": atype, "ground_truth": gt, "source": f"synth_{atype}"})
    return pool


def score_c1_response(response: str, task: dict) -> tuple[float, bool, bool]:
    # Prompt already ends with "<think>\n", so valid response contains reasoning + "</think>" + answer + "\boxed{...}"
    clean = response.split("<|im_end|>")[0]
    end_think = clean.find("</think>")
    boxes = extract_boxed_all(clean)
    fmt_ok = False
    if end_think != -1 and boxes:
        think_body = clean[:end_think].strip()
        last_box_pos = clean.rfind("\\boxed{")
        if 20 <= len(think_body) <= 8000 and end_think < last_box_pos:
            fmt_ok = True

    correct = False
    if boxes:
        extracted = boxes[-1].strip()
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


def sequence_logprobs(model, full_ids, prompt_lens, pad_id, chunk_size: int = 512):
    """Chunked log-prob computation over 248K vocab — avoids materializing full [B, L, 248320] FP32 logits."""
    attn = (full_ids != pad_id).long()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model(input_ids=full_ids, attention_mask=attn, use_cache=False).last_hidden_state[:, :-1, :].contiguous()
    targets = full_ids[:, 1:].contiguous()

    bsz, seqlen = targets.shape
    mask = torch.zeros((bsz, seqlen), dtype=torch.bool, device=full_ids.device)
    for i, plen in enumerate(prompt_lens):
        comp_mask = (targets[i] != pad_id)
        if plen > 0:
            comp_mask[: max(0, plen - 1)] = False
        mask[i] = comp_mask

    h_flat = hidden.reshape(-1, hidden.size(-1))
    t_flat = targets.reshape(-1)
    m_flat = mask.reshape(-1)
    idx_valid = torch.nonzero(m_flat, as_tuple=False).squeeze(-1)
    tok_logp_flat = torch.zeros(t_flat.shape, dtype=torch.float32, device=full_ids.device)
    if idx_valid.numel() == 0:
        return tok_logp_flat.view(bsz, seqlen), mask

    lm_head = model.lm_head

    def _chunk_lp(h_c, t_c):
        logits_c = lm_head(h_c).float()
        return -F.cross_entropy(logits_c, t_c, reduction="none")

    lp_parts = []
    h_val = h_flat[idx_valid]
    t_val = t_flat[idx_valid]
    for start in range(0, idx_valid.numel(), chunk_size):
        h_c = h_val[start : start + chunk_size]
        t_c = t_val[start : start + chunk_size]
        if torch.is_grad_enabled():
            lp_parts.append(checkpoint(_chunk_lp, h_c, t_c, use_reentrant=False))
        else:
            lp_parts.append(_chunk_lp(h_c, t_c))
    tok_logp_flat[idx_valid] = torch.cat(lp_parts, dim=0)
    return tok_logp_flat.view(bsz, seqlen), mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init-hf", type=Path, required=True)
    p.add_argument("--thinking-jsonl", type=Path, default=None)
    p.add_argument("--extra-thinking-jsonl", type=Path, action="append", default=[])
    p.add_argument("--eval-cache", type=Path, required=True)
    p.add_argument("--eval-zh-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--grad-micro", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=640)
    p.add_argument("--lr", type=float, default=1.5e-6)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--synth-ratio", type=float, default=0.35)
    p.add_argument("--use-hard-generators", action="store_true")
    p.add_argument("--hard-mine-n", type=int, default=0)
    p.add_argument("--optim", choices=("adamw", "adamw8bit"), default="adamw")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--ref-cpu-offload", action="store_true")
    p.add_argument("--seed", type=int, default=20261204)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.init_hf, local_files_only=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.convert_tokens_to_ids("<|endoftext|>")
    tpl_src = args.init_hf / "chat_template.jinja"

    active_generators = list(GENERATORS)
    if args.use_hard_generators:
        from c1.hard_generators import HARD_GENERATORS
        active_generators.extend(HARD_GENERATORS)

    synth_pool = load_verified_synthetic_pool(args.thinking_jsonl, args.eval_cache, args.eval_zh_dir)
    for extra_p in args.extra_thinking_jsonl:
        synth_pool.extend(load_verified_synthetic_pool(extra_p, args.eval_cache, args.eval_zh_dir))
    print(f"[c1-grpo] generators={len(active_generators)} verified_synth_pool={len(synth_pool)} synth_ratio={args.synth_ratio}", flush=True)

    policy = AutoModelForCausalLM.from_pretrained(args.init_hf, local_files_only=True, dtype=torch.bfloat16).to("cuda")
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Optional Pass@4 Hard Mining: retain strictly golden-difficulty prompts (1 <= correct <= 3) so GRPO maximizes non-zero group variance!
    if args.hard_mine_n > 0 and len(synth_pool) > 64:
        rng.shuffle(synth_pool)
        cand_pool = synth_pool[: min(args.hard_mine_n, len(synth_pool))]
        policy.eval()
        policy.config.use_cache = True
        tokenizer.padding_side = "left"
        mined = []
        easy = zero = 0
        eos_ids = [im_end_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")]
        with torch.inference_mode():
            for s in range(0, len(cand_pool), 4):
                sub = cand_pool[s : s + 4]
                exp_p = [format_c1_prompt(t["question"], thinking=True) for t in sub for _ in range(4)]
                enc = tokenizer(exp_p, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                in_l = enc["input_ids"].shape[1]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    gen = policy.generate(**enc, max_new_tokens=min(args.max_new_tokens, 960), do_sample=True, temperature=0.8, top_p=0.95, eos_token_id=eos_ids, pad_token_id=pad_id)
                for idx_t, t in enumerate(sub):
                    hits = 0
                    for k in range(4):
                        row = gen[idx_t * 4 + k][in_l:].tolist()
                        if im_end_id in row:
                            row = row[: row.index(im_end_id)]
                        txt = tokenizer.decode(row, skip_special_tokens=False)
                        _, _, corr = score_c1_response(txt, t)
                        hits += int(corr)
                    if 1 <= hits <= 3:
                        mined.append(t)
                    elif hits == 4:
                        easy += 1
                    else:
                        zero += 1
                if (s // 4) % 25 == 0:
                    print(f"[hard-mine] scanned={min(s+4, len(cand_pool))}/{len(cand_pool)} golden={len(mined)} easy4/4={easy} hard0/4={zero}", flush=True)
        tokenizer.padding_side = "right"
        policy.config.use_cache = False
        print(f"[hard-mine] DONE scanned={len(cand_pool)} golden={len(mined)} easy4/4={easy} hard0/4={zero}", flush=True)
        if len(mined) >= 40:
            synth_pool = mined

    ref_device = "cpu" if args.ref_cpu_offload else "cuda"
    ref_model = AutoModelForCausalLM.from_pretrained(args.init_hf, local_files_only=True, dtype=torch.bfloat16).to(ref_device).eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    groups = [
        {"params": [x for x in policy.parameters() if x.requires_grad and x.ndim >= 2], "weight_decay": 0.01},
        {"params": [x for x in policy.parameters() if x.requires_grad and x.ndim < 2], "weight_decay": 0.0},
    ]
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        optim = bnb.optim.AdamW8bit(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    else:
        optim = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    metrics_path = args.out / "grpo_metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    def sample_task():
        if synth_pool and rng.random() < args.synth_ratio:
            return rng.choice(synth_pool)
        return rng.choice(active_generators)(rng)

    for step in range(1, args.steps + 1):
        t0 = time.monotonic()
        tasks = [sample_task() for _ in range(args.prompts_per_step)]
        prompts = [format_c1_prompt(t["question"], thinking=True) for t in tasks]

        policy.eval()
        policy.config.use_cache = True
        all_full_seqs = []
        all_plens = []
        all_adv = []
        step_rewards, step_accs, step_fmts, step_lens = [], [], [], []
        active_groups = 0

        with torch.inference_mode():
            for task, prompt in zip(tasks, prompts):
                p_ids = tokenizer.encode(prompt, add_special_tokens=False)
                plen = len(p_ids)
                inp = torch.tensor([p_ids] * args.group_size, dtype=torch.long, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    gen = policy.generate(
                        input_ids=inp,
                        attention_mask=torch.ones_like(inp),
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        eos_token_id=[im_end_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")],
                        pad_token_id=pad_id,
                    )
                g_rewards = []
                g_seqs = []
                for j in range(args.group_size):
                    seq = gen[j].tolist()
                    # Trim trailing pad_id after im_end_id
                    comp_ids = seq[plen:]
                    if im_end_id in comp_ids:
                        cut = comp_ids.index(im_end_id) + 1
                        comp_ids = comp_ids[:cut]
                    full_seq = p_ids + comp_ids
                    resp_text = tokenizer.decode(comp_ids, skip_special_tokens=False)
                    rew, fmt_ok, corr = score_c1_response(resp_text, task)
                    g_rewards.append(rew)
                    step_rewards.append(rew)
                    step_fmts.append(1.0 if fmt_ok else 0.0)
                    step_accs.append(1.0 if corr else 0.0)
                    step_lens.append(len(comp_ids))
                    g_seqs.append(full_seq)

                r_t = torch.tensor(g_rewards, dtype=torch.float32)
                std = float(r_t.std().item())
                if std > 1e-6:
                    active_groups += 1
                    advs = ((r_t - r_t.mean()) / (std + 1e-6)).tolist()
                    all_full_seqs.extend(g_seqs)
                    all_plens.extend([plen] * args.group_size)
                    all_adv.extend(advs)

        policy.config.use_cache = False
        policy.train()
        loss_val, kl_val, grad_val = 0.0, 0.0, 0.0

        if all_full_seqs:
            optim.zero_grad(set_to_none=True)
            total_samples = len(all_full_seqs)
            n_chunks = math.ceil(total_samples / args.grad_micro)
            chunk_batches = []
            for start in range(0, total_samples, args.grad_micro):
                sub_seqs = all_full_seqs[start : start + args.grad_micro]
                sub_plens = all_plens[start : start + args.grad_micro]
                sub_adv = torch.tensor(all_adv[start : start + args.grad_micro], dtype=torch.float32, device="cuda")
                max_l = max(len(s) for s in sub_seqs)
                batch_ids = torch.full((len(sub_seqs), max_l), pad_id, dtype=torch.long)
                for i, s in enumerate(sub_seqs):
                    batch_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                chunk_batches.append((batch_ids, sub_plens, sub_adv))

            ref_lps = []
            if args.ref_cpu_offload:
                torch.cuda.empty_cache()
                ref_model.to("cuda")
            with torch.no_grad():
                for batch_ids, sub_plens, _ in chunk_batches:
                    r_lp, _ = sequence_logprobs(ref_model, batch_ids.to("cuda"), sub_plens, pad_id)
                    ref_lps.append(r_lp.to("cpu") if args.ref_cpu_offload else r_lp)
            if args.ref_cpu_offload:
                ref_model.to("cpu")
                torch.cuda.empty_cache()

            kl_sum = 0.0
            for (batch_ids, sub_plens, sub_adv), ref_lp in zip(chunk_batches, ref_lps):
                b_gpu = batch_ids.to("cuda")
                r_gpu = ref_lp.to("cuda")
                pol_lp, mask = sequence_logprobs(policy, b_gpu, sub_plens, pad_id)
                old_lp = pol_lp.detach()

                log_ratio = torch.clamp(r_gpu - pol_lp, -20.0, 20.0)
                kl_tok = torch.exp(log_ratio) - log_ratio - 1.0  # Schulman unbiased KL
                ratio = torch.exp(torch.clamp(pol_lp - old_lp, -5.0, 5.0))
                pg_tok = -(ratio * sub_adv.unsqueeze(1)) + args.kl_beta * kl_tok
                denom = mask.float().sum().clamp_min(1.0)
                loss = (pg_tok * mask.float()).sum() / denom
                (loss / n_chunks).backward()
                loss_val += float(loss.detach().item()) / n_chunks
                kl_sum += float(((kl_tok.detach() * mask.float()).sum() / denom).item()) / n_chunks

            grad_val = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
            optim.step()
            kl_val = kl_sum

        row = {
            "step": step,
            "reward": round(sum(step_rewards) / len(step_rewards), 4),
            "acc": round(sum(step_accs) / len(step_accs), 4),
            "fmt": round(sum(step_fmts) / len(step_fmts), 4),
            "active_frac": round(active_groups / args.prompts_per_step, 3),
            "kl": round(kl_val, 4),
            "loss": round(loss_val, 4),
            "grad": round(grad_val, 4),
            "avg_len": round(sum(step_lens) / len(step_lens), 1),
            "sec": round(time.monotonic() - t0, 1),
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")
        if step == 1 or step % 5 == 0 or step == args.steps:
            print(json.dumps(row), flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ckpt_dir = args.out / f"hf-step-{step:04d}"
            export_verified_c1_hf(
                policy,
                tokenizer,
                ckpt_dir,
                meta={"stage": "grpo_rlvr", "step": step, "init_hf": str(args.init_hf), "last_metrics": row},
                chat_template_src=tpl_src if tpl_src.is_file() else None,
            )
            for old in args.out.glob("hf-step-*"):
                if old.is_dir() and old.name != ckpt_dir.name:
                    shutil.rmtree(old)
            print(f"[c1-grpo] Saved verified checkpoint {ckpt_dir.name}", flush=True)


if __name__ == "__main__":
    main()
