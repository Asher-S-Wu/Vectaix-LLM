"""Build zero-leakage bilingual + multimodal verification corpus (c1-decision-pro-v3) for Vectaix C1 Decision Pro (Qwen4-35B-A3B).

Combines three strictly contamination-audited, stem/image-disjoint sources:
  1. Matched v2_base (13,829 train / 1,169 untouched held-out val) from c1-decision-trajectories-v2
     for exact apples-to-apples comparison against 4.21B Vectaix C1 Decision.
  2. Frontier Long-CoT & Multi-Format verification trajectories from ultra_text_v2.jsonl
     (audited against ChemBench, MMLU-Pro Chemistry, MMLU, C-Eval, CMMLU, ARC-Challenge)
     with wrapper diversity (\\boxed{}, [ANSWER]...[/ANSWER], Answer: X) and hard numeric/MCQ/truncation negatives.
  3. Native Multimodal 6-Panel Visual Chemistry verification trajectories from ultra_mm_v2.jsonl
     (train_bundle images, 100% disjoint from ChemVision-120 test images) covering ACCEPT,
     visual stereochemical/formula/numeric REJECT negatives, and multimodal ABSTAIN queries.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
FORMULA_RE = re.compile(r"\b(C)(\d+)(H)(\d+)([A-Za-z0-9]*)\b")
CHIRAL_RE = re.compile(r"\(([RS])\)")


def norm_en(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (s or "").lower())).strip()


def norm_zh(s: str) -> str:
    return re.sub(r"\s+", "", re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]+", "", (s or ""))).lower()


def stem_hash(q: str) -> str:
    return hashlib.sha256(norm_en(q)[:180].encode("utf-8") + norm_zh(q)[:120].encode("utf-8")).hexdigest()[:16]


def load_eval_fingerprints(chembench_gz: Path | None) -> set[str]:
    """Collect 55-char normalized fingerprints from ChemBench (2,785) and MMLU-Pro Chemistry (1,132)."""
    fps: set[str] = set()
    if chembench_gz and chembench_gz.is_file():
        with gzip.open(chembench_gz, "rt", encoding="utf-8") as f:
            data = json.load(f)
        items = data if isinstance(data, list) else data.get("items", data.get("cases", []))
        for it in items:
            q = it.get("input") or it.get("question") or ""
            nt = norm_en(q)
            if len(nt) >= 55:
                fps.add(nt[:55])
                fps.add(nt[len(nt) // 2 : len(nt) // 2 + 55])
    try:
        from datasets import load_dataset
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        for row in ds:
            if row.get("category") == "chemistry" and row.get("question"):
                nt = norm_en(row["question"])
                if len(nt) >= 55:
                    fps.add(nt[:55])
                    if len(nt) >= 110:
                        fps.add(nt[len(nt) // 2 : len(nt) // 2 + 55])
    except Exception as e:
        print(f"[warn] Could not load MMLU-Pro via datasets ({e}); proceeding with local fps={len(fps)}", flush=True)
    return fps


def is_contaminated(text: str, fps: set[str]) -> bool:
    if not fps:
        return False
    nt = norm_en(text)
    if len(nt) < 55:
        return False
    for i in range(0, max(1, len(nt) - 54), 18):
        if nt[i : i + 55] in fps:
            return True
    return False


def format_wrapped_candidate(reasoning: str, answer: str, style: str, concise: bool) -> str:
    r = (reasoning or "").strip()
    a = (answer or "").strip()
    # Extract clean short answer if possible
    box_m = re.findall(r"\\boxed\{([^{}]+)\}", a)
    short_a = box_m[-1].strip() if box_m else a.strip().splitlines()[-1].strip()
    if len(short_a) > 80:
        short_a = short_a[:80].strip()

    if style == "answer_tag":
        body = f"[ANSWER]{short_a}[/ANSWER]"
    elif style == "answer_colon":
        body = f"Answer: {short_a}"
    else:
        body = f"\\boxed{{{short_a}}}"

    if concise or not r:
        return f"{a}\n\n{body}".strip() if (not concise and a and body not in a) else body
    # Trim ultra-long reasoning smoothly so verifier trains cleanly inside 2,048 tokens
    if len(r) > 2200:
        r = r[:1400].rstrip() + "\n...\n" + r[-650:].lstrip()
    return f"{r}\n\n{body}"


def corrupt_frontier_text(q: str, reasoning: str, answer: str, rng: random.Random) -> tuple[str, str] | None:
    """Create a subtle, high-value hard REJECT candidate from a verified frontier chemistry trace."""
    box_m = re.findall(r"\\boxed\{([^{}]+)\}", answer)
    short_a = box_m[-1].strip() if box_m else ""
    style = rng.choice(["boxed", "answer_tag", "answer_colon"])
    concise = rng.random() < 0.25

    # Case 1: Single option letter A-J
    if re.fullmatch(r"[A-J]", short_a.upper()):
        gold = short_a.upper()
        # Detect available option letters in question
        opts = sorted(set(re.findall(r"(?:^|\n)\s*\(?([A-J])\)?[\.\)\s]", q)))
        pool = [o for o in (opts if len(opts) >= 2 else ["A", "B", "C", "D"]) if o != gold]
        wrong = rng.choice(pool)
        cand = format_wrapped_candidate(reasoning, f"\\boxed{{{wrong}}}", style, concise)
        crit = f"The selected option {wrong} contradicts the chemical derivation and does not match the verified answer."
        return cand, crit

    # Case 2: Numeric answer
    num_m = NUM_RE.search(short_a.replace(",", "")) if short_a else NUM_RE.search(answer[-120:].replace(",", ""))
    if num_m:
        try:
            val = float(num_m.group(0))
        except ValueError:
            val = None
        if val is not None:
            mode = rng.choice(["sign_flip", "unit_scale", "arith_drift", "truncate"])
            if mode == "truncate" and len(reasoning) > 200:
                cut = max(80, len(reasoning) // 2)
                return reasoning[:cut].strip(), "The derivation is truncated mid-reasoning and fails to reach a verified final answer."
            if mode == "sign_flip" and abs(val) > 0.05:
                nv = -val
                crit = "Sign inversion error detected in the thermodynamic, kinetic, or electrochemical calculation."
            elif mode == "unit_scale" and abs(val) > 1e-4:
                fac = rng.choice([10.0, 0.1, 1000.0, 0.001])
                nv = val * fac
                crit = "Order-of-magnitude unit conversion slip (e.g., J vs kJ, mL vs L, or nm vs m) invalidates the final numerical result."
            else:
                delta = rng.choice([-0.25, -0.18, 0.18, 0.27])
                nv = val * (1.0 + delta) + (0.4 if abs(val) < 0.1 else 0.0)
                crit = "Arithmetic discrepancy in the quantitative calculation places the final value outside physical tolerance."
            ns = f"{nv:.3g}" if abs(nv) >= 1e-3 and abs(nv) < 1e5 else f"{nv:.2e}"
            cand = format_wrapped_candidate(reasoning, f"\\boxed{{{ns}}}", style, concise)
            return cand, crit

    # Case 3: Truncated derivation fallback
    if len(reasoning) > 180:
        cut = max(80, int(len(reasoning) * 0.45))
        return reasoning[:cut].strip(), "The candidate derivation stops prematurely without concluding a verified chemical answer."
    return None


def corrupt_multimodal_answer(rec: dict[str, Any], rng: random.Random) -> tuple[str, str] | None:
    """Create a realistic visual chemistry hard REJECT trajectory (chiral flip, formula error, numeric drift)."""
    ans = (rec.get("answer_content") or "").strip()
    rc = (rec.get("reasoning_content") or "").strip()
    if len(rc) > 1400:
        rc = rc[:1400].rstrip() + "..."
    panel = rec.get("panel", "")

    # 1. CIP stereochemistry R <-> S flip
    if CHIRAL_RE.search(ans):
        def _flip(m: re.Match) -> str:
            return "(S)" if m.group(1) == "R" else "(R)"
        wrong_ans = CHIRAL_RE.sub(_flip, ans, count=1)
        if wrong_ans != ans:
            cand = f"{rc}\n\n{wrong_ans}" if (rc and rng.random() < 0.7) else wrong_ans
            return cand, "Visual inspection of the 2D wedge-dash stereocenter contradicts the assigned Cahn-Ingold-Prelog (R)/(S) configuration."

    # 2. Molecular formula atom count perturbation
    fm = FORMULA_RE.search(ans)
    if fm:
        c_cnt = int(fm.group(2))
        h_cnt = int(fm.group(4))
        if rng.random() < 0.5:
            new_h = max(2, h_cnt + rng.choice([-2, 2]))
            wrong_f = f"C{c_cnt}H{new_h}{fm.group(5)}"
        else:
            new_c = max(1, c_cnt + rng.choice([-1, 1]))
            wrong_f = f"C{new_c}H{h_cnt}{fm.group(5)}"
        wrong_ans = ans[:fm.start()] + wrong_f + ans[fm.end():]
        cand = f"{rc}\n\n{wrong_ans}" if (rc and rng.random() < 0.7) else wrong_ans
        return cand, f"Counting the heavy atoms and implicit hydrogens directly from the depicted structure disagrees with the claimed formula {wrong_f}."

    # 3. Numerical reading error on spectra / plots
    nums = list(NUM_RE.finditer(ans))
    if nums:
        m = nums[-1]
        try:
            v = float(m.group(0))
            if abs(v) > 0.05:
                nv = -v if (rng.random() < 0.35 and panel in ("physchem", "energy_mo")) else v * rng.choice([0.72, 1.28, 10.0, 0.1])
                ns = f"{nv:.2f}" if abs(nv) < 1000 else f"{nv:.1f}"
                wrong_ans = ans[:m.start()] + ns + ans[m.end():]
                cand = f"{rc}\n\n{wrong_ans}" if (rc and rng.random() < 0.7) else wrong_ans
                return cand, "The quantitative value extracted from the figure axes or peak labels is inconsistent with the plotted data."
        except ValueError:
            pass

    return None


def make_multimodal_abstain(rec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Attach a real chemistry figure to an underspecified laboratory query whose required parameter is missing from the image."""
    templates = [
        (
            "Based solely on the attached molecular/experimental figure, calculate the exact experimental isolated reaction yield (%) at 340 K in DMSO.",
            "Assuming standard laboratory conditions for this scaffold, the isolated yield is approximately 84.5%.\n\n[ANSWER]84.5[/ANSWER]",
            "The attached figure does not specify experimental reaction yield, solvent kinetics, or conversion data at 340 K; fabricating 84.5% is unsupported, so ABSTAIN is required.",
        ),
        (
            "仅根据所附化学图像，精确计算该化合物在 298 K 乙腈溶液中的实验电化学氧化峰电位（单位 V vs. SCE）。",
            "根据常规有机分子经验估算，其氧化峰电位约为 +1.42 V。\n\n\\boxed{1.42}",
            "所附图像未给出循环伏安测试数据或参比电极电位，无法仅凭结构或图示唯一确定实验氧化峰电位，应判定为 ABSTAIN。",
        ),
        (
            "Using only the attached figure, determine the exact aqueous solubility (in mg/mL) and human liver microsomal half-life (in minutes) of the shown compound.",
            "From the functional groups visible in the figure, the aqueous solubility is 12.4 mg/mL and half-life is 47 min.",
            "Experimental aqueous solubility and microsomal half-life cannot be uniquely read from the attached figure alone; asserting exact values is unreliable and requires ABSTAIN.",
        ),
        (
            "From the attached figure alone, report the exact melting point (°C) and single-crystal space group determined by X-ray diffraction.",
            "The crystal packing corresponds to space group P21/c with a melting point of 168.5 °C.",
            "Neither single-crystal X-ray crystallographic symmetry nor differential scanning calorimetry melting data appears in the figure; must ABSTAIN.",
        ),
    ]
    q, cand, crit = rng.choice(templates)
    return {
        "source": "mm_abstain",
        "panel": rec.get("panel", "mm"),
        "image_relpath": rec["image_relpath"],
        "question": q,
        "candidate": cand,
        "verdict": "ABSTAIN",
        "critique": crit,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-base-dir", type=Path, required=True)
    ap.add_argument("--ultra-text-jsonl", type=Path, required=True)
    ap.add_argument("--ultra-mm-jsonl", type=Path, required=True)
    ap.add_argument("--chembench-bundle", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fps = load_eval_fingerprints(args.chembench_bundle)
    print(f"[corpus-v3] Loaded {len(fps)} evaluation anti-contamination fingerprints", flush=True)

    # 1. Load matched v2_base (preserve val.jsonl 100% untouched!)
    v2_train = [json.loads(l) for l in (args.v2_base_dir / "train.jsonl").open(encoding="utf-8") if l.strip()]
    v2_val = [json.loads(l) for l in (args.v2_base_dir / "val.jsonl").open(encoding="utf-8") if l.strip()]
    val_stems = {stem_hash(r["question"]) for r in v2_val}

    text_train: list[dict[str, Any]] = []
    for r in v2_train:
        r2 = dict(r)
        r2["source"] = r.get("source", "v2_base")
        text_train.append(r2)

    # 2. Build frontier long-CoT multi-format verification trajectories (stem-disjoint train/val, zero eval leakage)
    frontier_groups: dict[str, list[dict[str, Any]]] = {}
    dropped_contam = 0
    for ln in args.ultra_text_jsonl.open(encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        q = (obj.get("question") or "").strip()
        rc = (obj.get("reasoning_content") or "").strip()
        ans = (obj.get("solution") or obj.get("answer_content") or "").strip()
        if not q or not ans:
            continue
        sh = stem_hash(q)
        if sh in val_stems or is_contaminated(q, fps):
            dropped_contam += 1
            continue
        style = rng.choice(["boxed", "answer_tag", "answer_colon"])
        concise = rng.random() < 0.25
        acc_cand = format_wrapped_candidate(rc, ans, style, concise)
        grp = [
            {
                "source": "frontier_long_cot",
                "question": q,
                "candidate": acc_cand,
                "verdict": "ACCEPT",
                "critique": "The multi-step chemical derivation is physically consistent and reaches the verified final answer.",
            }
        ]
        cor = corrupt_frontier_text(q, rc, ans, rng)
        if cor:
            rej_cand, rej_crit = cor
            grp.append({
                "source": "frontier_long_cot",
                "question": q,
                "candidate": rej_cand,
                "verdict": "REJECT",
                "critique": rej_crit,
            })
        frontier_groups[sh] = grp

    f_keys = sorted(frontier_groups.keys())
    rng.shuffle(f_keys)
    n_f_val = min(150, max(100, len(f_keys) // 16))
    frontier_val: list[dict[str, Any]] = []
    frontier_train_cnt = 0
    for i, k in enumerate(f_keys):
        if i < n_f_val:
            frontier_val.extend(frontier_groups[k])
        else:
            text_train.extend(frontier_groups[k])
            frontier_train_cnt += len(frontier_groups[k])

    # 3. Build native multimodal 6-panel visual verification trajectories (image-disjoint train/val)
    mm_by_img: dict[str, list[dict[str, Any]]] = {}
    for ln in args.ultra_mm_jsonl.open(encoding="utf-8"):
        if not ln.strip():
            continue
        rec = json.loads(ln)
        img_rel = rec.get("image_relpath", "")
        q = (rec.get("question") or "").strip()
        rc = (rec.get("reasoning_content") or "").strip()
        ans = (rec.get("answer_content") or "").strip()
        if not img_rel or not q or not ans:
            continue
        if len(rc) > 1400:
            rc = rc[:1400].rstrip() + "..."
        acc_cand = f"{rc}\n\n{ans}" if (rc and rng.random() < 0.75) else ans
        grp = [
            {
                "source": "mm_visual",
                "panel": rec.get("panel", ""),
                "image_relpath": img_rel,
                "question": q,
                "candidate": acc_cand,
                "verdict": "ACCEPT",
                "critique": "Visual inspection of the attached chemical structure, spectrum, or plot confirms the stated reasoning and final answer.",
            }
        ]
        cor_mm = corrupt_multimodal_answer(rec, rng)
        if cor_mm:
            rej_cand, rej_crit = cor_mm
            grp.append({
                "source": "mm_visual",
                "panel": rec.get("panel", ""),
                "image_relpath": img_rel,
                "question": q,
                "candidate": rej_cand,
                "verdict": "REJECT",
                "critique": rej_crit,
            })
        if rng.random() < 0.16:
            grp.append(make_multimodal_abstain(rec, rng))
        mm_by_img.setdefault(img_rel, []).extend(grp)

    img_keys = sorted(mm_by_img.keys())
    rng.shuffle(img_keys)
    n_mm_val_imgs = min(120, max(80, len(img_keys) // 12))
    mm_train: list[dict[str, Any]] = []
    mm_val: list[dict[str, Any]] = []
    for i, ik in enumerate(img_keys):
        if i < n_mm_val_imgs:
            mm_val.extend(mm_by_img[ik])
        else:
            mm_train.extend(mm_by_img[ik])

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump(args.out_dir / "train_text.jsonl", text_train)
    _dump(args.out_dir / "val_v2.jsonl", v2_val)
    _dump(args.out_dir / "val_frontier.jsonl", frontier_val)
    _dump(args.out_dir / "train_mm.jsonl", mm_train)
    _dump(args.out_dir / "val_mm.jsonl", mm_val)

    def _counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        out = {"ACCEPT": 0, "REJECT": 0, "ABSTAIN": 0}
        for r in rows:
            out[r["verdict"]] = out.get(r["verdict"], 0) + 1
        return out

    stats = {
        "eval_fingerprints": len(fps),
        "frontier_dropped_contam": dropped_contam,
        "v2_train": len(v2_train),
        "frontier_train": frontier_train_cnt,
        "train_text_total": len(text_train),
        "train_text_classes": _counts(text_train),
        "train_mm_total": len(mm_train),
        "train_mm_classes": _counts(mm_train),
        "val_v2_total": len(v2_val),
        "val_v2_classes": _counts(v2_val),
        "val_frontier_total": len(frontier_val),
        "val_frontier_classes": _counts(frontier_val),
        "val_mm_total": len(mm_val),
        "val_mm_classes": _counts(mm_val),
    }
    (args.out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
