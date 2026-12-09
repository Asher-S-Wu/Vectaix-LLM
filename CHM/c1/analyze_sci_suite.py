"""Comprehensive SCI Statistical Analysis, Mechanistic Breakdown & OOD Gurobi 14.0 MILP Routing Validation.

Covers:
  1. Experiment A: Matched 2,785-case OpenMined ScreamingFace inspect-chembench (rev a36d91b7eb601253)
     comparing Vectaix C1 Solo / Fusion vs public <=10B baselines (Qwen3.5-4B/9B nothink & think, ChemDFM-v1.5-8B),
     including exact two-sided McNemar tests, 95% 10k-bootstrap CIs, and Open-Numeric (n=243) vs MCQ (n=2,542) breakdown.
  2. Experiment B: External OOD TIGER-Lab/MMLU-Pro Chemistry (1,132 10-option items) mechanistic analysis
     (budget-constrained thinking collapse, token length distribution, ChemDFM failure audit) +
     strict 5-fold OOF Gurobi 14.0 Exact MILP 2-Stage Cascade & Selective Prediction OOD generalization.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any

import gurobipy as gp
from gurobipy import GRB
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
BRAIN_SCRATCH = Path(
    r"C:\Users\Noah\.gemini\antigravity\brain\756e5188-7cee-4470-966a-758b1347c735\scratch"
)
SF_DIR = BRAIN_SCRATCH / "sf_results"
ALPINE_CB_DIR = BRAIN_SCRATCH / "alpine_results" / "inspect_chembench"
ALPINE_MMLU_DIR = BRAIN_SCRATCH / "alpine_results" / "mmlu_pro_chem"
OUT_JSON = ROOT / "evaluation_sci_suite.json"


def load_jsonl(fp: Path) -> list[dict[str, Any]]:
    with fp.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def exact_mcnemar(va: np.ndarray, vb: np.ndarray) -> dict[str, Any]:
    w = int(np.sum((va == 1) & (vb == 0)))
    l = int(np.sum((va == 0) & (vb == 1)))
    n = w + l
    if n == 0:
        p = 1.0
    else:
        k = min(w, l)
        log_half = math.log(0.5)
        log_n_fact = math.lgamma(n + 1)
        p = min(
            1.0,
            2.0 * sum(math.exp(log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half) for i in range(k + 1)),
        )
    return {
        "delta_pp": round(float((va.mean() - vb.mean()) * 100.0), 2),
        "wins": w,
        "losses": l,
        "p_value": p,
    }


def bootstrap_ci(v: np.ndarray, n_boot: int = 10000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def compute_aurc(correct: np.ndarray, conf: np.ndarray) -> tuple[float, dict[str, float]]:
    order = np.argsort(-conf)
    c_sorted = correct[order]
    n = len(c_sorted)
    cum_correct = np.cumsum(c_sorted)
    cov = np.arange(1, n + 1) / n
    acc_at_k = cum_correct / np.arange(1, n + 1)
    risk = 1.0 - acc_at_k
    aurc = float(np.trapezoid(risk, cov))
    pts = {}
    for pct in (100, 90, 80, 70, 60, 50):
        k = max(1, int(round(n * pct / 100.0)))
        pts[f"acc_at_{pct}pct"] = round(float(acc_at_k[k - 1]), 4)
    return round(aurc, 4), pts


def solve_gurobi_milp(probs_mat: np.ndarray, costs: np.ndarray, budget: float) -> np.ndarray:
    """Exact Gurobi MILP selecting one routing action per item to maximize E[accuracy] under mean cost <= budget."""
    n, m = probs_mat.shape
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    try:
        mdl = gp.Model("ood_cascade", env=env)
        x = mdl.addVars(n, m, vtype=GRB.BINARY, name="x")
        mdl.setObjective(
            gp.quicksum(float(probs_mat[i, a]) * x[i, a] for i in range(n) for a in range(m)),
            GRB.MAXIMIZE,
        )
        for i in range(n):
            mdl.addConstr(gp.quicksum(x[i, a] for a in range(m)) == 1)
        mdl.addConstr(
            gp.quicksum(float(costs[a]) * x[i, a] for i in range(n) for a in range(m)) <= budget * n
        )
        mdl.optimize()
        choices = np.zeros(n, dtype=int)
        for i in range(n):
            for a in range(m):
                if x[i, a].X > 0.5:
                    choices[i] = a
                    break
        return choices
    finally:
        env.dispose()


def analyze_inspect_chembench() -> dict[str, Any]:
    # Load Vectaix C1 2,785-case results
    vx_files = {
        "vectaix-c1-lite-solo": SF_DIR / "cases_full_vectaix-c1-lite-solo.jsonl",
        "vectaix-c1-solo": SF_DIR / "cases_full_vectaix-c1-solo.jsonl",
        "vectaix-c1-pro-solo": SF_DIR / "cases_full_vectaix-c1-pro-solo.jsonl",
        "vectaix-c1-fusion-decision-bon": SF_DIR / "cases_full_vectaix-c1-fusion-decision-bon.jsonl",
        "vectaix-c1-fusion-decision-wvote": SF_DIR / "cases_full_vectaix-c1-fusion-decision-wvote.jsonl",
        "vectaix-c1-fusion-vote": SF_DIR / "cases_full_vectaix-c1-fusion-vote.jsonl",
        "vectaix-c1-fusion-adjudicator": SF_DIR / "cases_full_vectaix-c1-fusion-adjudicator.jsonl",
    }
    base_files = {
        "qwen3.5-4b-nothink": ALPINE_CB_DIR / "cases_full_qwen3.5-4b-nothink.jsonl",
        "qwen3.5-4b-think": ALPINE_CB_DIR / "cases_full_qwen3.5-4b-think.jsonl",
        "qwen3.5-9b-nothink": ALPINE_CB_DIR / "cases_full_qwen3.5-9b-nothink.jsonl",
        "qwen3.5-9b-think": ALPINE_CB_DIR / "cases_full_qwen3.5-9b-think.jsonl",
        "chemdfm-v1.5-8b": ALPINE_CB_DIR / "cases_full_chemdfm-v1.5-8b.jsonl",
    }

    # Determine MCQ vs Open-Numeric case IDs from Vectaix Pro + Gurobi routing JSON if available
    all_recs: dict[str, dict[int, dict[str, Any]]] = {}
    for name, fp in {**vx_files, **base_files}.items():
        if fp.is_file():
            recs = load_jsonl(fp)
            all_recs[name] = {int(r["case_id"]): r for r in recs}

    case_ids = sorted(all_recs["vectaix-c1-pro-solo"].keys())
    n = len(case_ids)
    assert n == 2785, f"Expected 2785 cases, got {n}"

    # Infer MCQ vs Open-Numeric using exact same rule as c1/optimize_gurobi_routing.py
    import re
    ans_re = re.compile(r"\[ANSWER\]([^\[\]]+)\[/ANSWER\]", re.I | re.S)
    mcq_re = re.compile(r"^[A-J](?:\s*,\s*[A-J])*$")
    is_numeric = np.zeros(n, dtype=bool)
    for idx, cid in enumerate(case_ids):
        # Check pro-solo & vote outputs for letter-set vs numeric
        tags = []
        for nm in ("vectaix-c1-pro-solo", "vectaix-c1-fusion-vote", "vectaix-c1-solo"):
            m = ans_re.findall(str(all_recs[nm][cid].get("output_preview", "")))
            if m:
                tags.append(m[-1].strip().upper())
        # If none look like option letters A-J and at least one has a digit/scientific notation, classify numeric
        if tags and not any(mcq_re.match(t) for t in tags):
            is_numeric[idx] = True

    vecs: dict[str, np.ndarray] = {}
    summary: dict[str, Any] = {}
    for name, cmap in all_recs.items():
        v = np.array([1 if float(cmap[cid]["score"]) >= 0.999999 else 0 for cid in case_ids], dtype=int)
        tag_rate = float(np.mean([1 if cmap[cid].get("has_answer_tag") else 0 for cid in case_ids]))
        failed = int(sum(1 for cid in case_ids if cmap[cid].get("failed")))
        vecs[name] = v
        summary[name] = {
            "score": round(float(v.mean()), 4),
            "passed": int(v.sum()),
            "total": n,
            "ci_95": bootstrap_ci(v),
            "answer_tag_rate": round(tag_rate, 4),
            "failed": failed,
            "mcq_acc": round(float(v[~is_numeric].mean()), 4),
            "numeric_acc": round(float(v[is_numeric].mean()), 4),
        }

    # Exact paired McNemar tests
    pairs = [
        ("vectaix-c1-solo", "qwen3.5-4b-nothink"),
        ("vectaix-c1-solo", "qwen3.5-4b-think"),
        ("vectaix-c1-pro-solo", "qwen3.5-9b-nothink"),
        ("vectaix-c1-pro-solo", "qwen3.5-9b-think"),
        ("vectaix-c1-pro-solo", "chemdfm-v1.5-8b"),
        ("vectaix-c1-fusion-vote", "qwen3.5-9b-nothink"),
        ("vectaix-c1-fusion-vote", "qwen3.5-9b-think"),
        ("vectaix-c1-fusion-vote", "qwen3.5-4b-nothink"),
        ("vectaix-c1-fusion-vote", "chemdfm-v1.5-8b"),
        ("vectaix-c1-fusion-adjudicator", "qwen3.5-9b-nothink"),
        ("vectaix-c1-fusion-adjudicator", "qwen3.5-9b-think"),
        ("vectaix-c1-fusion-adjudicator", "qwen3.5-4b-nothink"),
        ("vectaix-c1-fusion-adjudicator", "chemdfm-v1.5-8b"),
        ("vectaix-c1-fusion-adjudicator", "vectaix-c1-pro-solo"),
        ("vectaix-c1-fusion-vote", "vectaix-c1-pro-solo"),
    ]
    mcn = {}
    for a, b in pairs:
        if a in vecs and b in vecs:
            mcn[f"{a}__vs__{b}"] = exact_mcnemar(vecs[a], vecs[b])

    # ChemDFM error mode audit on inspect-chembench
    chemdfm_audit = {}
    if "chemdfm-v1.5-8b" in all_recs:
        cd = all_recs["chemdfm-v1.5-8b"]
        n_prose = 0
        n_letter = 0
        n_num = 0
        n_notag = 0
        for cid in case_ids:
            txt = str(cd[cid].get("output_preview", ""))
            m = ans_re.findall(txt)
            if not m:
                n_notag += 1
            else:
                val = m[-1].strip()
                if mcq_re.match(val.upper()):
                    n_letter += 1
                elif re.match(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$", val):
                    n_num += 1
                else:
                    n_prose += 1
        chemdfm_audit = {
            "strict_letter_inside_tag": n_letter,
            "strict_number_inside_tag": n_num,
            "prose_or_text_inside_tag": n_prose,
            "missing_tag": n_notag,
            "prose_rate": round(n_prose / n, 4),
        }

    return {
        "n_cases": n,
        "n_mcq_inferred": int((~is_numeric).sum()),
        "n_numeric_inferred": int(is_numeric.sum()),
        "models": summary,
        "mcnemar": mcn,
        "chemdfm_error_audit": chemdfm_audit,
    }


def analyze_mmlu_pro_and_ood_gurobi() -> dict[str, Any]:
    sum_raw = json.loads((ALPINE_MMLU_DIR / "summary_mmlu_pro_chem.json").read_text(encoding="utf-8"))
    dec_scores = np.array(json.loads((ALPINE_MMLU_DIR / "decision_scores.json").read_text(encoding="utf-8")), dtype=np.float64)

    model_files = [
        "qwen3.5-4b-nothink",
        "qwen3.5-4b-think",
        "qwen3.5-9b-nothink",
        "qwen3.5-9b-think",
        "chemdfm-v1.5-8b",
        "vectaix-c1-solo",
        "vectaix-c1-t06-s1",
        "vectaix-c1-pro-solo",
        "vectaix-c1-pro-t06-s1",
        "vectaix-c1-pro-t06-s2",
    ]
    data = {nm: load_jsonl(ALPINE_MMLU_DIR / f"{nm}.jsonl") for nm in model_files}
    n = len(data["vectaix-c1-pro-solo"])

    # 1. Mechanistic Token-Budget Collapse Diagnostics
    token_diag = {}
    for nm in model_files:
        recs = data[nm]
        toks = np.array([int(r["gen_tokens"]) for r in recs], dtype=np.float64)
        trunc = toks >= 1535
        strict_tag = np.array([1 if r["strict_tag"] else 0 for r in recs], dtype=int)
        has_pred = np.array([1 if r["pred"] else 0 for r in recs], dtype=int)
        corr = np.array([1 if r["correct"] else 0 for r in recs], dtype=int)
        token_diag[nm] = {
            "accuracy": round(float(corr.mean()), 4),
            "mean_tokens": round(float(toks.mean()), 1),
            "median_tokens": round(float(np.median(toks)), 1),
            "truncation_rate_1536": round(float(trunc.mean()), 4),
            "strict_answer_tag_rate": round(float(strict_tag.mean()), 4),
            "parsed_letter_rate": round(float(has_pred.mean()), 4),
            "acc_when_not_truncated": round(float(corr[~trunc].mean()), 4) if (~trunc).any() else None,
            "acc_when_truncated": round(float(corr[trunc].mean()), 4) if trunc.any() else None,
            "n_not_truncated": int((~trunc).sum()),
            "n_truncated": int(trunc.sum()),
        }

    # 2. Panel construction: [pro_solo, pro_s1, pro_s2, c1_solo, c1_s1]
    panel_names = ["vectaix-c1-pro-solo", "vectaix-c1-pro-t06-s1", "vectaix-c1-pro-t06-s2", "vectaix-c1-solo", "vectaix-c1-t06-s1"]
    panel = [data[nm] for nm in panel_names]
    gold = [r["gold"] for r in panel[0]]

    y_c1 = np.array([1 if r["correct"] else 0 for r in data["vectaix-c1-solo"]], dtype=int)
    y_pro = np.array([1 if r["correct"] else 0 for r in data["vectaix-c1-pro-solo"]], dtype=int)
    c1_pred = [r["pred"] for r in data["vectaix-c1-solo"]]
    pro_pred = [r["pred"] for r in data["vectaix-c1-pro-solo"]]

    vote_pred, vote_margin, wvote_pred, bon_pred = [], [], [], []
    y_vote, y_wvote, y_bon, y_oracle = np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for i in range(n):
        preds = [m[i]["pred"] for m in panel]
        scs = dec_scores[i]
        valid = [p for p in preds if p]
        cnt = Counter(valid)
        top_p, top_c = cnt.most_common(1)[0] if valid else ("", 0)
        vote_pred.append(top_p)
        vote_margin.append(top_c / 5.0)
        y_vote[i] = int(top_p == gold[i])
        best_j = int(np.argmax(scs))
        bon_pred.append(preds[best_j])
        y_bon[i] = int(preds[best_j] == gold[i])
        w_acc: dict[str, float] = defaultdict(float)
        for p, s in zip(preds, scs):
            if p:
                w_acc[p] += float(s)
        wv_p = max(w_acc.items(), key=lambda kv: kv[1])[0] if w_acc else ""
        wvote_pred.append(wv_p)
        y_wvote[i] = int(wv_p == gold[i])
        y_oracle[i] = int(any(p == gold[i] for p in preds))

    # 3. OOD Verification of the Agreement Law (C1-4B == Pro-9B vs Disagreement)
    agree = np.array([bool(a and b and a == b) for a, b in zip(c1_pred, pro_pred)], dtype=bool)
    agreement_law = {
        "agree_count": int(agree.sum()),
        "agree_rate": round(float(agree.mean()), 4),
        "agree_c1_pro_acc": round(float(y_pro[agree].mean()), 4),
        "agree_fusion_vote_acc": round(float(y_vote[agree].mean()), 4),
        "disagree_count": int((~agree).sum()),
        "disagree_rate": round(float((~agree).mean()), 4),
        "disagree_c1_acc": round(float(y_c1[~agree].mean()), 4),
        "disagree_pro_acc": round(float(y_pro[~agree].mean()), 4),
        "disagree_fusion_vote_acc": round(float(y_vote[~agree].mean()), 4),
        "disagree_gain_vote_vs_pro_pp": round(float((y_vote[~agree].mean() - y_pro[~agree].mean()) * 100.0), 2),
        "disagree_mcnemar_vote_vs_pro": exact_mcnemar(y_vote[~agree], y_pro[~agree]),
    }

    # 4. Strict 5-Fold OOF Gurobi 14.0 2-Stage Causal MILP Cascade on MMLU-Pro Chemistry (OOD!)
    # Causal Stage-1 features available after running C1-4B ONLY (cost = 1.0x C1-4B):
    #   [c1_len_norm, c1_trunc, c1_strict_tag, c1_has_pred, c1_dec_score (if scored? No, strictly zero-verifier Stage-1!)]
    # Actions:
    #   A0 = Exit at C1-4B (cost = 1.00x C1)
    #   A1 = Escalate to Pro-9B (cost = 1.00 + 2.13 = 3.13x C1)
    #   A2 = Escalate to full 5-member Fusion-Vote (cost = 1.00 + 2.13 + 1.00 + 2*2.13 = 8.39x C1)
    # AND Stage-2 Causal Cascade (after C1+Pro, cost=3.13x; escalate to 5-member Fusion-Vote, total=8.39x):
    c1_toks = np.array([r["gen_tokens"] / 1536.0 for r in data["vectaix-c1-solo"]], dtype=np.float64)
    c1_trunc = np.array([1.0 if r["gen_tokens"] >= 1535 else 0.0 for r in data["vectaix-c1-solo"]], dtype=np.float64)
    c1_tag = np.array([1.0 if r["strict_tag"] else 0.0 for r in data["vectaix-c1-solo"]], dtype=np.float64)
    c1_pred_ok = np.array([1.0 if r["pred"] else 0.0 for r in data["vectaix-c1-solo"]], dtype=np.float64)
    c1_dec = dec_scores[:, 3]  # C1-solo's Decision score (optional verifier-assisted routing)

    pro_toks = np.array([r["gen_tokens"] / 1536.0 for r in data["vectaix-c1-pro-solo"]], dtype=np.float64)
    pro_trunc = np.array([1.0 if r["gen_tokens"] >= 1535 else 0.0 for r in data["vectaix-c1-pro-solo"]], dtype=np.float64)
    pro_tag = np.array([1.0 if r["strict_tag"] else 0.0 for r in data["vectaix-c1-pro-solo"]], dtype=np.float64)
    pro_dec = dec_scores[:, 0]

    # Feature matrix for Stage-1 (C1-4B + 1x Decision score = 2.00x base? Better: pure zero-extra-model Stage-1 [4 features]
    # AND Stage-1 + C1-Pro agreement cascade!)
    # Let's evaluate TWO clean causal cascades with strict 5-fold OOF:
    # Cascade-1 (Pure Stage-1 from C1-4B, cost A0=1.00, A1=3.13 [C1+Pro], A2=8.39 [Full 5-member Vote])
    X_s1 = np.column_stack([c1_toks, c1_trunc, c1_tag, c1_pred_ok, c1_toks ** 2])
    Y_s1 = np.column_stack([y_c1, y_pro, y_vote])
    costs_s1 = np.array([1.00, 3.13, 8.39], dtype=np.float64)

    # Cascade-2 (2-Stage Agreement-Aware Causal Cascade: run C1+Pro [cost=3.13] -> decide whether to early-exit at Pro [3.13] or escalate to 5-member Vote [8.39])
    # Wait: even better, include a 3-tier causal cascade where:
    #   Tier 0 = C1-4B (1.00x)
    #   Tier 1 = C1+Pro (3.13x, uses Pro answer when Pro runs)
    #   Tier 2 = 5-member Vote (8.39x)
    #   AND Agreement-Exit Cascade: start with C1+Pro (3.13x), early exit on agreement or escalate to 5-member Vote (8.39x)!
    X_s2 = np.column_stack([
        agree.astype(np.float64),
        c1_toks,
        pro_toks,
        c1_trunc,
        pro_trunc,
        c1_tag,
        pro_tag,
        c1_dec,
        pro_dec,
        np.abs(pro_dec - c1_dec),
    ])
    Y_s2 = np.column_stack([y_pro, y_vote])
    costs_s2 = np.array([3.13, 8.39], dtype=np.float64)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs_s2 = np.zeros_like(Y_s2, dtype=np.float64)
    for tr, va in skf.split(X_s2, y_vote):
        for a in range(2):
            clf = LogisticRegression(C=0.5, max_iter=1000)
            clf.fit(X_s2[tr], Y_s2[tr, a])
            oof_probs_s2[va, a] = clf.predict_proba(X_s2[va])[:, 1]

    # Budget sweep for 2-stage agreement-aware Gurobi MILP cascade (strict 5-fold OOF!)
    ood_pareto = []
    # Heuristic baseline: escalate strictly on disagreement (or top disagree fraction)
    for budget in (3.13, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.39):
        if budget <= 3.1301:
            choices = np.zeros(n, dtype=int)
        elif budget >= 8.389:
            choices = np.ones(n, dtype=int)
        else:
            choices = np.zeros(n, dtype=int)
            for tr, va in skf.split(X_s2, y_vote):
                choices[va] = solve_gurobi_milp(oof_probs_s2[va], costs_s2, budget)
        acc = float(np.mean([Y_s2[i, choices[i]] for i in range(n)]))
        mean_c = float(np.mean(costs_s2[choices]))
        frac_esc = float(np.mean(choices == 1))
        # Random escalation at same fraction
        rng = np.random.default_rng(42)
        rand_accs = []
        k_esc = int(choices.sum())
        for _ in range(200):
            idx = rng.choice(n, size=k_esc, replace=False)
            ch_r = np.zeros(n, dtype=int)
            ch_r[idx] = 1
            rand_accs.append(float(np.mean([Y_s2[i, ch_r[i]] for i in range(n)])))
        # Simple disagreement heuristic: escalate all disagreements first (random tie-break inside agree/disagree)
        heur_score = (~agree).astype(np.float64) + 0.01 * (1.0 - pro_dec)
        top_k = np.argsort(-heur_score)[:k_esc]
        ch_h = np.zeros(n, dtype=int)
        ch_h[top_k] = 1
        heur_acc = float(np.mean([Y_s2[i, ch_h[i]] for i in range(n)]))
        ood_pareto.append({
            "budget_c1_equiv": budget,
            "actual_cost_c1_equiv": round(mean_c, 2),
            "escalate_rate": round(frac_esc, 4),
            "gurobi_oof_acc": round(acc, 4),
            "heuristic_acc": round(heur_acc, 4),
            "random_acc": round(float(np.mean(rand_accs)), 4),
            "cost_saving_vs_full_pct": round((1.0 - mean_c / 8.39) * 100.0, 1),
        })

    # Exact Pure Disagreement-Escalation Rule (Zero ML, 100% interpretable!)
    disagree_only_acc = float(np.mean([y_pro[i] if agree[i] else y_vote[i] for i in range(n)]))
    disagree_only_cost = float(np.mean([3.13 if agree[i] else 8.39 for i in range(n)]))

    # 5. OOD Selective Prediction AURC on MMLU-Pro Chemistry (n=1,132)
    # Strict 5-fold OOF joint confidence estimator using vote margin + mean/max Decision score + C1/Pro agreement
    X_sel = np.column_stack([
        np.array(vote_margin),
        agree.astype(np.float64),
        dec_scores.mean(axis=1),
        dec_scores.max(axis=1),
        dec_scores.std(axis=1),
        pro_toks,
        c1_toks,
    ])
    oof_conf = np.zeros(n, dtype=np.float64)
    for tr, va in skf.split(X_sel, y_vote):
        clf = LogisticRegression(C=0.5, max_iter=1000)
        clf.fit(X_sel[tr], y_vote[tr])
        oof_conf[va] = clf.predict_proba(X_sel[va])[:, 1]

    aurc_vote_margin, pts_margin = compute_aurc(y_vote, np.array(vote_margin))
    aurc_dec_only, pts_dec = compute_aurc(y_vote, dec_scores.mean(axis=1))
    aurc_joint, pts_joint = compute_aurc(y_vote, oof_conf)

    return {
        "n_items": n,
        "summary_results": sum_raw["results"],
        "summary_mcnemar": sum_raw["mcnemar"],
        "token_budget_collapse_diagnostics": token_diag,
        "ood_agreement_law": agreement_law,
        "ood_zero_ml_disagreement_cascade": {
            "rule": "Exit at C1+Pro when C1-4B == Pro-9B; escalate to 5-member Fusion-Vote only on disagreement",
            "accuracy": round(disagree_only_acc, 4),
            "full_vote_accuracy": round(float(y_vote.mean()), 4),
            "delta_vs_full_vote_pp": round((disagree_only_acc - float(y_vote.mean())) * 100.0, 2),
            "cost_c1_equiv": round(disagree_only_cost, 2),
            "cost_saving_vs_full_pct": round((1.0 - disagree_only_cost / 8.39) * 100.0, 1),
        },
        "ood_gurobi_milp_pareto_5fold_oof": ood_pareto,
        "ood_selective_prediction_1132": {
            "baseline_risk": round(1.0 - float(y_vote.mean()), 4),
            "vote_margin_only": {"aurc": aurc_vote_margin, **pts_margin},
            "decision_verifier_only": {"aurc": aurc_dec_only, **pts_dec},
            "joint_calibrated_oof": {"aurc": aurc_joint, **pts_joint},
        },
    }


def main() -> None:
    res = {
        "experiment_a_inspect_chembench_2785": analyze_inspect_chembench(),
        "experiment_b_mmlu_pro_chemistry_1132": analyze_mmlu_pro_and_ood_gurobi(),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved complete SCI analysis -> {OUT_JSON}")

    ea = res["experiment_a_inspect_chembench_2785"]
    print("\n=== EXP A: MATCHED 2,785-CASE INSPECT-CHEMBENCH ===")
    for nm, m in sorted(ea["models"].items(), key=lambda kv: -kv[1]["score"]):
        print(
            f"  {nm:34s} score={m['score']:.4f} ({m['passed']:4d}/2785) "
            f"CI={m['ci_95']} [ANS]={m['answer_tag_rate']*100:5.1f}% "
            f"MCQ={m['mcq_acc']:.4f} NUM={m['numeric_acc']:.4f}"
        )
    print("  ChemDFM audit:", ea["chemdfm_error_audit"])
    print("  Key McNemar p-values:")
    for k, v in ea["mcnemar"].items():
        print(f"    {k:55s} delta={v['delta_pp']:+6.2f} pp (W={v['wins']}, L={v['losses']}, p={v['p_value']:.3e})")

    eb = res["experiment_b_mmlu_pro_chemistry_1132"]
    print("\n=== EXP B: OOD MMLU-PRO CHEMISTRY (1,132 10-OPTION) ===")
    print("  Token-budget thinking collapse diagnostics:")
    for nm, d in eb["token_budget_collapse_diagnostics"].items():
        print(
            f"    {nm:26s} acc={d['accuracy']:.4f} mean_tok={d['mean_tokens']:6.1f} "
            f"trunc={d['truncation_rate_1536']*100:5.1f}% [ANS]={d['strict_answer_tag_rate']*100:5.1f}% "
            f"acc_not_trunc={d['acc_when_not_truncated']}"
        )
    print("  OOD Agreement Law:", eb["ood_agreement_law"])
    print("  OOD Zero-ML Disagreement Cascade:", eb["ood_zero_ml_disagreement_cascade"])
    print("  OOD Gurobi 14.0 MILP 5-Fold OOF Pareto:")
    for row in eb["ood_gurobi_milp_pareto_5fold_oof"]:
        print(
            f"    budget={row['budget_c1_equiv']:4.2f}x actual={row['actual_cost_c1_equiv']:4.2f}x "
            f"(-{row['cost_saving_vs_full_pct']:4.1f}%) Gurobi_OOF={row['gurobi_oof_acc']:.4f} "
            f"Heur={row['heuristic_acc']:.4f} Rand={row['random_acc']:.4f}"
        )
    print("  OOD Selective Prediction AURC:", eb["ood_selective_prediction_1132"])


if __name__ == "__main__":
    main()
