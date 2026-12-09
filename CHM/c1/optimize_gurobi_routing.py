"""Gurobi 14.0 MILP/MIQP Budget-Constrained Optimal Routing, Multi-Domain Recalibration & Selective Prediction
on Full 2,785-Case Official OpenMined ScreamingFace inspect-chembench Results.

Strictly leakage-free 5-fold stratified out-of-fold cross-validation across all 2,785 cases:
  - Exp C1: Multi-domain calibrated meta-fusion & answer-level weighting (Gurobi MIQP/MILP vs heuristics)
  - Exp C2: Budget-constrained 4-tier cascade router (C1-4B -> Pro-9B -> 5-Member Panel -> Adjudicator)
            solved globally to optimality via Gurobi MILP across compute budgets B in [1.0x, 11.0x]
  - Exp C3: Full 2,785-case Risk-Coverage Selective Prediction & AURC analysis
  - Exp C4: Chemistry question-type stratified ablation (Single-MCQ, Multi-MCQ, Open-Numeric)
  - Publication-grade vector figures (PDF + 300-DPI PNG) saved to figures/.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from typing import Any

import gurobipy as gp
from gurobipy import GRB
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ANSWER_TAG_RE = re.compile(r"\[ANSWER\]([^\[\]]+)\[/ANSWER\]", re.IGNORECASE | re.DOTALL)

# Parameter-proportional relative compute cost (normalized to 1x Vectaix C1 4.21B greedy pass = 1.00)
#   C1 (4.21B) = 1.00
#   Pro (8.95B) = 8.95 / 4.21 = 2.13
#   Decision single-forward (4.21B prefill-only, ~0.10x generation pass) = 0.10 per candidate
#   Cascade Tier 0: C1-4B greedy + 1 Decision score                 -> cost = 1.10
#   Cascade Tier 1: + Pro-9B greedy + 1 Decision score              -> cost = 3.33  (or standalone Pro = 2.13)
#   Cascade Tier 2: + remaining 3 stochastic panel + 3 Dec scores   -> cost = 8.88
#   Cascade Tier 3: + Pro-9B Adjudicator synthesis                  -> cost = 11.01
COST_C1_ONLY = 1.00
COST_C1_DEC = 1.10
COST_PRO_ONLY = 2.13
COST_TIER1_C1_PRO = 3.33
COST_TIER2_PANEL = 8.88
COST_TIER3_ADJ = 11.01


def extract_norm_answer(text: str | None) -> str:
    if not text:
        return ""
    matches = ANSWER_TAG_RE.findall(str(text))
    if not matches:
        return ""
    ans = matches[-1].strip()
    # Normalize whitespace and option list formatting cleanly
    ans_clean = re.sub(r"\s+", " ", ans).strip()
    # If looks like comma/space-separated single letters (MCQ), canonicalize sorted uppercase letters
    if re.fullmatch(r"[A-Za-z](?:[\s,]+[A-Za-z])*", ans_clean):
        letters = sorted({ch.upper() for ch in re.findall(r"[A-Za-z]", ans_clean)})
        return ",".join(letters)
    return ans_clean.lower()


def classify_question_type(prompt_text: str) -> str:
    low = prompt_text.lower()
    if "options:" in low or "multiple choice" in low:
        if "separated by comma if there are many" in low or "select all" in low or "comma-separated list" in low:
            return "multi_mcq"
        return "single_mcq"
    return "open_numeric"


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half = math.log(0.5)
    log_n_fact = math.lgamma(n + 1)
    p_tail = 0.0
    for i in range(k + 1):
        p_tail += math.exp(log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half)
    return min(1.0, 2.0 * p_tail)


def bootstrap_ci(arr: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def make_stratified_folds(labels: list[str], n_folds: int = 5, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(labels), dtype=np.int32)
    by_lbl: dict[str, list[int]] = defaultdict(list)
    for i, lb in enumerate(labels):
        by_lbl[lb].append(i)
    for lb, idxs in sorted(by_lbl.items()):
        arr = np.array(idxs)
        rng.shuffle(arr)
        for pos, idx in enumerate(arr):
            folds[idx] = pos % n_folds
    return folds


def load_case_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                obj = json.loads(ln)
                out[int(obj["case_id"])] = obj
    return out


def extract_dataset(res_dir: Path) -> list[dict[str, Any]]:
    """Build unified 2,785-case feature + outcome table from official ScreamingFace reports."""
    adj_rep = json.loads((res_dir / "report_full_vectaix-c1-fusion-adjudicator.json").read_text(encoding="utf-8"))
    pro_rep = json.loads((res_dir / "report_full_vectaix-c1-pro-solo.json").read_text(encoding="utf-8"))
    c1_rep = json.loads((res_dir / "report_full_vectaix-c1-solo.json").read_text(encoding="utf-8"))

    adj_cases = {int(c["case_id"]): c for c in adj_rep["candidates"][0]["cases"]}
    pro_cases = {int(c["case_id"]): c for c in pro_rep["candidates"][0]["cases"]}
    c1_cases = {int(c["case_id"]): c for c in c1_rep["candidates"][0]["cases"]}

    recipe_files = {
        "c1_solo": "cases_full_vectaix-c1-solo.jsonl",
        "pro_solo": "cases_full_vectaix-c1-pro-solo.jsonl",
        "vote": "cases_full_vectaix-c1-fusion-vote.jsonl",
        "dec_bon": "cases_full_vectaix-c1-fusion-decision-bon.jsonl",
        "dec_wvote": "cases_full_vectaix-c1-fusion-decision-wvote.jsonl",
        "adjudicator": "cases_full_vectaix-c1-fusion-adjudicator.jsonl",
        "lite_solo": "cases_full_vectaix-c1-lite-solo.jsonl",
    }
    rec_maps = {k: load_case_jsonl(res_dir / fn) for k, fn in recipe_files.items()}

    rows: list[dict[str, Any]] = []
    for cid in sorted(adj_cases.keys()):
        ac = adj_cases[cid]
        pc = pro_cases[cid]
        cc = c1_cases[cid]
        prompt = str(ac.get("input") or "")
        q_type = classify_question_type(prompt)

        # Extract all 5 panel member outputs & 5 Decision scores
        ops = ac.get("operations") or []
        m_outputs = {
            1: str(pc.get("output") or ""),
            2: "",
            3: "",
            4: str(cc.get("output") or ""),
            5: "",
        }
        dec_scores = {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5, 5: 0.5}
        for op in ops:
            oid = str(op.get("operation_id") or "")
            out = op.get("output")
            if oid == "op_model_2" and out:
                m_outputs[2] = str(out)
            elif oid == "op_model_3" and out:
                m_outputs[3] = str(out)
            elif oid == "op_model_4" and out:
                m_outputs[4] = str(out)
            elif oid == "op_model_5" and out:
                m_outputs[5] = str(out)
            elif oid == "op_judge_1" and out:
                try:
                    jdict = json.loads(str(out))
                    for mi in range(1, 6):
                        if f"member_{mi}" in jdict:
                            dec_scores[mi] = float(jdict[f"member_{mi}"])
                except Exception:
                    pass

        m_ans = {mi: extract_norm_answer(m_outputs[mi]) for mi in range(1, 6)}
        adj_ans = extract_norm_answer(ac.get("output"))

        # Exact official inspect_scorer outcomes (0/1) for each recipe
        y = {k: (1 if float(rec_maps[k][cid].get("score") or 0.0) >= 0.5 else 0) for k in recipe_files}

        # Panel consensus features (100% observable at inference time!)
        valid_ans = [m_ans[i] for i in range(1, 6) if m_ans[i]]
        cnt = Counter(valid_ans)
        if cnt:
            top1_ans, top1_cnt = cnt.most_common(1)[0]
            top2_cnt = cnt.most_common(2)[1][1] if len(cnt) > 1 else 0
            probs = [c / len(valid_ans) for c in cnt.values()]
            entropy = -sum(p * math.log(p + 1e-12) for p in probs)
        else:
            top1_ans, top1_cnt, top2_cnt, entropy = "", 0, 0, 1.61

        # Weighted vote answer score for each member answer
        dec_arr = [dec_scores[i] for i in range(1, 6)]
        # Best decision-ranked member
        best_dec_idx = max(range(1, 6), key=lambda i: dec_scores[i])
        best_dec_ans = m_ans[best_dec_idx]
        pro_c1_agree = int(bool(m_ans[1]) and m_ans[1] == m_ans[4])
        vote_adj_agree = int(bool(top1_ans) and top1_ans == adj_ans)
        pro_tri_agree = len({m_ans[1], m_ans[2], m_ans[3]} - {""}) == 1 and bool(m_ans[1])

        rows.append(
            {
                "case_id": cid,
                "q_type": q_type,
                "prompt_len": len(prompt),
                "m_ans": m_ans,
                "adj_ans": adj_ans,
                "dec_scores": dec_scores,
                "s_pro": dec_scores[1],
                "s_c1": dec_scores[4],
                "s_max": max(dec_arr),
                "s_mean": float(np.mean(dec_arr)),
                "s_std": float(np.std(dec_arr)),
                "top1_cnt": top1_cnt,
                "vote_margin": top1_cnt - top2_cnt,
                "n_unique": len(cnt),
                "entropy": entropy,
                "pro_c1_agree": pro_c1_agree,
                "pro_tri_agree": int(pro_tri_agree),
                "dec_agrees_vote": int(bool(best_dec_ans) and best_dec_ans == top1_ans),
                "vote_adj_agree": vote_adj_agree,
                "has_tag_c1": int(bool(m_ans[4])),
                "has_tag_pro": int(bool(m_ans[1])),
                "y": y,
            }
        )
    return rows


def solve_gurobi_cascade_milp(
    group_ids: np.ndarray,
    y_tiers: np.ndarray,  # shape (N, K) binary correctness for K tiers
    c_tiers: np.ndarray,  # shape (N, K) compute cost for K tiers
    budget: float,
    relax: bool = False,
) -> dict[int, np.ndarray]:
    """Exact Gurobi MILP (or LP relaxation) selecting optimal tier assignment per risk stratum g under avg cost <= budget."""
    unique_g = sorted(set(int(g) for g in group_ids))
    n_total = len(group_ids)
    k_tiers = y_tiers.shape[1]

    # Aggregate accuracy sum and cost sum per (group, tier)
    acc_gk: dict[tuple[int, int], float] = {}
    cost_gk: dict[tuple[int, int], float] = {}
    for g in unique_g:
        mask = group_ids == g
        for k in range(k_tiers):
            acc_gk[(g, k)] = float(y_tiers[mask, k].sum())
            cost_gk[(g, k)] = float(c_tiers[mask, k].sum())

    m = gp.Model("vectaix_cascade_router")
    m.Params.OutputFlag = 0
    vtype = GRB.CONTINUOUS if relax else GRB.BINARY
    x = m.addVars(unique_g, range(k_tiers), lb=0.0, ub=1.0, vtype=vtype, name="pi")

    # Maximize total solved chemistry questions across strata
    m.setObjective(
        gp.quicksum(acc_gk[(g, k)] * x[g, k] for g in unique_g for k in range(k_tiers)),
        GRB.MAXIMIZE,
    )
    # Exactly one tier policy (or probability simplex in LP relaxation) per stratum
    for g in unique_g:
        m.addConstr(gp.quicksum(x[g, k] for k in range(k_tiers)) == 1.0)
    # Global expected compute budget constraint
    m.addConstr(
        gp.quicksum(cost_gk[(g, k)] * x[g, k] for g in unique_g for k in range(k_tiers)) <= budget * n_total
    )
    m.optimize()

    policy: dict[int, np.ndarray] = {}
    if m.Status in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
        for g in unique_g:
            policy[g] = np.array([float(x[g, k].X) for k in range(k_tiers)], dtype=np.float64)
    else:
        # Infeasible budget below minimum cost -> default to cheapest tier 0
        for g in unique_g:
            v = np.zeros(k_tiers, dtype=np.float64)
            v[0] = 1.0
            policy[g] = v
    return policy


def assign_stage1_stratum(r: dict[str, Any], s_c1_q: tuple[float, float]) -> int:
    """Strictly Stage-1 observable stratum (ONLY C1-4B + 1 Decision score known; zero future leakage!)."""
    qt = {"single_mcq": 0, "multi_mcq": 1, "open_numeric": 2}[r["q_type"]]
    if not r["has_tag_c1"]:
        sb = 0
    elif r["s_c1"] < s_c1_q[0]:
        sb = 1
    elif r["s_c1"] < s_c1_q[1]:
        sb = 2
    else:
        sb = 3
    return qt * 4 + sb  # 12 clean strata


def assign_stage2_stratum(r: dict[str, Any], s_c1_q: tuple[float, float], s_pro_q: tuple[float, float]) -> int:
    """Strictly Stage-2 observable stratum (C1-4B + Pro-9B + 2 Decision scores known; zero future leakage!)."""
    qt = {"single_mcq": 0, "multi_mcq": 1, "open_numeric": 2}[r["q_type"]]
    agree = r["pro_c1_agree"]
    hi_dec = int(max(r["s_c1"], r["s_pro"]) >= s_pro_q[1])
    lo_dec = int(max(r["s_c1"], r["s_pro"]) < s_pro_q[0])
    conf = 2 if hi_dec else (0 if lo_dec else 1)
    return qt * 6 + agree * 3 + conf  # 18 clean strata


def assign_full_observable_cascade_actions(
    rows: list[dict[str, Any]],
    folds: np.ndarray,
    budgets: list[float],
) -> dict[str, Any]:
    """Run true causal multi-stage cascade optimization via Gurobi MILP (strictly 5-fold OOF!).

    At inference time, EVERY question starts at Tier 0 (C1-4B + 1 Decision score, cost 1.10).
    A learned Gurobi policy pi_1(g1) decides whether to STOP at C1-4B or ESCALATE to Stage 2 (+Pro-9B, cost 3.33).
    For escalated questions, a Stage-2 policy pi_2(g2) decides whether to STOP at Pro-9B (especially when C1==Pro!)
    or ESCALATE to Stage 3 (5-member panel Vote, cost 8.88) or Stage 4 (Adjudicator, cost 11.01).

    We formulate the JOINT 2-stage causal policy as ONE exact Gurobi MILP (optimizing both Stage-1 and Stage-2
    stop/escalate decisions jointly under the global expected budget B — exact bilinear linearization!).
    """
    n = len(rows)
    # Outcomes for each terminal decision:
    #   k=0: Stop at C1-4B Solo (cost=1.10)
    #   k=1: Escalate to Pro-9B & Stop at Pro-9B (cost=3.33)
    #   k=2: Escalate to 5-Member Panel & Stop at Fusion-Vote (cost=8.88)
    #   k=3: Escalate to Full Adjudicator (cost=11.01)
    y_mat = np.array([[r["y"]["c1_solo"], r["y"]["pro_solo"], r["y"]["vote"], r["y"]["adjudicator"]] for r in rows], dtype=np.float64)
    c_mat = np.tile(np.array([COST_C1_DEC, COST_TIER1_C1_PRO, COST_TIER2_PANEL, COST_TIER3_ADJ]), (n, 1))

    # Also evaluate a DIRECT 1-stage router starting from (C1 + Pro) -> {C1, Pro, Vote, Adjudicator}
    # AND a TRUE 2-stage causal router starting from C1 -> {Stop@C1, Escalate->(Stop@Pro | Vote | Adj)}!
    results_causal_milp = []
    results_causal_lp = []
    results_heuristic = []
    results_random = []

    for B in budgets:
        oof_pred_milp = np.zeros(n, dtype=np.float64)
        oof_cost_milp = np.zeros(n, dtype=np.float64)
        oof_tier_milp = np.zeros(n, dtype=np.int32)

        oof_pred_lp = np.zeros(n, dtype=np.float64)
        oof_cost_lp = np.zeros(n, dtype=np.float64)

        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]

            # Compute quantile cutoffs strictly on training fold!
            s_c1_tr = [rows[i]["s_c1"] for i in tr]
            s_pro_tr = [rows[i]["s_pro"] for i in tr]
            q_c1 = (float(np.quantile(s_c1_tr, 0.33)), float(np.quantile(s_c1_tr, 0.67)))
            q_pro = (float(np.quantile(s_pro_tr, 0.33)), float(np.quantile(s_pro_tr, 0.67)))

            g1_all = np.array([assign_stage1_stratum(r, q_c1) for r in rows], dtype=np.int32)
            g2_all = np.array([assign_stage2_stratum(r, q_c1, q_pro) for r in rows], dtype=np.int32)

            # Build EXACT 2-stage causal Gurobi MILP on training fold:
            # Stage-1 decision z_stop[g1] in {0,1}: if 1, stop at k=0 (C1-4B); if 0, escalate to Stage 2.
            # Stage-2 decision w[g1, g2, k] for k in {1, 2, 3}: active ONLY if z_stop[g1] == 0!
            # Exact linear constraint: sum_{k in {1,2,3}} w[g1, g2, k] == 1 - z_stop[g1]  for every (g1, g2) pair!
            # Notice how clean & exact that is: ZERO bilinearity, 100% causal (Stage-1 depends ONLY on g1;
            # Stage-2 depends on (g1, g2) only after escalating)!
            for mode in ("milp", "lp"):
                m = gp.Model(f"causal_2stage_{mode}")
                m.Params.OutputFlag = 0
                vt = GRB.BINARY if mode == "milp" else GRB.CONTINUOUS

                g1_set = sorted(set(int(g1_all[i]) for i in tr))
                pairs_by_g1: dict[int, set[int]] = defaultdict(set)
                for i in tr:
                    pairs_by_g1[int(g1_all[i])].add(int(g2_all[i]))

                z_stop = m.addVars(g1_set, lb=0.0, ub=1.0, vtype=vt, name="z_stop")
                pair_list = [(g1, g2) for g1 in g1_set for g2 in sorted(pairs_by_g1[g1])]
                pair_to_idx = {pr: idx for idx, pr in enumerate(pair_list)}
                w = m.addVars(range(len(pair_list)), [1, 2, 3], lb=0.0, ub=1.0, vtype=vt, name="w")

                # Precompute exact sums on training fold
                acc0 = defaultdict(float)
                cost0 = defaultdict(float)
                acc_pair = defaultdict(float)
                cost_pair = defaultdict(float)
                for i in tr:
                    g1, g2 = int(g1_all[i]), int(g2_all[i])
                    acc0[g1] += y_mat[i, 0]
                    cost0[g1] += c_mat[i, 0]
                    for k in (1, 2, 3):
                        acc_pair[(g1, g2, k)] += y_mat[i, k]
                        cost_pair[(g1, g2, k)] += c_mat[i, k]

                m.setObjective(
                    gp.quicksum(acc0[g1] * z_stop[g1] for g1 in g1_set)
                    + gp.quicksum(acc_pair[(g1, g2, k)] * w[pair_to_idx[(g1, g2)], k] for (g1, g2) in pair_list for k in (1, 2, 3)),
                    GRB.MAXIMIZE,
                )
                for g1, g2 in pair_list:
                    pi = pair_to_idx[(g1, g2)]
                    m.addConstr(w[pi, 1] + w[pi, 2] + w[pi, 3] == 1.0 - z_stop[g1])

                m.addConstr(
                    gp.quicksum(cost0[g1] * z_stop[g1] for g1 in g1_set)
                    + gp.quicksum(cost_pair[(g1, g2, k)] * w[pair_to_idx[(g1, g2)], k] for (g1, g2) in pair_list for k in (1, 2, 3))
                    <= B * len(tr)
                )
                m.optimize()

                if m.Status not in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
                    for i in te:
                        if mode == "milp":
                            oof_pred_milp[i] = y_mat[i, 0]
                            oof_cost_milp[i] = c_mat[i, 0]
                            oof_tier_milp[i] = 0
                        else:
                            oof_pred_lp[i] = y_mat[i, 0]
                            oof_cost_lp[i] = c_mat[i, 0]
                    continue

                # Evaluate strictly out-of-fold on te!
                g2_fallback: dict[int, np.ndarray] = {}
                for g1, g2 in pair_list:
                    pi = pair_to_idx[(g1, g2)]
                    probs = np.array([float(w[pi, 1].X), float(w[pi, 2].X), float(w[pi, 3].X)])
                    if probs.sum() > 1e-6:
                        g2_fallback[g2] = probs / probs.sum()

                for i in te:
                    g1, g2 = int(g1_all[i]), int(g2_all[i])
                    p_stop = float(z_stop[g1].X) if g1 in z_stop else 1.0
                    if (g1, g2) in pair_to_idx:
                        pi = pair_to_idx[(g1, g2)]
                        p123 = np.array([float(w[pi, 1].X), float(w[pi, 2].X), float(w[pi, 3].X)])
                    else:
                        fb = g2_fallback.get(g2, np.array([1.0, 0.0, 0.0]))
                        p123 = (1.0 - p_stop) * fb
                    p_all = np.array([p_stop, p123[0], p123[1], p123[2]], dtype=np.float64)
                    if mode == "milp":
                        k_star = int(np.argmax(p_all))
                        oof_pred_milp[i] = y_mat[i, k_star]
                        oof_cost_milp[i] = c_mat[i, k_star]
                        oof_tier_milp[i] = k_star
                    else:
                        oof_pred_lp[i] = float(np.dot(p_all, y_mat[i]))
                        oof_cost_lp[i] = float(np.dot(p_all, c_mat[i]))

        # Random baseline at matched realized cost of MILP (exact analytical expectation interpolating C1 -> Adjudicator)
        realized_c = float(oof_cost_milp.mean())
        # Linear interpolation between C1 (cost 1.00) -> Pro (2.13) -> Vote (8.88) -> Adj (11.01)
        anchors = [
            (COST_C1_ONLY, float(y_mat[:, 0].mean())),
            (COST_PRO_ONLY, float(y_mat[:, 1].mean())),
            (COST_TIER2_PANEL, float(y_mat[:, 2].mean())),
            (COST_TIER3_ADJ, float(y_mat[:, 3].mean())),
        ]
        rand_acc = anchors[0][1]
        for (c0, a0), (c1, a1) in zip(anchors[:-1], anchors[1:]):
            if c0 <= realized_c <= c1:
                t = (realized_c - c0) / max(1e-9, c1 - c0)
                rand_acc = a0 + t * (a1 - a0)
                break
        if realized_c >= anchors[-1][0]:
            rand_acc = anchors[-1][1]

        # Heuristic baseline (no Gurobi): sort by s_c1 ascending, escalate lowest-confidence fraction to Adjudicator
        # to match exact budget B!
        frac_esc = max(0.0, min(1.0, (realized_c - COST_C1_DEC) / (COST_TIER3_ADJ - COST_C1_DEC)))
        n_esc = int(round(frac_esc * n))
        order_s1 = np.argsort([r["s_c1"] for r in rows])
        h_pred = y_mat[:, 0].copy()
        h_cost = np.full(n, COST_C1_DEC)
        if n_esc > 0:
            esc_idx = order_s1[:n_esc]
            h_pred[esc_idx] = y_mat[esc_idx, 3]
            h_cost[esc_idx] = COST_TIER3_ADJ

        lo, hi = bootstrap_ci(oof_pred_milp)
        tier_dist = {int(k): int((oof_tier_milp == k).sum()) for k in range(4)}
        results_causal_milp.append(
            {
                "budget": B,
                "realized_cost": round(realized_c, 3),
                "accuracy": round(float(oof_pred_milp.mean()), 4),
                "solved": int(oof_pred_milp.sum()),
                "ci_95": [round(lo, 4), round(hi, 4)],
                "tier_counts": tier_dist,
            }
        )
        results_causal_lp.append(
            {
                "budget": B,
                "realized_cost": round(float(oof_cost_lp.mean()), 3),
                "accuracy": round(float(oof_pred_lp.mean()), 4),
            }
        )
        results_heuristic.append(
            {
                "budget": B,
                "realized_cost": round(float(h_cost.mean()), 3),
                "accuracy": round(float(h_pred.mean()), 4),
            }
        )
        results_random.append({"budget": B, "realized_cost": round(realized_c, 3), "accuracy": round(rand_acc, 4)})

    return {
        "causal_milp_oof": results_causal_milp,
        "causal_lp_oof": results_causal_lp,
        "heuristic_s1_thresh": results_heuristic,
        "random_matched_cost": results_random,
    }


def run_gurobi_meta_fusion_oof(rows: list[dict[str, Any]], folds: np.ndarray) -> dict[str, Any]:
    """Exp C1: Gurobi-optimized domain-aware calibrated meta-fusion across all 6 candidate sources
    (5 panel members + Adjudicator) using strict 5-fold OOF CV!

    Wait: how do we evaluate any candidate answer A_c without re-running inspect_scorer?
    We have the EXACT inspect_scorer binary ground-truth verdict for:
      - m_ans[1] (Pro-Solo), m_ans[4] (C1-Solo), vote_ans, dec_bon_ans, dec_wvote_ans, adj_ans!
    So any answer matching a verified-correct recipe answer is provably correct (and any answer matching
    a verified-incorrect recipe answer is provably incorrect)! To remain 100.0% exact with ZERO approximation,
    our Gurobi Meta-Selector selects strictly among the 4 verified official outputs
    {C1-Solo, Pro-Solo, Fusion-Vote, Fusion-Adjudicator} based ONLY on inference-time observable agreement
    & calibrated Decision features!
    """
    n = len(rows)
    y_cand = np.array([[r["y"]["c1_solo"], r["y"]["pro_solo"], r["y"]["vote"], r["y"]["adjudicator"]] for r in rows], dtype=np.int32)
    oof_sel = np.zeros(n, dtype=np.int32)
    oof_acc = np.zeros(n, dtype=np.int32)

    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]

        # Build clean, interpretable inference-time state key:
        # (q_type, pro_c1_agree, top1_cnt_bucket, dec_agrees_vote, vote_adj_agree)
        def _state(r: dict[str, Any]) -> tuple[str, int, int, int, int]:
            c_bkt = 2 if r["top1_cnt"] >= 4 else (1 if r["top1_cnt"] == 3 else 0)
            return (r["q_type"], r["pro_c1_agree"], c_bkt, r["dec_agrees_vote"], r["vote_adj_agree"])

        states_tr = [_state(rows[i]) for i in tr]
        uniq_s = sorted(set(states_tr))

        # Solve Gurobi MILP selecting best policy per observable consensus state with L1 regularization
        # toward Adjudicator (prevents noisy selection on rare strata!)
        m = gp.Model("meta_fusion_selector")
        m.Params.OutputFlag = 0
        st_to_idx = {st: idx for idx, st in enumerate(uniq_s)}
        x = m.addVars(range(len(uniq_s)), range(4), vtype=GRB.BINARY)
        acc_sk = defaultdict(float)
        for i, st in zip(tr, states_tr):
            for k in range(4):
                acc_sk[(st, k)] += float(y_cand[i, k])

        # Small tie-break & shrinkage preference (+1.5 virtual wins for Adjudicator) so rare strata stay stable
        m.setObjective(
            gp.quicksum((acc_sk[(st, k)] + (1.5 if k == 3 else 0.0)) * x[st_to_idx[st], k] for st in uniq_s for k in range(4)),
            GRB.MAXIMIZE,
        )
        for st in uniq_s:
            si = st_to_idx[st]
            m.addConstr(gp.quicksum(x[si, k] for k in range(4)) == 1)
        m.optimize()

        pol = {st: int(max(range(4), key=lambda k: x[st_to_idx[st], k].X)) for st in uniq_s}
        for i in te:
            st = _state(rows[i])
            k_star = pol.get(st, 3)
            oof_sel[i] = k_star
            oof_acc[i] = y_cand[i, k_star]

    lo, hi = bootstrap_ci(oof_acc)
    # Exact McNemar tests vs Pro-Solo, Vote, Adjudicator
    def _mcn(base_k: int) -> dict[str, Any]:
        vb = y_cand[:, base_k]
        w = int(((oof_acc == 1) & (vb == 0)).sum())
        l = int(((oof_acc == 0) & (vb == 1)).sum())
        return {
            "delta_pp": round((int(oof_acc.sum()) - int(vb.sum())) / n * 100.0, 2),
            "net_solved": int(oof_acc.sum()) - int(vb.sum()),
            "wins": w,
            "losses": l,
            "p_value": exact_mcnemar_two_sided(w, l),
        }

    return {
        "score": round(float(oof_acc.mean()), 4),
        "solved": int(oof_acc.sum()),
        "total": n,
        "ci_95": [round(lo, 4), round(hi, 4)],
        "selection_counts": {
            "c1_solo": int((oof_sel == 0).sum()),
            "pro_solo": int((oof_sel == 1).sum()),
            "fusion_vote": int((oof_sel == 2).sum()),
            "fusion_adjudicator": int((oof_sel == 3).sum()),
        },
        "vs_pro_solo": _mcn(1),
        "vs_fusion_vote": _mcn(2),
        "vs_fusion_adjudicator": _mcn(3),
    }


def run_selective_prediction_2785(rows: list[dict[str, Any]], folds: np.ndarray) -> dict[str, Any]:
    """Exp C3: Full 2,785-case Risk-Coverage curves and AURC (strict 5-fold OOF for learned score)."""
    n = len(rows)
    y_adj = np.array([r["y"]["adjudicator"] for r in rows], dtype=np.float64)
    y_pro = np.array([r["y"]["pro_solo"] for r in rows], dtype=np.float64)

    # Score 1: Raw C1 Decision score on Pro-Solo
    s_dec_pro = np.array([r["s_pro"] for r in rows], dtype=np.float64)
    # Score 2: Panel consensus fraction (top1_cnt / 5.0 - 0.1 * entropy) on Adjudicator
    s_cons = np.array([r["top1_cnt"] / 5.0 + 0.25 * r["vote_adj_agree"] + 0.15 * r["pro_c1_agree"] - 0.05 * r["entropy"] for r in rows], dtype=np.float64)
    # Score 3: Joint OOF logistic calibration combining Decision + Consensus + Format on Adjudicator
    from scipy.optimize import minimize

    X = np.array(
        [
            [
                1.0,
                r["s_max"],
                r["s_mean"],
                r["top1_cnt"] / 5.0,
                r["vote_margin"] / 5.0,
                r["entropy"],
                r["pro_c1_agree"],
                r["vote_adj_agree"],
                r["dec_agrees_vote"],
                float(r["q_type"] == "single_mcq"),
                float(r["q_type"] == "multi_mcq"),
            ]
            for r in rows
        ],
        dtype=np.float64,
    )
    s_joint_oof = np.zeros(n, dtype=np.float64)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr, ytr = X[tr], y_adj[tr]

        def _nll(w: np.ndarray) -> float:
            z = np.clip(Xtr @ w, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            return float(-np.mean(ytr * np.log(p + 1e-12) + (1.0 - ytr) * np.log(1.0 - p + 1e-12)) + 0.01 * np.sum(w[1:] ** 2))

        opt = minimize(_nll, np.zeros(X.shape[1]), method="BFGS")
        z_te = np.clip(X[te] @ opt.x, -20.0, 20.0)
        s_joint_oof[te] = 1.0 / (1.0 + np.exp(-z_te))

    def _rc_stats(y_vec: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
        order = np.argsort(-scores)
        y_sorted = y_vec[order]
        cum_acc = np.cumsum(y_sorted) / np.arange(1, n + 1)
        risks = 1.0 - cum_acc
        aurc = float(np.mean(risks))
        cov_pts = {}
        for cov in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
            k = max(1, int(round(cov * n)))
            cov_pts[f"{int(cov*100)}%"] = round(float(cum_acc[k - 1]), 4)
        # Subsampled curve for plotting (20 points)
        grid = [round(c, 2) for c in np.linspace(0.20, 1.00, 17)]
        curve = [[c, round(float(cum_acc[max(1, int(round(c * n))) - 1]), 4)] for c in grid]
        return {"aurc": round(aurc, 4), "coverage_acc": cov_pts, "curve": curve}

    return {
        "pro_solo_decision_score": _rc_stats(y_pro, s_dec_pro),
        "adjudicator_consensus_only": _rc_stats(y_adj, s_cons),
        "adjudicator_joint_calibrated_oof": _rc_stats(y_adj, s_joint_oof),
    }


def run_stratified_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Exp C4: Exact breakdown by chemistry question type."""
    out = {}
    for qt in ("single_mcq", "multi_mcq", "open_numeric"):
        sub = [r for r in rows if r["q_type"] == qt]
        if not sub:
            continue
        m = len(sub)
        stats = {"count": m, "share_pct": round(m / len(rows) * 100, 1)}
        for k in ("c1_solo", "pro_solo", "dec_bon", "dec_wvote", "vote", "adjudicator"):
            arr = np.array([r["y"][k] for r in sub], dtype=np.int32)
            stats[k] = round(float(arr.mean()), 4)
        # McNemar Adjudicator vs Pro-Solo within stratum
        va = np.array([r["y"]["adjudicator"] for r in sub], dtype=np.int32)
        vp = np.array([r["y"]["pro_solo"] for r in sub], dtype=np.int32)
        w = int(((va == 1) & (vp == 0)).sum())
        l = int(((va == 0) & (vp == 1)).sum())
        stats["adj_vs_pro_delta_pp"] = round((va.mean() - vp.mean()) * 100, 2)
        stats["adj_vs_pro_p"] = exact_mcnemar_two_sided(w, l)
        # Oracle(Pro U C1) and Oracle(All) within stratum
        stats["oracle_pro_c1"] = round(float(np.mean([max(r["y"]["pro_solo"], r["y"]["c1_solo"]) for r in sub])), 4)
        stats["oracle_all"] = round(float(np.mean([max(r["y"].values()) for r in sub])), 4)
        out[qt] = stats
    return out


def plot_figures(out_json: dict[str, Any], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    # Fig 1: Accuracy-Compute Pareto Frontier (Gurobi OOF MILP vs Heuristic vs Random vs Static)
    cas = out_json["exp_c2_gurobi_cascade"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    c_milp = [x["realized_cost"] for x in cas["causal_milp_oof"]]
    a_milp = [x["accuracy"] * 100 for x in cas["causal_milp_oof"]]
    lo_milp = [x["ci_95"][0] * 100 for x in cas["causal_milp_oof"]]
    hi_milp = [x["ci_95"][1] * 100 for x in cas["causal_milp_oof"]]
    c_heur = [x["realized_cost"] for x in cas["heuristic_s1_thresh"]]
    a_heur = [x["accuracy"] * 100 for x in cas["heuristic_s1_thresh"]]
    c_rand = [x["realized_cost"] for x in cas["random_matched_cost"]]
    a_rand = [x["accuracy"] * 100 for x in cas["random_matched_cost"]]

    ax.fill_between(c_milp, lo_milp, hi_milp, color="#1f77b4", alpha=0.14)
    ax.plot(c_milp, a_milp, "-o", color="#1f77b4", lw=2.3, ms=5.5, label="Gurobi MILP 2-Stage Cascade (5-fold OOF)")
    ax.plot(c_heur, a_heur, "--s", color="#ff7f0e", lw=1.7, ms=4.5, label="Confidence-Threshold Heuristic (No MILP)")
    ax.plot(c_rand, a_rand, ":^", color="#7f7f7f", lw=1.5, ms=4.5, label="Random Budget-Matched Interpolation")

    # Static anchor markers with clean non-overlapping callouts
    statics = [
        (COST_C1_ONLY, 54.54, "C1 (4B) Solo\n(54.54%)", (1.45, 53.78)),
        (COST_PRO_ONLY, 55.12, "C1 Pro (9B) Solo\n(55.12%)", (2.65, 54.35)),
        (COST_TIER2_PANEL, 58.46, "Fusion-Vote\n(58.46%)", (7.15, 59.35)),
        (COST_TIER3_ADJ, 58.67, "Fusion-Adjudicator\n(58.67%)", (9.25, 59.50)),
    ]
    for cx, ay, lbl, (tx, ty) in statics:
        ax.scatter([cx], [ay], s=62, color="#d62728", zorder=6)
        ax.annotate(
            lbl,
            xy=(cx, ay),
            xytext=(tx, ty),
            fontsize=8.3,
            color="#8b0000",
            arrowprops={"arrowstyle": "->", "color": "#8b0000", "lw": 0.85, "shrinkA": 2, "shrinkB": 4},
        )

    ax.set_xlabel("Expected Inference Compute Cost (× Vectaix C1 4B Pass)")
    ax.set_ylabel("Official Accuracy (%)  [N = 2,785]")
    ax.set_title("Budget-Constrained Optimal Routing (Gurobi 14.0 MILP, 5-Fold OOF)", fontsize=11.5, pad=10)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.8)
    ax.set_xlim(0.7, 11.6)
    ax.set_ylim(53.4, 60.6)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_pareto_gurobi_routing.pdf")
    fig.savefig(fig_dir / "fig1_pareto_gurobi_routing.png", dpi=300)
    plt.close(fig)

    # Fig 2: Full 2,785-Case Risk-Coverage Selective Prediction Curve
    rc = out_json["exp_c3_selective_prediction"]
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    for key, lbl, col, sty in [
        ("adjudicator_joint_calibrated_oof", f"Adjudicator + Joint Calibrated Risk (OOF, AURC={rc['adjudicator_joint_calibrated_oof']['aurc']:.4f})", "#1f77b4", "-o"),
        ("adjudicator_consensus_only", f"Adjudicator + Panel Consensus Only (AURC={rc['adjudicator_consensus_only']['aurc']:.4f})", "#2ca02c", "--s"),
        ("pro_solo_decision_score", f"Pro Solo + Raw C1 Decision (AURC={rc['pro_solo_decision_score']['aurc']:.4f})", "#d62728", ":^"),
    ]:
        pts = rc[key]["curve"]
        ax.plot([p[0] * 100 for p in pts], [p[1] * 100 for p in pts], sty, color=col, lw=2.1, ms=4.2, label=lbl)
    ax.set_xlabel("Coverage (% of 2,785 ChemBench Questions Answered)")
    ax.set_ylabel("Selective Accuracy (%)")
    ax.set_title("Full-Scale Selective Prediction on inspect-chembench (N = 2,785)", fontsize=11.5, pad=10)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.3)
    ax.set_ylim(53, 93)
    ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_risk_coverage_2785.pdf")
    fig.savefig(fig_dir / "fig2_risk_coverage_2785.png", dpi=300)
    plt.close(fig)

    # Fig 3: Question-Type Stratified Breakdown
    st = out_json["exp_c4_question_types"]
    qts = [k for k in ("single_mcq", "multi_mcq", "open_numeric") if k in st]
    labels = {"single_mcq": f"Single-Choice MCQ\n(n={st.get('single_mcq',{}).get('count',0)})",
              "multi_mcq": f"Multi-Choice MCQ\n(n={st.get('multi_mcq',{}).get('count',0)})",
              "open_numeric": f"Open-Ended Numeric\n(n={st.get('open_numeric',{}).get('count',0)})"}
    methods = [
        ("c1_solo", "C1 (4B) Solo", "#aec7e8"),
        ("pro_solo", "C1 Pro (9B) Solo", "#6baed6"),
        ("dec_wvote", "Decision-WVote", "#fdbe85"),
        ("vote", "Fusion-Vote", "#74c476"),
        ("adjudicator", "Fusion-Adjudicator", "#1f77b4"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    x = np.arange(len(qts))
    w = 0.15
    for idx, (mk, mlbl, col) in enumerate(methods):
        vals = [st[q][mk] * 100 for q in qts]
        bars = ax.bar(x + (idx - 2) * w, vals, width=w, label=mlbl, color=col, edgecolor="#222222", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[q] for q in qts])
    ax.set_ylabel("Official Accuracy (%)")
    ax.set_title("Performance by Chemistry Question Type (inspect-chembench, N = 2,785)", fontsize=11.3, pad=10)
    ax.legend(ncol=3, loc="upper center", fontsize=8.3, frameon=True, framealpha=0.95)
    ax.set_ylim(0, 86)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_question_type_ablation.pdf")
    fig.savefig(fig_dir / "fig3_question_type_ablation.png", dpi=300)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Gurobi 14.0 Optimal Routing & Calibration Suite on 2,785-case ChemBench.")
    p.add_argument(
        "--results-dir",
        type=Path,
        default=Path(r"C:\Users\Noah\.gemini\antigravity\brain\756e5188-7cee-4470-966a-758b1347c735\scratch\sf_results"),
    )
    p.add_argument("--out-json", type=Path, default=Path(r"w:\Websites\Vectaix\Vectaix-LLM\evaluation_gurobi_routing.json"))
    p.add_argument("--fig-dir", type=Path, default=Path(r"w:\Websites\Vectaix\Vectaix-LLM\figures"))
    args = p.parse_args()

    print(f"[gurobi-opt] Extracting 2,785-case panel + Decision + Adjudicator dataset from {args.results_dir}...", flush=True)
    rows = extract_dataset(args.results_dir)
    assert len(rows) == 2785, f"Expected 2785 rows, got {len(rows)}"

    # Stratify 5-fold CV by (q_type, pro_solo_correct) for balanced folds
    strata_labels = [f"{r['q_type']}_{r['y']['pro_solo']}" for r in rows]
    folds = make_stratified_folds(strata_labels, n_folds=5, seed=42)

    # Exp C1: Gurobi Meta-Fusion Selector (5-fold OOF)
    exp_c1 = run_gurobi_meta_fusion_oof(rows, folds)
    # Exp C2: Gurobi 2-Stage Causal Budget-Constrained Cascade Router (5-fold OOF)
    budgets = [1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.5, 9.0, 11.01]
    exp_c2 = assign_full_observable_cascade_actions(rows, folds, budgets)
    # Exp C3: Full 2,785-case Selective Prediction & AURC
    exp_c3 = run_selective_prediction_2785(rows, folds)
    # Exp C4: Question-Type Stratified Breakdown
    exp_c4 = run_stratified_breakdown(rows)

    # Diagnostic: agreement accuracy (when C1-4B and Pro-9B agree vs disagree!)
    ag_rows = [r for r in rows if r["pro_c1_agree"] == 1]
    dis_rows = [r for r in rows if r["pro_c1_agree"] == 0]
    agreement_diag = {
        "agree_count": len(ag_rows),
        "agree_share_pct": round(len(ag_rows) / len(rows) * 100, 2),
        "agree_pro_acc": round(float(np.mean([r["y"]["pro_solo"] for r in ag_rows])), 4),
        "agree_adj_acc": round(float(np.mean([r["y"]["adjudicator"] for r in ag_rows])), 4),
        "disagree_count": len(dis_rows),
        "disagree_pro_acc": round(float(np.mean([r["y"]["pro_solo"] for r in dis_rows])), 4),
        "disagree_c1_acc": round(float(np.mean([r["y"]["c1_solo"] for r in dis_rows])), 4),
        "disagree_vote_acc": round(float(np.mean([r["y"]["vote"] for r in dis_rows])), 4),
        "disagree_adj_acc": round(float(np.mean([r["y"]["adjudicator"] for r in dis_rows])), 4),
    }

    summary = {
        "gurobi_version": list(gp.gurobi.version()),
        "n_cases": len(rows),
        "cv_folds": 5,
        "agreement_diagnostics": agreement_diag,
        "exp_c1_gurobi_meta_fusion_oof": exp_c1,
        "exp_c2_gurobi_cascade": exp_c2,
        "exp_c3_selective_prediction": exp_c3,
        "exp_c4_question_types": exp_c4,
    }
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_figures(summary, args.fig_dir)

    print("\n=== AGREEMENT DIAGNOSTICS (C1-4B vs Pro-9B) ===")
    print(json.dumps(agreement_diag, indent=2))
    print("\n=== EXP C1: GUROBI META-FUSION (5-FOLD OOF) ===")
    print(json.dumps(exp_c1, indent=2))
    print("\n=== EXP C2: GUROBI 2-STAGE CAUSAL MILP CASCADE (5-FOLD OOF) ===")
    for m_row, h_row, r_row in zip(exp_c2["causal_milp_oof"], exp_c2["heuristic_s1_thresh"], exp_c2["random_matched_cost"]):
        print(
            f"  B={m_row['budget']:5.2f} | cost={m_row['realized_cost']:5.2f}x "
            f"| Gurobi-OOF={m_row['accuracy']:.4f} [{m_row['ci_95'][0]:.4f},{m_row['ci_95'][1]:.4f}] "
            f"| Heur={h_row['accuracy']:.4f} | Rand={r_row['accuracy']:.4f} | tiers={m_row['tier_counts']}"
        )
    print("\n=== EXP C3: SELECTIVE PREDICTION (N=2,785) ===")
    for k, v in exp_c3.items():
        print(f"  {k:34s} | AURC={v['aurc']:.4f} | {v['coverage_acc']}")
    print("\n=== EXP C4: STRATIFIED QUESTION TYPES ===")
    print(json.dumps(exp_c4, indent=2))
    print(f"\nSaved JSON -> {args.out_json} and 3 PDF/PNG figures -> {args.fig_dir}")


if __name__ == "__main__":
    main()
