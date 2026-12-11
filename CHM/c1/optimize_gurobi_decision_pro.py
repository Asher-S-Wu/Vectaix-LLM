"""Exact Gurobi 14.0.0 5-Fold Stratified Out-of-Fold (OOF) Causal Cascade Optimizer for Vectaix C1 Decision Pro.

Directly compares strictly causal MILP routing gated by 4.21B Vectaix C1 Decision vs 56.8B/3.0B-Active
Vectaix C1 Decision Pro across two full external benchmarks:
  1. Full 1,132-item OOD MMLU-Pro Chemistry (4-Tier Cascade: Pro Solo -> Compact WVote -> Ultra Solo -> Ultra SF)
  2. Full 2,785-item Official ChemBench 2.0.9 (4-Tier Cross-Scale Cascade: Pro Solo -> Compact WVote -> Ultra Solo -> Cross-Scale Adj)

Also consolidates all 5 Alpine benchmark results + Gurobi MILP Pareto curves into CHM/evaluation_decision_pro_summary.json.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import gurobipy as gp
from gurobipy import GRB
import numpy as np


def mcnemar_exact(a_ok: list[int], b_ok: list[int]) -> dict[str, Any]:
    b = sum(1 for x, y in zip(a_ok, b_ok) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(a_ok, b_ok) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return {"wins_a": 0, "wins_b": 0, "discordant": 0, "p_two_sided": 1.0}
    k = min(b, c)
    log_half = math.log(0.5)
    log_nf = math.lgamma(n + 1)
    p_tail = sum(math.exp(log_nf - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half) for i in range(k + 1))
    return {"wins_a": b, "wins_b": c, "discordant": n, "p_two_sided": min(1.0, 2.0 * p_tail)}


def solve_causal_milp(
    states: list[str],
    state_w: dict[str, float],
    action_acc: dict[tuple[str, str], float],
    action_cost: dict[tuple[str, str], float],
    actions: list[str],
    budget: float,
) -> dict[str, str]:
    m = gp.Model("dp_causal_cascade")
    m.Params.OutputFlag = 0
    x = m.addVars(states, actions, vtype=GRB.BINARY)
    for s in states:
        m.addConstr(gp.quicksum(x[s, a] for a in actions) == 1)
    m.addConstr(
        gp.quicksum(state_w[s] * action_cost[(s, a)] * x[s, a] for s in states for a in actions) <= budget
    )
    m.setObjective(
        gp.quicksum(state_w[s] * action_acc[(s, a)] * x[s, a] for s in states for a in actions),
        GRB.MAXIMIZE,
    )
    m.optimize()
    if m.SolCount == 0:
        cheapest = min(actions, key=lambda a: sum(state_w[s] * action_cost[(s, a)] for s in states))
        return {s: cheapest for s in states}
    return {s: next(a for a in actions if x[s, a].X > 0.5) for s in states}


def run_oof_cascade(
    items: list[dict[str, Any]],
    score_key: str,
    actions: list[str],
    costs: dict[str, float],
    budgets: list[float],
    n_bins: int = 5,
    n_folds: int = 5,
) -> list[dict[str, Any]]:
    """5-fold stratified OOF strictly causal Gurobi 14.0.0 MILP evaluation."""
    n = len(items)
    # Deterministic stratified fold assignment by primary target correctness
    pos_idx = [i for i in range(n) if items[i]["ok"][actions[0]] == 1]
    neg_idx = [i for i in range(n) if items[i]["ok"][actions[0]] == 0]
    fold_of = [0] * n
    for k, i in enumerate(pos_idx):
        fold_of[i] = k % n_folds
    for k, i in enumerate(neg_idx):
        fold_of[i] = k % n_folds

    frontier = []
    for B in budgets:
        oof_ok = [0] * n
        oof_cost = [0.0] * n
        action_counts = defaultdict(int)

        for f in range(n_folds):
            tr_idx = [i for i in range(n) if fold_of[i] != f]
            te_idx = [i for i in range(n) if fold_of[i] == f]

            # Fit quantile edges STRICTLY on training fold!
            tr_scores = np.array([items[i][score_key] for i in tr_idx], dtype=np.float64)
            edges = np.quantile(tr_scores, np.linspace(0.0, 1.0, n_bins + 1))

            def _state(i: int) -> str:
                s_val = items[i][score_key]
                b = int(np.searchsorted(edges[1:-1], s_val, side="right"))
                return f"agr{int(items[i]['agree'])}_b{b}"

            by_s: dict[str, list[int]] = defaultdict(list)
            for i in tr_idx:
                by_s[_state(i)].append(i)

            states = sorted(by_s.keys())
            state_w = {s: len(idxs) / len(tr_idx) for s, idxs in by_s.items()}
            act_acc = {}
            act_cost = {}
            for s, idxs in by_s.items():
                for a in actions:
                    act_acc[(s, a)] = sum(items[i]["ok"][a] for i in idxs) / len(idxs)
                    act_cost[(s, a)] = costs[a]

            pol = solve_causal_milp(states, state_w, act_acc, act_cost, actions, B)
            default_a = actions[0]
            for i in te_idx:
                st = _state(i)
                a = pol.get(st, default_a)
                oof_ok[i] = items[i]["ok"][a]
                oof_cost[i] = costs[a]
                action_counts[a] += 1

        frontier.append({
            "budget": round(B, 2),
            "oof_cost": round(float(np.mean(oof_cost)), 3),
            "oof_acc": round(sum(oof_ok) / n, 4),
            "oof_correct": sum(oof_ok),
            "oof_ok_vec": oof_ok,
            "tier_share": {a: round(action_counts[a] / n, 4) for a in actions},
        })
    return frontier


def main() -> None:
    root = Path(r"C:\Users\Noah\.gemini\antigravity\brain\756e5188-7cee-4470-966a-758b1347c735\scratch\alpine_results")
    dp_root = root / "decision_pro"
    repo_chm = Path(r"w:\Websites\Vectaix\Vectaix-LLM\CHM")

    eval_sum = json.loads((dp_root / "eval/pro_v1/evaluation_decision_pro_summary.json").read_text(encoding="utf-8"))
    calib = json.loads((dp_root / "ckpt/pro_v1/decision_pro_calibration.json").read_text(encoding="utf-8"))
    lora_rep = json.loads((dp_root / "ckpt/pro_v1/gurobi_lora_ranks.json").read_text(encoding="utf-8"))
    pack_rep = json.loads((dp_root / "ckpt/pro_v1/gurobi_pack_stats.json").read_text(encoding="utf-8"))
    corpus_stats = json.loads((dp_root / "data/v3_pro/corpus_stats.json").read_text(encoding="utf-8"))

    # --- 1. Full 1,132-item OOD MMLU-Pro Chemistry 4-Tier Cascade (4.21B Decision vs 56.8B Decision Pro) ---
    mmlu_dir = root / "mmlu_pro_chem"
    m_pro = [json.loads(l) for l in (mmlu_dir / "vectaix-c1-pro-solo.jsonl").open(encoding="utf-8") if l.strip()]
    m_p1 = [json.loads(l) for l in (mmlu_dir / "vectaix-c1-pro-t06-s1.jsonl").open(encoding="utf-8") if l.strip()]
    m_p2 = [json.loads(l) for l in (mmlu_dir / "vectaix-c1-pro-t06-s2.jsonl").open(encoding="utf-8") if l.strip()]
    m_c1 = [json.loads(l) for l in (mmlu_dir / "vectaix-c1-solo.jsonl").open(encoding="utf-8") if l.strip()]
    m_c2 = [json.loads(l) for l in (mmlu_dir / "vectaix-c1-t06-s1.jsonl").open(encoding="utf-8") if l.strip()]
    d4b_mmlu = json.loads((mmlu_dir / "decision_scores.json").read_text(encoding="utf-8"))
    dp_mmlu = json.loads((dp_root / "eval/pro_v1/mmlu_pro_decision_pro_scores.json").read_text(encoding="utf-8"))
    u_solo_mmlu = json.loads((root / "ultra/eval/vectaix_c1_ultra_final_solo/mmlu_pro_chem_1132.json").read_text(encoding="utf-8"))["cases"]
    u_sf_mmlu = json.loads((root / "ultra/eval/vectaix_c1_ultra_final_sf/sf_mmlu_pro_chem_1132.json").read_text(encoding="utf-8"))["cases"]

    mmlu_items = []
    for i in range(len(m_pro)):
        gold = m_pro[i]["gold"]
        preds = [m_pro[i]["pred"], m_p1[i]["pred"], m_p2[i]["pred"], m_c1[i]["pred"], m_c2[i]["pred"]]
        # 4B WVote
        w4 = defaultdict(float)
        for p, s in zip(preds, d4b_mmlu[i]):
            if p:
                w4[p] += s
        w4_ok = int((max(w4.items(), key=lambda kv: kv[1])[0] if w4 else preds[0]) == gold)
        # DP WVote
        wp = defaultdict(float)
        for p, s in zip(preds, dp_mmlu[i]):
            if p:
                wp[p] += s
        wp_ok = int((max(wp.items(), key=lambda kv: kv[1])[0] if wp else preds[0]) == gold)

        mmlu_items.append({
            "agree": int(bool(m_pro[i]["pred"]) and m_pro[i]["pred"] == m_c1[i]["pred"]),
            "score_4b": float(d4b_mmlu[i][0]),
            "score_dp": float(dp_mmlu[i][0]),
            "ok": {
                "T1_pro_solo": int(m_pro[i]["correct"]),
                "T2_compact_wvote_4b": w4_ok,
                "T2_compact_wvote_dp": wp_ok,
                "T3_ultra_solo": int(u_solo_mmlu[i]["ok"]),
                "T4_ultra_sf": int(u_sf_mmlu[i]["adj_ok"]),
            },
        })

    # Costs in normalized Pro-Solo units (1.0 = 1x Pro greedy; 2.5 = 5 compact passes; 4.5 = Ultra solo; 10.0 = Ultra SF)
    mmlu_budgets = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0]
    mmlu_4b_front = run_oof_cascade(
        mmlu_items, "score_4b",
        ["T1_pro_solo", "T2_compact_wvote_4b", "T3_ultra_solo", "T4_ultra_sf"],
        {"T1_pro_solo": 1.0, "T2_compact_wvote_4b": 2.5, "T3_ultra_solo": 4.5, "T4_ultra_sf": 10.0},
        mmlu_budgets,
    )
    mmlu_dp_front = run_oof_cascade(
        mmlu_items, "score_dp",
        ["T1_pro_solo", "T2_compact_wvote_dp", "T3_ultra_solo", "T4_ultra_sf"],
        {"T1_pro_solo": 1.0, "T2_compact_wvote_dp": 2.5, "T3_ultra_solo": 4.5, "T4_ultra_sf": 10.0},
        mmlu_budgets,
    )

    # --- 2. Full 2,785-item Official ChemBench 2.0.9 4-Tier Cascade (4.21B Decision vs 56.8B Decision Pro) ---
    cb_comp = json.loads((dp_root / "eval/pro_v1/chembench_compact_decision_pro_scores.json").read_text(encoding="utf-8"))
    cb_ultra = json.loads((dp_root / "eval/pro_v1/chembench_ultra_decision_pro_scores.json").read_text(encoding="utf-8"))
    u_by_cid = {int(r["case_id"]): r for r in cb_ultra}

    cb_items = []
    for r in cb_comp:
        cid = int(r["case_id"])
        ur = u_by_cid[cid]
        # Compact 4B WVote & DP WVote
        m_ans, m_ok = r["member_answers"], r["member_ok"]
        ok_map = {a: ok for a, ok in zip(m_ans, m_ok) if a}
        w4, wp = defaultdict(float), defaultdict(float)
        for a, s4, sp in zip(m_ans, r["decision_4b_scores"], r["decision_pro_scores"]):
            if a:
                w4[a] += s4
                wp[a] += sp
        w4_ok = ok_map[max(w4.items(), key=lambda kv: kv[1])[0]] if w4 else m_ok[0]
        wp_ok = ok_map[max(wp.items(), key=lambda kv: kv[1])[0]] if wp else m_ok[0]

        # Exact Cross-Scale Adjudicator (on non-adjudicated unanimous items, cross-scale vote winner; on adjudicated, ur['oks'][3])
        # ur['preds'] = [u0, u1, u2, u_adj_or_u0, pro, c1], ur['oks'] same
        if ur["adjudicated"]:
            xs_adj_ok = int(ur["oks"][3])
        else:
            # Unanimous or majority cross-scale vote (3x Ultra + Pro + C1)
            vc = defaultdict(int)
            ok_u = {}
            for k in (0, 1, 2, 4, 5):
                pk = ur["preds"][k]
                if pk:
                    vc[pk] += 1
                    ok_u[pk] = int(ur["oks"][k])
            xs_adj_ok = ok_u[max(vc.items(), key=lambda kv: kv[1])[0]] if vc else int(ur["oks"][0])

        cb_items.append({
            "agree": int(bool(m_ans[0]) and m_ans[0] == m_ans[3]),
            "score_4b": float(r["decision_4b_scores"][0]),
            "score_dp": float(r["decision_pro_scores"][0]),
            "ok": {
                "T1_pro_solo": int(r["pro_ok"]),
                "T2_compact_wvote_4b": int(w4_ok),
                "T2_compact_wvote_dp": int(wp_ok),
                "T3_ultra_solo": int(ur["oks"][0]),
                "T4_ultra_xs_adj": xs_adj_ok,
            },
        })

    cb_budgets = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0]
    cb_4b_front = run_oof_cascade(
        cb_items, "score_4b",
        ["T1_pro_solo", "T2_compact_wvote_4b", "T3_ultra_solo", "T4_ultra_xs_adj"],
        {"T1_pro_solo": 1.0, "T2_compact_wvote_4b": 2.5, "T3_ultra_solo": 4.5, "T4_ultra_xs_adj": 10.0},
        cb_budgets,
        n_bins=8,
    )
    cb_dp_front = run_oof_cascade(
        cb_items, "score_dp",
        ["T1_pro_solo", "T2_compact_wvote_dp", "T3_ultra_solo", "T4_ultra_xs_adj"],
        {"T1_pro_solo": 1.0, "T2_compact_wvote_dp": 2.5, "T3_ultra_solo": 4.5, "T4_ultra_xs_adj": 10.0},
        cb_budgets,
        n_bins=8,
    )
    # Compact-only 2-tier cascade on ChemBench (Pro Solo 1.0x -> Compact WVote 2.5x)
    cb2_budgets = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5]
    cb2_4b = run_oof_cascade(
        cb_items, "score_4b",
        ["T1_pro_solo", "T2_compact_wvote_4b"],
        {"T1_pro_solo": 1.0, "T2_compact_wvote_4b": 2.5},
        cb2_budgets,
        n_bins=8,
    )
    cb2_dp = run_oof_cascade(
        cb_items, "score_dp",
        ["T1_pro_solo", "T2_compact_wvote_dp"],
        {"T1_pro_solo": 1.0, "T2_compact_wvote_dp": 2.5},
        cb2_budgets,
        n_bins=8,
    )

    # Print side-by-side Pareto tables + exact McNemar at matched budgets!
    print("=== MMLU-Pro Chemistry (1,132) 5-Fold OOF Gurobi 14.0.0 4-Tier Cascade ===")
    mmlu_comp = []
    for a, b in zip(mmlu_4b_front, mmlu_dp_front):
        mc = mcnemar_exact(b["oof_ok_vec"], a["oof_ok_vec"])
        print(f"  B={a['budget']:4.1f}x | 4B={a['oof_acc']:.4f} (cost {a['oof_cost']:4.2f}x) | DP={b['oof_acc']:.4f} (cost {b['oof_cost']:4.2f}x) | delta={(b['oof_acc']-a['oof_acc'])*100:+5.2f}pp (p={mc['p_two_sided']:.2e})")
        mmlu_comp.append({
            "budget": a["budget"],
            "decision_4b": {k: v for k, v in a.items() if k != "oof_ok_vec"},
            "decision_pro": {k: v for k, v in b.items() if k != "oof_ok_vec"},
            "delta_pp": round((b["oof_acc"] - a["oof_acc"]) * 100, 2),
            "mcnemar_dp_vs_4b": mc,
        })

    print("\n=== Official ChemBench 2.0.9 (2,785) 5-Fold OOF Gurobi 14.0.0 4-Tier Cascade ===")
    cb_comp_out = []
    for a, b in zip(cb_4b_front, cb_dp_front):
        mc = mcnemar_exact(b["oof_ok_vec"], a["oof_ok_vec"])
        print(f"  B={a['budget']:4.1f}x | 4B={a['oof_acc']:.4f} (cost {a['oof_cost']:4.2f}x) | DP={b['oof_acc']:.4f} (cost {b['oof_cost']:4.2f}x) | delta={(b['oof_acc']-a['oof_acc'])*100:+5.2f}pp (p={mc['p_two_sided']:.2e})")
        cb_comp_out.append({
            "budget": a["budget"],
            "decision_4b": {k: v for k, v in a.items() if k != "oof_ok_vec"},
            "decision_pro": {k: v for k, v in b.items() if k != "oof_ok_vec"},
            "delta_pp": round((b["oof_acc"] - a["oof_acc"]) * 100, 2),
            "mcnemar_dp_vs_4b": mc,
        })

    print("\n=== Official ChemBench 2.0.9 (2,785) Compact 2-Tier Cascade (Pro Solo -> WVote) ===")
    cb2_comp_out = []
    for a, b in zip(cb2_4b, cb2_dp):
        mc = mcnemar_exact(b["oof_ok_vec"], a["oof_ok_vec"])
        print(f"  B={a['budget']:4.2f}x | 4B={a['oof_acc']:.4f} (cost {a['oof_cost']:4.2f}x) | DP={b['oof_acc']:.4f} (cost {b['oof_cost']:4.2f}x) | delta={(b['oof_acc']-a['oof_acc'])*100:+5.2f}pp (p={mc['p_two_sided']:.2e})")
        cb2_comp_out.append({
            "budget": a["budget"],
            "decision_4b": {k: v for k, v in a.items() if k != "oof_ok_vec"},
            "decision_pro": {k: v for k, v in b.items() if k != "oof_ok_vec"},
            "delta_pp": round((b["oof_acc"] - a["oof_acc"]) * 100, 2),
            "mcnemar_dp_vs_4b": mc,
        })

    # Compute exact Ultra Cross-Scale Adjudicator accuracy verified on cb_items
    xs_adj_acc = sum(x["ok"]["T4_ultra_xs_adj"] for x in cb_items) / len(cb_items)
    print(f"\nVerified T4_ultra_xs_adj exact acc on 2,785 ChemBench: {xs_adj_acc:.4f} ({sum(x['ok']['T4_ultra_xs_adj'] for x in cb_items)}/2785)")

    master = {
        "model": {
            "name": "Vectaix C1 Decision Pro",
            "hf_repo": "Asher-Wu/vectaix-c1-decision-pro",
            "backbone": "Qwen/Qwen4-35B-A3B",
            "total_params": "56.8B (3.0B active)",
            "trainable_lora_params": 47966208,
            "bf16_shards": calib.get("bf16_shards", 22),
            "temperature": eval_sum["temperature"],
            "wiseft_selected": {
                "lambda_lang": calib.get("selected_lambda_lang", 1.0),
                "lambda_vis": calib.get("selected_lambda_vis", 1.0),
                "sweep": calib.get("wiseft_sweep", []),
            },
        },
        "corpus_v3": corpus_stats,
        "gurobi_training_opt": {
            "mode_b_packing": pack_rep,
            "heterogeneous_lora": lora_rep,
        },
        "zero_shot_qwen4_baseline": {
            "val_v2": calib.get("zero_shot_val_v2", {}),
            "val_frontier": calib.get("zero_shot_val_frontier", {}),
            "val_mm": calib.get("zero_shot_val_mm", {}),
        },
        "benchmarks": eval_sum,
        "gurobi_14_oof_cascades": {
            "mmlu_pro_chem_1132": mmlu_comp,
            "chembench_2785": cb_comp_out,
            "chembench_2785_compact_2tier": cb2_comp_out,
        },
    }

    out_path = repo_chm / "evaluation_decision_pro_summary.json"
    out_path.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved master frozen summary -> {out_path}")


if __name__ == "__main__":
    main()
