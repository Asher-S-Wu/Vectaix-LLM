"""Official OpenMined ScreamingFace Fusion benchmark evaluation for the Vectaix C1 Family on inspect-chembench.

Evaluates the controlled Solo -> Fusion ablation ladder against the official ScreamingFace Engine
running locally (http://127.0.0.1:9108) with local Vectaix C1 models served at http://127.0.0.1:1234/v1:

  1. vectaix-c1-lite-solo             : Vectaix C1 Lite (0.75B) greedy solo
  2. vectaix-c1-solo                  : Vectaix C1 (4.21B) greedy solo
  3. vectaix-c1-pro-solo              : Vectaix C1 Pro (8.95B) greedy solo
  4. vectaix-c1-fusion-vote           : 5-member Vectaix C1 panel (3x Pro + 2x C1) >> sf.Vote([ANSWER])
  5. vectaix-c1-fusion-decision-bon   : Same cached 5-member panel >> sf.Judge(vectaix-c1-decision) >> sf.ArgMax
  6. vectaix-c1-fusion-decision-wvote : Same cached 5-member panel + cached Decision scores >> sf.Vote(weights="score:judge")
  7. vectaix-c1-fusion-adjudicator    : Same cached panel + Decision scores >> sf.Rank(3) >> sf.Synthesize(vectaix-c1-pro)

Because ScreamingFace's local SQLite request cache is enabled, recipes 4-7 reuse 100% of the 5-member
panel generations and recipes 5-7 reuse 100% of the Vectaix C1 Decision verifier scores.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
from typing import Any

import screamingface as sf

BENCHMARK_ID = "inspect-chembench"
ANSWER_TAG_RE = re.compile(r"\[ANSWER\]([^\[\]]+)\[/ANSWER\]", re.IGNORECASE | re.DOTALL)

# RE2-compatible extractor matching inspect-chembench's official [ANSWER]...[/ANSWER] contract
CHEM_ANSWER_EXTRACT = sf.Extract(
    "regex",
    pattern=r"\[ANSWER\]([^\[\]]+)\[/ANSWER\]",
    group=1,
    occurrence="last",
    ignore_case=True,
)

# Explicit 2-shot format instruction embedded transparently in the ScreamingFace url4 recipe
# so models trained on \boxed{} consistently emit inspect-chembench's [ANSWER]...[/ANSWER] contract.
CHEMBENCH_SOLVER_PROMPT = (
    "You are Vectaix C1, an expert chemist solving a ChemBench problem. "
    "Reason carefully through stoichiometry, thermodynamics, spectroscopy, kinetics, or structure. "
    "NEVER use \\boxed{}. You MUST wrap your final answer strictly inside [ANSWER] and [/ANSWER] tags "
    "at the very end of your response, matching the exact format requested by the question.\n\n"
    "Example 1 (multiple choice):\n"
    "Question: Which element has atomic number 6? A. Nitrogen B. Carbon C. Oxygen\n"
    "Response: Carbon has 6 protons, corresponding to option B.\n[ANSWER]B[/ANSWER]\n\n"
    "Example 2 (numeric):\n"
    "Question: What is the molar mass of H2O in g/mol?\n"
    "Response: M(H2O) = 2*1.008 + 15.999 = 18.015 g/mol.\n[ANSWER]18.015[/ANSWER]"
)

DECISION_JUDGE_RUBRIC = (
    "Score each candidate chemistry solution in [0, 1] by its calibrated probability of being physically, "
    "mathematically, stoichiometrically, and format-wise correct (including valid [ANSWER]...[/ANSWER] tags)."
)

CHEM_ADJUDICATE_PROMPT = (
    "You are Vectaix C1 Pro acting as the final chemistry adjudicator. "
    "You are given a JSON object with the original chemistry problem ('input') and the top-ranked candidate solutions "
    "('selected') pre-verified by Vectaix C1 Decision. "
    "Carefully cross-check equations, units, significant figures, stereochemistry, and option letters across the candidates, "
    "resolve any disagreement from first principles, and output ONLY your final verified answer wrapped strictly in "
    "[ANSWER] and [/ANSWER] tags matching the exact format requested in the question."
)


def build_recipes(use_format_prompt: bool = True) -> OrderedDict[str, sf.Recipe]:
    """Construct the controlled Vectaix C1 Solo + ScreamingFace Fusion ablation suite."""
    prompt_kw = {"prompt": CHEMBENCH_SOLVER_PROMPT} if use_format_prompt else {}

    def _solo(route: str, name: str) -> sf.Model:
        return sf.Model(
            route,
            name=name,
            **prompt_kw,
        )

    # Shared 5-member heterogeneous Vectaix C1 panel (100% cache-reused across recipes 4-7):
    # Combines deterministic greedy anchors (reused directly from Solo runs!) with 3 stochastic
    # exploratory trajectories (T=0.6, top_p=0.95) for both stronger accuracy and 30% lower compute.
    panel_members = [
        sf.Model("local/vectaix-c1-pro", name="pro-greedy", optional=True, **prompt_kw),
        sf.Model("local/vectaix-c1-pro-t06-s1", name="pro-s1", optional=True, **prompt_kw),
        sf.Model("local/vectaix-c1-pro-t06-s2", name="pro-s2", optional=True, **prompt_kw),
        sf.Model("local/vectaix-c1", name="c1-greedy", optional=True, **prompt_kw),
        sf.Model("local/vectaix-c1-t06-s1", name="c1-s1", optional=True, **prompt_kw),
    ]

    decision_judge = sf.Judge(
        "local/vectaix-c1-decision",
        rubric=DECISION_JUDGE_RUBRIC,
    )

    adjudicator_writer = sf.Model(
        "local/vectaix-c1-pro",
        name="pro-adjudicator",
    )

    recipes: OrderedDict[str, sf.Recipe] = OrderedDict()
    recipes["vectaix-c1-pro-solo"] = _solo("local/vectaix-c1-pro", "vectaix-c1-pro-solo")
    recipes["vectaix-c1-solo"] = _solo("local/vectaix-c1", "vectaix-c1-solo")
    recipes["vectaix-c1-fusion-vote"] = (
        sf.Fanout(panel_members, quorum=1, name="vectaix-c1-fusion-vote")
        >> sf.Vote(over=CHEM_ANSWER_EXTRACT)
    )
    recipes["vectaix-c1-fusion-decision-bon"] = (
        sf.Fanout(panel_members, quorum=1, name="vectaix-c1-fusion-decision-bon")
        >> decision_judge
        >> sf.ArgMax("score:judge")
    )
    recipes["vectaix-c1-fusion-decision-wvote"] = (
        sf.Fanout(panel_members, quorum=1, name="vectaix-c1-fusion-decision-wvote")
        >> decision_judge
        >> sf.Vote(over=CHEM_ANSWER_EXTRACT, weights="score:judge")
    )
    recipes["vectaix-c1-fusion-adjudicator"] = (
        sf.Fanout(panel_members, quorum=1, name="vectaix-c1-fusion-adjudicator")
        >> decision_judge
        >> sf.Rank(3, by="score:judge")
        >> sf.Synthesize(adjudicator_writer, prompt=CHEM_ADJUDICATE_PROMPT)
    )
    recipes["vectaix-c1-lite-solo"] = _solo("local/vectaix-c1-lite", "vectaix-c1-lite-solo")
    return recipes


def inspect_report_candidate(cand_res: Any, cases_out: Path) -> dict[str, Any]:
    """Extract official ScreamingFace metrics + [ANSWER] compliance diagnostics from a CandidateResult."""
    n_cases = 0
    n_tagged = 0
    n_failed = 0
    n_correct = 0
    score_sum = 0.0

    with cases_out.open("w", encoding="utf-8") as f:
        for c in cand_res.cases:
            n_cases += 1
            ans_text = str(c.output or "")
            has_tag = bool(ANSWER_TAG_RE.search(ans_text))
            if has_tag:
                n_tagged += 1
            failed = c.status == "failed" or bool(c.failures)
            if failed:
                n_failed += 1
            g_score = float(c.grade.score) if (c.grade is not None and c.grade.score is not None) else 0.0
            score_sum += g_score
            if g_score >= 0.999999:
                n_correct += 1
            rec = {
                "case_id": c.case_id,
                "status": c.status,
                "score": g_score,
                "has_answer_tag": has_tag,
                "failed": failed,
                "failures": [fl.to_dict() for fl in c.failures] if c.failures else [],
                "output_preview": ans_text[:400],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "name": cand_res.name,
        "score": float(cand_res.score) if cand_res.score is not None else (score_sum / max(n_cases, 1)),
        "coverage": float(cand_res.coverage),
        "exact_correct": n_correct,
        "n_cases": n_cases,
        "answer_tag_rate": round(n_tagged / max(n_cases, 1), 4),
        "n_failed": n_failed,
        "cache_hits": int(cand_res.cache_hits),
        "attempt_id": cand_res.attempt_id,
        "url4": str(cand_res.url4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run Vectaix C1 ScreamingFace Fusion suite on inspect-chembench.")
    p.add_argument("--engine-url", default="http://127.0.0.1:9108")
    p.add_argument("--scoreboard-url", default="http://127.0.0.1:9106")
    p.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    p.add_argument("--limit", type=int, default=30, help="Case count when --mode=pilot")
    p.add_argument("--shards", type=int, default=12, help="Concurrent case shards to saturate GPU micro-batching")
    p.add_argument("--candidates", nargs="+", default=None, help="Optional subset of candidate names to evaluate")
    p.add_argument("--no-format-prompt", action="store_true", help="Disable the [ANSWER] format system prompt")
    p.add_argument("--publish", action="store_true", help="Publish completed full runs to local ScreamingFace scoreboard")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--sync-drive-dir", type=Path, default=None, help="Sync outputs & SQLite cache after each candidate")
    p.add_argument("--skip-done", action="store_true", help="Skip candidates already present in summary JSON")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf.configure(engine_url=args.engine_url, scoreboard_url=args.scoreboard_url)

    # Verify benchmark and local models are visible in the local ScreamingFace stack
    bench_info = sf.benchmarks.get(BENCHMARK_ID)
    local_models = [m.id for m in sf.models.list() if m.id.startswith("local/")]
    print(
        f"[sf-chembench] Benchmark={bench_info.id} rev={bench_info.revision} cases={bench_info.case_count} | "
        f"Local models={local_models}",
        flush=True,
    )

    all_recipes = build_recipes(use_format_prompt=not args.no_format_prompt)
    selected_names = args.candidates if args.candidates else list(all_recipes.keys())
    unknown = [n for n in selected_names if n not in all_recipes]
    if unknown:
        raise ValueError(f"Unknown candidate names: {unknown}. Valid: {list(all_recipes.keys())}")

    eval_limit = args.limit if args.mode == "pilot" else None
    total_cases = eval_limit if eval_limit is not None else int(bench_info.case_count)
    # Recipes whose upstream members + judge are already 100% cached need no sharded warm-up
    zero_gen_recipes = {"vectaix-c1-fusion-decision-wvote"}

    summary_path = args.out_dir / f"summary_{args.mode}.json"
    summary: dict[str, Any] = {
        "benchmark": bench_info.id,
        "revision": bench_info.revision,
        "benchmark_case_count": bench_info.case_count,
        "mode": args.mode,
        "limit": eval_limit,
        "shards": args.shards,
        "use_format_prompt": not args.no_format_prompt,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": {},
        "url4_recipes": {},
    }
    if summary_path.is_file():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["results"].update(prev.get("results", {}))
        summary["url4_recipes"].update(prev.get("url4_recipes", {}))

    # Run each candidate sequentially; use concurrent official cases= shards to saturate GPU batching,
    # then execute one clean unsharded official sf.evaluate() replay from server cache for the canonical Report & url4.
    import shutil

    def _sync_drive() -> None:
        if args.sync_drive_dir is None:
            return
        args.sync_drive_dir.mkdir(parents=True, exist_ok=True)
        for fp in args.out_dir.iterdir():
            if fp.is_file() and not fp.name.endswith(("-wal", "-shm")):
                shutil.copy2(fp, args.sync_drive_dir / fp.name)
        print(f"[sf-chembench] Synced checkpoint -> {args.sync_drive_dir}", flush=True)

    for name in selected_names:
        if args.skip_done and name in summary["results"]:
            print(f"[sf-chembench] Skipping {name} (already completed: score={summary['results'][name]['score']:.4f})", flush=True)
            continue
        recipe = all_recipes[name]
        t0 = time.perf_counter()
        n_shards = min(args.shards, total_cases) if (args.shards > 1 and name not in zero_gen_recipes) else 1
        print(
            f"\n[sf-chembench] >>> Evaluating {name} (mode={args.mode}, cases={total_cases}, shards={n_shards})...",
            flush=True,
        )
        if n_shards > 1:
            # 1-based Case IDs, each shard capped well below MAX_SELECTED_CASES=1000
            all_ids = list(range(1, total_cases + 1))
            # Partition into <=500-case chunks so even full 2,785-case runs obey MAX_SELECTED_CASES=1000
            n_buckets = max(n_shards, (total_cases + 499) // 500)
            shards = [all_ids[i::n_buckets] for i in range(n_buckets) if all_ids[i::n_buckets]]
            done_cnt = 0

            def _run_shard(idx_shard: tuple[int, list[int]]) -> None:
                nonlocal done_cnt
                s_idx, s_ids = idx_shard
                sf.evaluate(recipe, benchmark=BENCHMARK_ID, cases=s_ids, use_cache=True, progress=False)
                done_cnt += 1
                print(
                    f"[sf-chembench]   shard {done_cnt}/{len(shards)} done ({name}, n={len(s_ids)}, "
                    f"elapsed={time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

            with ThreadPoolExecutor(max_workers=n_shards) as pool:
                list(pool.map(_run_shard, enumerate(shards)))

        report = sf.evaluate(
            recipe,
            benchmark=BENCHMARK_ID,
            limit=eval_limit,
            use_cache=True,
            progress=True,
        )
        elapsed = time.perf_counter() - t0
        cand_res = report.candidates[0]
        report_json_path = args.out_dir / f"report_{args.mode}_{name}.json"
        report.export(report_json_path)
        cases_path = args.out_dir / f"cases_{args.mode}_{name}.jsonl"
        metrics = inspect_report_candidate(cand_res, cases_path)
        metrics["elapsed_s"] = round(elapsed, 2)
        metrics["run_id"] = report.run_id
        metrics["report_file"] = report_json_path.name

        if args.publish and args.mode == "full":
            try:
                sub = sf.leaderboards.submit(cand_res, authors=["Vectaix"])
                metrics["published"] = True
                metrics["score_id"] = str(sub.id)
            except Exception as exc:
                metrics["published"] = False
                metrics["publish_error"] = str(exc)

        summary["results"][name] = metrics
        if metrics.get("url4"):
            summary["url4_recipes"][name] = metrics["url4"]
        summary["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        print(
            f"[sf-chembench] <<< {name}: score={metrics['score']:.4f} "
            f"({metrics['exact_correct']}/{metrics['n_cases']}) | "
            f"[ANSWER]_rate={metrics['answer_tag_rate']:.2%} | failed={metrics['n_failed']} | "
            f"time={elapsed:.1f}s",
            flush=True,
        )
        _sync_drive()

    # Export local scoreboard snapshot if published
    if args.publish and args.mode == "full":
        try:
            lb = sf.leaderboards.get(BENCHMARK_ID)
            entries = [
                {
                    "rank": getattr(e, "rank", idx + 1),
                    "candidate": getattr(e, "candidate_name", getattr(e, "name", str(e))),
                    "score": getattr(e, "score", None),
                }
                for idx, e in enumerate(getattr(lb, "entries", []))
            ]
            summary["local_leaderboard"] = entries
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            print(f"[sf-chembench] Note: leaderboard snapshot skipped ({exc})", flush=True)

    print(f"\n[sf-chembench] Completed {args.mode} suite! Saved summary to {summary_path}", flush=True)
    print(json.dumps({k: v["score"] for k, v in summary["results"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
