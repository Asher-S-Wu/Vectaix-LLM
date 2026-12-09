"""CPU-only zero-GPU canonical ScreamingFace inspect-chembench replay from baselines_cache.sqlite3.

Given an already-populated SQLite completion cache (from c1/run_sf_baselines_alpine.py),
starts a lightweight FastAPI server on CPU that answers every chat completion directly from
SQLite (<1 ms/case, 0 GPU VRAM), runs canonical single-pass ScreamingFace inspect-chembench
scoring, and writes summary_baselines.json, report_full_<route>.json, and cases_full_<route>.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
import time
from typing import Any
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException
import uvicorn

BENCHMARK_ID = "inspect-chembench"
ANSWER_TAG_RE = re.compile(r"\[ANSWER\]([^\[\]]+)\[/ANSWER\]", re.IGNORECASE | re.DOTALL)

BASELINE_SOLVER_PROMPT = (
    "You are an expert chemist solving a ChemBench problem. "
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


def make_key(model_id: str, messages: list[dict[str, Any]], max_new: int) -> str:
    payload = json.dumps({"m": model_id, "msgs": messages, "mx": max_new}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_cache_server(route: str, db_path: Path, port: int) -> None:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False, timeout=30)
    rows = conn.execute("SELECT cache_key, response_json FROM completions WHERE model_id = ?", (route,)).fetchall()
    cache = {k: json.loads(v) for k, v in rows}
    conn.close()
    print(f"[cache-srv] Loaded {len(cache)} cached completions for {route} from {db_path}", flush=True)

    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "route": route, "cached": len(cache)}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": route, "object": "model", "owned_by": "alpine-cache"}]}

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict[str, Any]) -> dict[str, Any]:
        messages = body.get("messages") or []
        req_max = body.get("max_completion_tokens") or body.get("max_tokens") or 1536
        max_new = min(max(int(req_max), 64), 1536)
        key = make_key(route, messages, max_new)
        hit = cache.get(key)
        if hit is None:
            raise HTTPException(status_code=503, detail=f"Cache miss for {route} (max_new={max_new})")
        return hit

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def wait_http(url: str, timeout_s: int = 60) -> dict[str, Any]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urlopen(url, timeout=3) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Timeout waiting for {url}")


def run_replay(args: argparse.Namespace) -> None:
    import screamingface as sf

    out_dir: Path = args.out_dir
    db_path = out_dir / "baselines_cache.sqlite3"
    sf_data: Path = args.sf_data_dir
    sf_data.mkdir(parents=True, exist_ok=True)
    gw_port = 9105 + args.sf_port_offset
    sb_port = 9106 + args.sf_port_offset
    eng_port = 9108 + args.sf_port_offset

    sf_bin = str(Path(sys.executable).parent / "screamingface")
    sf_env = {
        **os.environ,
        "AIGW_LOCAL_ENABLED": "true",
        "AIGW_LOCAL_BASE_URL": f"http://127.0.0.1:{args.port}/v1",
        "AIGW_OPENROUTER_ENABLED": "false",
        "AIGW_PROVIDER_MAX_CONCURRENCY_OVERRIDES": '{"local": 32}',
        "AIGW_REQUEST_CACHE_ENABLED": "true",
        "SCREAMINGFACE_ANALYTICS": "0",
    }

    summary_path = out_dir / "summary_baselines.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {"benchmark": BENCHMARK_ID, "mode": "full", "results": {}, "url4_recipes": {}}
    )

    srv = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "serve", "--route", args.route, "--db", str(db_path), "--port", str(args.port)],
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    try:
        h = wait_http(f"http://127.0.0.1:{args.port}/health")
        print(f"[replay] Cache server READY: {h}", flush=True)
        subprocess.run(f"{sf_bin} --data-dir {sf_data} down || true", shell=True, env=sf_env, check=False)
        time.sleep(1)
        subprocess.run(
            f"{sf_bin} --data-dir {sf_data} up --gateway-port {gw_port} --scoreboard-port {sb_port} --engine-port {eng_port}",
            shell=True,
            env=sf_env,
            check=True,
        )
        subprocess.run(f"{sf_bin} --data-dir {sf_data} prepare {BENCHMARK_ID}", shell=True, env=sf_env, check=True)
        sf.configure(engine_url=f"http://127.0.0.1:{eng_port}", scoreboard_url=f"http://127.0.0.1:{sb_port}")
        bm = sf.benchmarks.get(BENCHMARK_ID)
        summary["revision"] = bm.revision
        summary["benchmark_case_count"] = int(bm.case_count)

        recipe = sf.Model(f"local/{args.route}", name=args.route, prompt=BASELINE_SOLVER_PROMPT)
        t0 = time.perf_counter()
        total_n = int(bm.case_count)
        chunk_sz = int(args.chunk_size)
        all_cases: list[dict[str, Any]] = []
        url4_str = ""

        def _restart_sf() -> None:
            subprocess.run(f"{sf_bin} --data-dir {sf_data} down || true", shell=True, env=sf_env, check=False)
            time.sleep(1)
            subprocess.run(
                f"{sf_bin} --data-dir {sf_data} up --gateway-port {gw_port} --scoreboard-port {sb_port} --engine-port {eng_port}",
                shell=True,
                env=sf_env,
                check=True,
            )
            sf.configure(engine_url=f"http://127.0.0.1:{eng_port}", scoreboard_url=f"http://127.0.0.1:{sb_port}")

        def _on_alarm(_signum: int, _frame: Any) -> None:
            raise TimeoutError("Chunk scoring timed out")

        signal.signal(signal.SIGALRM, _on_alarm)

        def _score_range(cids: list[int]) -> list[dict[str, Any]]:
            nonlocal url4_str
            try:
                signal.alarm(40 if len(cids) > 50 else 18)
                rep = sf.evaluate(recipe, benchmark=BENCHMARK_ID, cases=cids, use_cache=True, progress=False)
                signal.alarm(0)
                cres = rep.candidates[0]
                if not url4_str:
                    url4_str = str(cres.url4)
                out_list = []
                for c in cres.cases:
                    out_txt = str(c.output or "")
                    g_score = float(c.grade.score) if (c.grade is not None and c.grade.score is not None) else 0.0
                    out_list.append(
                        {
                            "case_id": int(c.case_id),
                            "status": str(c.status),
                            "score": g_score,
                            "has_answer_tag": bool(ANSWER_TAG_RE.search(out_txt)),
                            "failed": c.status == "failed" or bool(c.failures),
                            "failures": [fl.to_dict() if hasattr(fl, "to_dict") else str(fl) for fl in (c.failures or [])],
                            "output_preview": out_txt[-300:],
                        }
                    )
                return out_list
            except Exception as exc:
                signal.alarm(0)
                print(f"[replay]   WARN range {cids[0]}..{cids[-1]} (n={len(cids)}) failed: {str(exc)[:120]}", flush=True)
                _restart_sf()
                if len(cids) == 1:
                    return [
                        {
                            "case_id": int(cids[0]),
                            "status": "scorer_timeout",
                            "score": 0.0,
                            "has_answer_tag": False,
                            "failed": True,
                            "failures": [{"reason": "inspect_chembench_scorer_timeout", "error": str(exc)[:200]}],
                            "output_preview": "[degenerate output caused inspect-chembench scorer timeout]",
                        }
                    ]
                mid = len(cids) // 2
                return _score_range(cids[:mid]) + _score_range(cids[mid:])

        for start_id in range(1, total_n + 1, chunk_sz):
            end_id = min(total_n, start_id + chunk_sz - 1)
            cids = list(range(start_id, end_id + 1))
            all_cases.extend(_score_range(cids))
            print(f"[replay]   {args.route}: scored {len(all_cases)}/{total_n} ({time.perf_counter()-t0:.1f}s)", flush=True)
        elapsed = time.perf_counter() - t0
        all_cases.sort(key=lambda r: r["case_id"])
        assert len(all_cases) == total_n, f"Expected {total_n}, got {len(all_cases)}"

        summary["url4_recipes"][args.route] = url4_str
        cases_fp = out_dir / f"cases_full_{args.route}.jsonl"
        n_ans = sum(1 for r in all_cases if r["has_answer_tag"])
        n_fail = sum(1 for r in all_cases if r["failed"])
        n_pass = sum(1 for r in all_cases if r["score"] >= 0.999999)
        mean_score = sum(r["score"] for r in all_cases) / len(all_cases)
        with cases_fp.open("w", encoding="utf-8") as cf:
            for r in all_cases:
                cf.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary["results"][args.route] = {
            "score": float(mean_score),
            "passed": n_pass,
            "total": len(all_cases),
            "answer_tag_rate": n_ans / max(1, len(all_cases)),
            "failed": n_fail,
            "elapsed_s": round(elapsed, 2),
            "cases_file": cases_fp.name,
        }
        summary["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[replay] DONE {args.route}: score={mean_score:.4f} ({n_pass}/{len(all_cases)}) "
            f"| [ANSWER]={n_ans/len(all_cases)*100:.2f}% | failed={n_fail} | time={elapsed:.1f}s",
            flush=True,
        )
    finally:
        srv.terminate()
        subprocess.run(f"{sf_bin} --data-dir {sf_data} down || true", shell=True, env=sf_env, check=False)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("serve")
    ps.add_argument("--route", required=True)
    ps.add_argument("--db", type=Path, required=True)
    ps.add_argument("--port", type=int, default=1534)

    pr = sub.add_parser("replay")
    pr.add_argument("--route", required=True)
    pr.add_argument("--out-dir", type=Path, required=True)
    pr.add_argument("--sf-data-dir", type=Path, required=True)
    pr.add_argument("--port", type=int, default=1534)
    pr.add_argument("--sf-port-offset", type=int, default=300)
    pr.add_argument("--chunk-size", type=int, default=250)

    args = p.parse_args()
    if args.cmd == "serve":
        run_cache_server(args.route, args.db, args.port)
    else:
        run_replay(args)


if __name__ == "__main__":
    main()
