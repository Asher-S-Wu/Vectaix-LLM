"""Matched 2,785-case OpenMined ScreamingFace inspect-chembench evaluation for public <=10B baselines on Alpine HPC.

Uses the exact same inspect-chembench revision (a36d91b7eb601253), deterministic [ANSWER]...[/ANSWER]
scorer, 2-shot solver format instructions, greedy decoding (T=0.0), and 1,536-token generation budget
as Vectaix C1 (c1/sf_local_server.py & c1/run_sf_chembench.py).

Supports:
  - qwen3.5-9b-nothink         : Qwen/Qwen3.5-9B (enable_thinking=False, greedy)
  - qwen3.5-9b-think           : Qwen/Qwen3.5-9B (enable_thinking=True, greedy)
  - qwen3.5-4b-nothink         : Qwen/Qwen3.5-4B (enable_thinking=False, greedy)
  - qwen3.5-4b-think           : Qwen/Qwen3.5-4B (enable_thinking=True, greedy)
  - chemdfm-v1.5-8b            : OpenDFM/ChemDFM-v1.5-8B (native chat template, greedy)
  - deepseek-r1-distill-qwen-7b: deepseek-ai/DeepSeek-R1-Distill-Qwen-7B (native chat template, greedy)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.request import urlopen
import uuid

from fastapi import FastAPI, HTTPException
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import uvicorn

BENCHMARK_ID = "inspect-chembench"
ANSWER_TAG_RE = re.compile(r"\[ANSWER\]([^\[\]]+)\[/ANSWER\]", re.IGNORECASE | re.DOTALL)

# Word-for-word identical 2-shot [ANSWER] format contract as c1/run_sf_chembench.py (neutral persona)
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

BASELINE_SPECS: dict[str, dict[str, Any]] = {
    "qwen3.5-9b-nothink": {
        "repo_id": "Qwen/Qwen3.5-9B",
        "enable_thinking": False,
        "batch_size": 28,
    },
    "qwen3.5-9b-think": {
        "repo_id": "Qwen/Qwen3.5-9B",
        "enable_thinking": True,
        "batch_size": 24,
    },
    "qwen3.5-4b-nothink": {
        "repo_id": "Qwen/Qwen3.5-4B",
        "enable_thinking": False,
        "batch_size": 36,
    },
    "qwen3.5-4b-think": {
        "repo_id": "Qwen/Qwen3.5-4B",
        "enable_thinking": True,
        "batch_size": 32,
    },
    "chemdfm-v1.5-8b": {
        "repo_id": "OpenDFM/ChemDFM-v1.5-8B",
        "enable_thinking": None,
        "batch_size": 32,
    },
    "deepseek-r1-distill-qwen-7b": {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "enable_thinking": None,
        "batch_size": 32,
    },
}


class SQLiteCache:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=60)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS completions ("
            "  cache_key TEXT PRIMARY KEY,"
            "  model_id TEXT NOT NULL,"
            "  response_json TEXT NOT NULL,"
            "  created_at INTEGER NOT NULL"
            ")"
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(model_id: str, messages: list[dict[str, Any]], max_new: int) -> str:
        payload = json.dumps({"m": model_id, "msgs": messages, "mx": max_new}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT response_json FROM completions WHERE cache_key = ?", (key,)).fetchone()
            if row is not None:
                self.hits += 1
                return json.loads(row[0])
            self.misses += 1
            return None

    def put(self, key: str, model_id: str, resp: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO completions (cache_key, model_id, response_json, created_at) VALUES (?, ?, ?, ?)",
                (key, model_id, json.dumps(resp, ensure_ascii=False), int(time.time())),
            )
            self._conn.commit()


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _split_thinking(text: str) -> tuple[str, str]:
    if "</think>" in text:
        head, tail = text.split("</think>", 1)
        head = head.replace("<think>", "").strip()
        tail = tail.strip()
        if tail:
            return head, tail
        return head, head
    return "", text.strip()


@dataclass
class _GenItem:
    prompt: str
    max_new_tokens: int
    event: threading.Event
    result: dict[str, Any] | None = None
    error: Exception | None = None


class SingleModelBatchEngine:
    """Dedicated high-throughput GPU micro-batching engine for one active baseline model."""

    def __init__(self, route_id: str, repo_id: str, enable_thinking: bool | None, batch_size: int, batch_wait_ms: int = 80):
        self.route_id = route_id
        self.repo_id = repo_id
        self.enable_thinking = enable_thinking
        self.batch_size = batch_size
        self.batch_wait_ms = batch_wait_ms
        self.completed = 0
        self._q: queue.Queue[_GenItem | None] = queue.Queue()
        self._stop = threading.Event()

        print(f"[alpine-srv] Loading {route_id} ({repo_id}, enable_thinking={enable_thinking}, bsz={batch_size})...", flush=True)
        t0 = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        self.model.eval()
        vram = torch.cuda.memory_allocated() / (1024**3)
        print(f"[alpine-srv] Loaded {route_id} in {time.perf_counter()-t0:.1f}s | VRAM={vram:.2f} GB", flush=True)

        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def build_prompt(self, messages: list[dict[str, Any]]) -> str:
        clean_msgs = [{"role": m.get("role", "user"), "content": _flatten_content(m.get("content"))} for m in messages]
        # ChemDFM-v1.5-8B uses standard Llama-3 chat template; Qwen3.5 supports enable_thinking kwarg
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if self.enable_thinking is not None:
            kwargs["enable_thinking"] = self.enable_thinking
        return self.tok.apply_chat_template(clean_msgs, **kwargs)

    def generate(self, messages: list[dict[str, Any]], max_new_tokens: int) -> dict[str, Any]:
        prompt = self.build_prompt(messages)
        item = _GenItem(prompt=prompt, max_new_tokens=max_new_tokens, event=threading.Event())
        self._q.put(item)
        item.event.wait()
        if item.error is not None:
            raise item.error
        assert item.result is not None
        return item.result

    def shutdown(self) -> None:
        self._stop.set()
        self._q.put(None)
        self._worker.join(timeout=10)
        del self.model
        torch.cuda.empty_cache()

    def _loop(self) -> None:
        while not self._stop.is_set():
            first = self._q.get()
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + (self.batch_wait_ms / 1000.0)
            while len(batch) < self.batch_size:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    nxt = self._q.get(timeout=rem)
                    if nxt is None:
                        self._stop.set()
                        break
                    batch.append(nxt)
                except queue.Empty:
                    break
            try:
                self._run_batch(batch)
            except Exception as exc:
                for it in batch:
                    it.error = exc
                    it.event.set()

    @torch.inference_mode()
    def _run_batch(self, batch: list[_GenItem]) -> None:
        prompts = [it.prompt for it in batch]
        max_new = max(it.max_new_tokens for it in batch)
        enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=6144)
        enc = {k: v.to("cuda", non_blocking=True) for k, v in enc.items()}
        in_len = int(enc["input_ids"].shape[1])

        out_ids = self.model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.tok.eos_token_id,
        )
        gen_only = out_ids[:, in_len:]
        pad_id = self.tok.pad_token_id
        eos_ids = self.tok.eos_token_id
        eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple, set)) else ({eos_ids} if eos_ids is not None else set())

        for idx, it in enumerate(batch):
            seq = gen_only[idx].tolist()
            trimmed = []
            for tid in seq:
                if tid in eos_set:
                    break
                if pad_id is not None and tid == pad_id:
                    continue
                trimmed.append(tid)
            raw_text = self.tok.decode(trimmed, skip_special_tokens=True)
            reasoning, content = _split_thinking(raw_text)
            p_toks = int(enc["attention_mask"][idx].sum().item())
            c_toks = len(trimmed)
            self.completed += 1
            it.result = {
                "content": content,
                "reasoning_content": reasoning,
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "finish_reason": "length" if c_toks >= max_new else "stop",
            }
            it.event.set()


def run_server_mode(args: argparse.Namespace) -> None:
    spec = BASELINE_SPECS[args.route]
    bsz = args.batch_size or spec["batch_size"]
    cache = SQLiteCache(args.cache_db)
    engine = SingleModelBatchEngine(
        route_id=args.route,
        repo_id=spec["repo_id"],
        enable_thinking=spec["enable_thinking"],
        batch_size=bsz,
        batch_wait_ms=args.batch_wait_ms,
    )

    app = FastAPI(title=f"Alpine Baseline Server ({args.route})")
    boot_ts = int(time.time())

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "route": args.route,
            "repo_id": spec["repo_id"],
            "completed": engine.completed,
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
            "vram_gb": round(torch.cuda.memory_allocated() / (1024**3), 2),
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": args.route, "object": "model", "created": boot_ts, "owned_by": "baseline"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict[str, Any]) -> dict[str, Any]:
        req_model = str(body.get("model", "")).strip()
        if req_model.startswith("local/"):
            req_model = req_model[len("local/") :]
        if req_model != args.route:
            raise HTTPException(status_code=404, detail=f"Unknown route {req_model}; serving {args.route}")
        messages = body.get("messages") or []
        req_max = body.get("max_completion_tokens") or body.get("max_tokens")
        max_new = min(int(req_max), 2048) if req_max is not None else 1536
        c_key = cache.make_key(req_model, messages, max_new)
        hit = cache.get(c_key)
        if hit is not None:
            return hit
        res = engine.generate(messages, max_new)
        msg_obj: dict[str, Any] = {"role": "assistant", "content": res["content"]}
        if res["reasoning_content"]:
            msg_obj["reasoning_content"] = res["reasoning_content"]
        resp_obj = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req_model,
            "choices": [{"index": 0, "message": msg_obj, "finish_reason": res["finish_reason"]}],
            "usage": {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
            },
        }
        cache.put(c_key, req_model, resp_obj)
        return resp_obj

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def wait_http(url: str, timeout_s: int = 300) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            with urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            last = exc
        time.sleep(2)
    raise RuntimeError(f"Timeout waiting for {url}: {last}")


def run_eval_suite(args: argparse.Namespace) -> None:
    import screamingface as sf

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_data: Path = args.sf_data_dir
    sf_data.mkdir(parents=True, exist_ok=True)
    cache_db = out_dir / "baselines_cache.sqlite3"
    summary_path = out_dir / "summary_baselines.json"

    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {
            "benchmark": BENCHMARK_ID,
            "mode": "full" if args.limit is None else f"limit_{args.limit}",
            "shards": args.shards,
            "results": {},
            "url4_recipes": {},
        }
    )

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

    for route in args.routes:
        if args.skip_done and route in summary["results"]:
            print(f"[alpine-eval] Skipping already completed {route} (score={summary['results'][route]['score']:.4f})", flush=True)
            continue

        print(f"\n[alpine-eval] === Starting baseline route: {route} ({BASELINE_SPECS[route]['repo_id']}) ===", flush=True)
        srv_log = (out_dir / f"server_{route}.log").open("w", encoding="utf-8")
        srv_proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "serve",
                "--route",
                route,
                "--host",
                "127.0.0.1",
                "--port",
                str(args.port),
                "--cache-db",
                str(cache_db),
                *(["--batch-size", str(args.batch_size)] if args.batch_size else []),
            ],
            stdout=srv_log,
            stderr=subprocess.STDOUT,
        )
        try:
            h = wait_http(f"http://127.0.0.1:{args.port}/health", timeout_s=900)
            print(f"[alpine-eval] Server READY: {h}", flush=True)

            # Restart ScreamingFace engine cleanly so it discovers the newly served route
            subprocess.run(f"{sf_bin} --data-dir {sf_data} down || true", shell=True, env=sf_env, check=False)
            time.sleep(2)
            subprocess.run(
                f"{sf_bin} --data-dir {sf_data} up --gateway-port {gw_port} --scoreboard-port {sb_port} --engine-port {eng_port}",
                shell=True,
                env=sf_env,
                check=True,
            )
            subprocess.run(f"{sf_bin} --data-dir {sf_data} prepare {BENCHMARK_ID}", shell=True, env=sf_env, check=True)

            sf.configure(engine_url=f"http://127.0.0.1:{eng_port}", scoreboard_url=f"http://127.0.0.1:{sb_port}")
            bm = sf.benchmarks.get(BENCHMARK_ID)
            total_cases = args.limit if args.limit else int(bm.case_count)
            summary["revision"] = bm.revision
            summary["benchmark_case_count"] = int(bm.case_count)

            recipe = sf.Model(f"local/{route}", name=route, prompt=BASELINE_SOLVER_PROMPT)

            t0 = time.perf_counter()
            c_start = args.case_start if args.case_start is not None else 1
            c_end = args.case_end if args.case_end is not None else total_cases
            if args.shards > 1 and (c_end - c_start + 1) >= args.shards * 2:
                all_ids = list(range(c_start, c_end + 1))
                shards = [all_ids[i :: args.shards] for i in range(args.shards)]
                print(f"[alpine-eval] Warming cases {c_start}..{c_end} ({len(all_ids)} cases) across {args.shards} parallel shards...", flush=True)
                with ThreadPoolExecutor(max_workers=args.shards) as pool:
                    list(
                        pool.map(
                            lambda s: sf.evaluate(recipe, benchmark=BENCHMARK_ID, cases=s, use_cache=True, progress=False),
                            shards,
                        )
                    )
            if args.warm_only:
                print(f"[alpine-eval] Warm-only complete for {route} ({c_start}..{c_end}) in {time.perf_counter()-t0:.1f}s", flush=True)
                continue

            print(f"[alpine-eval] Running chunked canonical replay for {route} ({total_cases} cases)...", flush=True)
            chunk_sz = 250
            all_cases: list[dict[str, Any]] = []
            url4_str = ""
            for start_id in range(1, total_cases + 1, chunk_sz):
                end_id = min(total_cases, start_id + chunk_sz - 1)
                rep = sf.evaluate(recipe, benchmark=BENCHMARK_ID, cases=list(range(start_id, end_id + 1)), use_cache=True, progress=False)
                cres = rep.candidates[0]
                if not url4_str:
                    url4_str = str(cres.url4)
                for c in cres.cases:
                    out_txt = str(c.output or "")
                    sc = float(c.grade.score) if (c.grade is not None and c.grade.score is not None) else 0.0
                    all_cases.append(
                        {
                            "case_id": int(c.case_id),
                            "status": str(c.status),
                            "score": sc,
                            "has_answer_tag": bool(ANSWER_TAG_RE.search(out_txt)),
                            "failed": c.status == "failed" or bool(c.failures),
                            "failures": [fl.to_dict() if hasattr(fl, "to_dict") else str(fl) for fl in (c.failures or [])],
                            "output_preview": out_txt[-300:],
                        }
                    )
            elapsed = time.perf_counter() - t0
            all_cases.sort(key=lambda r: r["case_id"])
            summary["url4_recipes"][route] = url4_str

            cases_fp = out_dir / f"cases_full_{route}.jsonl"
            n_ans = sum(1 for r in all_cases if r["has_answer_tag"])
            n_fail = sum(1 for r in all_cases if r["failed"])
            n_pass = sum(1 for r in all_cases if r["score"] >= 0.999999)
            mean_score = sum(r["score"] for r in all_cases) / max(1, len(all_cases))
            with cases_fp.open("w", encoding="utf-8") as cf:
                for r in all_cases:
                    cf.write(json.dumps(r, ensure_ascii=False) + "\n")

            summary["results"][route] = {
                "repo_id": BASELINE_SPECS[route]["repo_id"],
                "enable_thinking": BASELINE_SPECS[route]["enable_thinking"],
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
                f"[alpine-eval] <<< {route}: score={mean_score:.4f} ({n_pass}/{len(all_cases)}) "
                f"| [ANSWER]={n_ans/len(all_cases)*100:.2f}% | failed={n_fail} | time={elapsed:.1f}s",
                flush=True,
            )
        finally:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
            srv_log.close()

    print("\n[alpine-eval] ALL REQUESTED BASELINES COMPLETE!", flush=True)
    print(json.dumps({k: v["score"] for k, v in summary["results"].items()}, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Alpine matched 2,785-case ScreamingFace baseline runner.")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("serve")
    ps.add_argument("--route", required=True, choices=list(BASELINE_SPECS.keys()))
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=1234)
    ps.add_argument("--batch-size", type=int, default=None)
    ps.add_argument("--batch-wait-ms", type=int, default=80)
    ps.add_argument("--cache-db", type=Path, required=True)

    pe = sub.add_parser("eval")
    pe.add_argument(
        "--routes",
        nargs="+",
        default=["qwen3.5-9b-nothink", "qwen3.5-9b-think", "qwen3.5-4b-nothink", "qwen3.5-4b-think", "chemdfm-v1.5-8b"],
        choices=list(BASELINE_SPECS.keys()),
    )
    pe.add_argument("--out-dir", type=Path, required=True)
    pe.add_argument("--sf-data-dir", type=Path, required=True)
    pe.add_argument("--shards", type=int, default=24)
    pe.add_argument("--port", type=int, default=1234)
    pe.add_argument("--sf-port-offset", type=int, default=0)
    pe.add_argument("--batch-size", type=int, default=None)
    pe.add_argument("--limit", type=int, default=None)
    pe.add_argument("--case-start", type=int, default=None)
    pe.add_argument("--case-end", type=int, default=None)
    pe.add_argument("--warm-only", action="store_true")
    pe.add_argument("--skip-done", action="store_true")

    args = p.parse_args()
    if args.cmd == "serve":
        run_server_mode(args)
    else:
        run_eval_suite(args)


if __name__ == "__main__":
    main()
