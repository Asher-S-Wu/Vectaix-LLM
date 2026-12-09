"""OpenAI-compatible multi-model local inference server for Vectaix C1 + OpenMined ScreamingFace.

Serves all 4 Vectaix C1 BF16 models on ANY Colab CUDA GPU (Blackwell G4 95 GB, H100 80 GB,
A100 40/80 GB, or L4 24 GB):
  - vectaix-c1-pro       (8.95B Qwen3.5 Hybrid Thinking chemistry solver, ~18.0 GB BF16)
  - vectaix-c1           (4.21B Qwen3.5 Hybrid Thinking chemistry solver, ~8.4 GB BF16)
  - vectaix-c1-lite      (0.75B Qwen3.5 Hybrid Thinking chemistry solver, ~1.5 GB BF16)
  - vectaix-c1-decision  (4.21B calibrated bilingual chemistry verifier, ~8.4 GB BF16, T* from progress.json)

VRAM residency policy (automatic based on GPU total memory):
  - >= 55 GB VRAM (G4 / H100 / A100-80GB): all 4 models resident on GPU simultaneously.
  - <  55 GB VRAM (A100-40GB / L4-24GB): all models stay resident in host RAM (fast PCIe swap),
    and an LRU GPU residency manager keeps only active model(s) within the VRAM budget on CUDA,
    eliminating OOM while preserving fast dynamic micro-batching.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
import queue
import sqlite3
import sys
import threading
import time
import uuid
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from c1.config import format_decision_prompt
from c1.train_decision import resolve_verdict_token_ids, score_candidates_fast

DEFAULT_MODELS = (
    "vectaix-c1-pro",
    "vectaix-c1",
    "vectaix-c1-lite",
    "vectaix-c1-decision",
)

MODEL_EST_VRAM_GB = {
    "vectaix-c1-pro": 18.2,
    "vectaix-c1": 8.6,
    "vectaix-c1-lite": 1.6,
    "vectaix-c1-decision": 8.6,
}

# Virtual OpenAI route aliases sharing the exact same loaded weights (zero extra VRAM)
# so ScreamingFace's local provider (which exposes no model-level parameter overrides) can
# invoke independent stochastic Fusion panel members with deterministic per-route caching.
ROUTE_ALIASES: dict[str, dict[str, Any]] = {
    "vectaix-c1-pro-t06-s1": {"base": "vectaix-c1-pro", "temperature": 0.6, "top_p": 0.95, "seed": 1},
    "vectaix-c1-pro-t06-s2": {"base": "vectaix-c1-pro", "temperature": 0.6, "top_p": 0.95, "seed": 2},
    "vectaix-c1-pro-t06-s3": {"base": "vectaix-c1-pro", "temperature": 0.6, "top_p": 0.95, "seed": 3},
    "vectaix-c1-t06-s1": {"base": "vectaix-c1", "temperature": 0.6, "top_p": 0.95, "seed": 1},
    "vectaix-c1-t06-s2": {"base": "vectaix-c1", "temperature": 0.6, "top_p": 0.95, "seed": 2},
}


def format_chatml_thinking(messages: list[dict[str, Any]], thinking: bool = True) -> str:
    """Format OpenAI chat messages into Qwen3.5 native Hybrid Thinking ChatML."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip()
        raw_content = msg.get("content", "")
        if isinstance(raw_content, list):
            text_chunks = [
                str(block.get("text", ""))
                for block in raw_content
                if isinstance(block, dict) and block.get("type") in ("text", "input_text")
            ]
            content = "\n".join(text_chunks)
        else:
            content = str(raw_content)
        parts.append(f"<|im_start|>{role}\n{content.strip()}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    if thinking:
        parts.append("<think>\n")
    else:
        parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


def split_thinking_output(raw_text: str) -> tuple[str, str]:
    """Split Qwen3.5 thinking completion into (reasoning_content, visible_answer)."""
    text = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    marker = "</think>"
    idx = text.rfind(marker)
    if idx != -1:
        reasoning = text[:idx].removeprefix("<think>").strip()
        visible = text[idx + len(marker) :].strip()
        return reasoning, visible
    return "", text


def parse_sf_judge_request(messages: list[dict[str, Any]]) -> tuple[str, str, list[tuple[str, str]]] | None:
    """Detect ScreamingFace judge-template@2 (scores) or judge-template@1 (label) payload."""
    sys_texts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
    if not sys_texts:
        return None
    sys_prompt = sys_texts[0]
    first_line = sys_prompt.splitlines()[0].strip() if sys_prompt else ""
    if first_line.startswith("judge-template@2"):
        mode = "scores"
    elif first_line.startswith("judge-template@1"):
        mode = "label"
    else:
        return None

    user_texts = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
    if not user_texts:
        raise ValueError("ScreamingFace judge call missing user JSON message")
    payload = json.loads(user_texts[-1])
    if not isinstance(payload, dict):
        raise ValueError("ScreamingFace judge user payload must be a JSON object")

    raw_input = payload.get("input", "")
    question = raw_input if isinstance(raw_input, str) else json.dumps(raw_input, ensure_ascii=False)

    candidates: list[tuple[str, str]] = []
    if "outputs" in payload and isinstance(payload["outputs"], dict):
        for member_id, answer in payload["outputs"].items():
            candidates.append((str(member_id), str(answer)))
    elif "panel" in payload:
        panel_raw = payload["panel"]
        panel = json.loads(panel_raw) if isinstance(panel_raw, str) else panel_raw
        if not isinstance(panel, list):
            raise ValueError("ScreamingFace judge 'panel' must be a list")
        for entry in panel:
            if isinstance(entry, dict) and "source_name" in entry:
                candidates.append((str(entry["source_name"]), str(entry.get("result", ""))))
    else:
        raise ValueError("ScreamingFace judge payload must contain 'outputs' or 'panel'")

    if not candidates:
        raise ValueError("ScreamingFace judge payload contains zero candidates")
    return mode, question, candidates


class ModelResidencyManager:
    """Manages GPU vs host-RAM residency across the 4 Vectaix C1 models under CUDA_LOCK."""

    def __init__(
        self,
        models: dict[str, AutoModelForCausalLM],
        total_vram_gb: float,
        pinned_cuda_models: set[str] | None = None,
        est_vram_gb: dict[str, float] | None = None,
    ) -> None:
        self.models = models
        self.total_vram_gb = total_vram_gb
        self.pinned_cuda_models = pinned_cuda_models or set()
        self.est_vram_gb = est_vram_gb or dict(MODEL_EST_VRAM_GB)
        self.keep_all_on_gpu = total_vram_gb >= 55.0
        # Leave generous headroom for KV cache + activations
        if total_vram_gb >= 35.0:
            self.vram_budget_gb = total_vram_gb - 6.0
        elif total_vram_gb >= 20.0:
            self.vram_budget_gb = total_vram_gb - 4.2
        else:
            self.vram_budget_gb = total_vram_gb - 2.0
        self._gpu_lru: OrderedDict[str, float] = OrderedDict()
        self.swap_count = 0

        for mid in self.pinned_cuda_models:
            self._gpu_lru[mid] = self.est_vram_gb.get(mid, 6.0)

        if self.keep_all_on_gpu:
            for mid, mdl in models.items():
                if mid not in self._gpu_lru:
                    mdl.to("cuda")
                    self._gpu_lru[mid] = self.est_vram_gb.get(mid, 10.0)

    def ensure_on_cuda(self, model_id: str) -> AutoModelForCausalLM:
        mdl = self.models[model_id]
        if model_id in self._gpu_lru:
            self._gpu_lru.move_to_end(model_id)
            return mdl

        need_gb = self.est_vram_gb.get(model_id, 10.0)
        evictable = [k for k in self._gpu_lru if k not in self.pinned_cuda_models]
        for evict_id in evictable:
            if sum(self._gpu_lru.values()) + need_gb <= self.vram_budget_gb:
                break
            self._gpu_lru.pop(evict_id)
            self.models[evict_id].to("cpu")
            self.swap_count += 1
        if self.swap_count > 0:
            gc.collect()
            torch.cuda.empty_cache()

        mdl.to("cuda")
        self._gpu_lru[model_id] = need_gb
        return mdl

    @property
    def resident_models(self) -> list[str]:
        return list(self._gpu_lru.keys())


@dataclass
class _GenJob:
    prompt: str
    max_new_tokens: int
    temperature: float
    top_p: float
    seed: int | None
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future
    enqueued_at: float = field(default_factory=time.perf_counter)


class GenerativeModelWorker:
    """Thread-backed dynamic micro-batching worker for one causal LM on CUDA."""

    def __init__(
        self,
        model_id: str,
        residency: ModelResidencyManager,
        tokenizer: AutoTokenizer,
        cuda_lock: threading.Lock,
        max_batch_size: int = 12,
        batch_wait_ms: int = 45,
        max_input_tokens: int = 4096,
    ) -> None:
        self.model_id = model_id
        self.residency = residency
        self.tokenizer = tokenizer
        self.cuda_lock = cuda_lock
        self.max_batch_size = max_batch_size
        self.batch_wait_s = batch_wait_ms / 1000.0
        self.max_input_tokens = max_input_tokens

        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            eos = self.tokenizer.eos_token_id
            self.tokenizer.pad_token_id = eos if eos is not None else self.tokenizer.convert_tokens_to_ids("<|endoftext|>")

        eos_ids: list[int] = []
        for tok in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
        if isinstance(self.tokenizer.eos_token_id, int) and self.tokenizer.eos_token_id not in eos_ids:
            eos_ids.append(self.tokenizer.eos_token_id)
        self.eos_token_ids = eos_ids

        self._q: queue.Queue[_GenJob | None] = queue.Queue()
        self.completed_requests = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._thread = threading.Thread(target=self._run_loop, name=f"worker-{model_id}", daemon=True)
        self._thread.start()

    def submit(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int | None,
    ) -> asyncio.Future:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._q.put(_GenJob(prompt, max_new_tokens, temperature, top_p, seed, loop, fut))
        return fut

    def _run_loop(self) -> None:
        while True:
            first = self._q.get()
            if first is None:
                return
            batch: list[_GenJob] = [first]
            deadline = time.perf_counter() + self.batch_wait_s
            while len(batch) < self.max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    nxt = self._q.get(timeout=remaining)
                except queue.Empty:
                    break
                if nxt is None:
                    self._process_batch(batch)
                    return
                batch.append(nxt)
            self._process_batch(batch)

    def _process_batch(self, batch: list[_GenJob]) -> None:
        groups: dict[tuple[bool, float, float], list[_GenJob]] = defaultdict(list)
        for job in batch:
            do_sample = job.temperature > 1e-4
            key = (do_sample, round(job.temperature, 3) if do_sample else 0.0, round(job.top_p, 3) if do_sample else 1.0)
            groups[key].append(job)

        for (do_sample, temp, top_p), jobs in groups.items():
            try:
                results = self._generate_group(jobs, do_sample=do_sample, temperature=temp, top_p=top_p)
                for job, res in zip(jobs, results):
                    job.loop.call_soon_threadsafe(job.future.set_result, res)
            except Exception as exc:
                for job in jobs:
                    if not job.future.done():
                        job.loop.call_soon_threadsafe(job.future.set_exception, exc)

    @torch.inference_mode()
    def _generate_group(
        self,
        jobs: list[_GenJob],
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> list[dict[str, Any]]:
        prompts = [j.prompt for j in jobs]
        max_new = max(j.max_new_tokens for j in jobs)
        self.tokenizer.padding_side = "left"
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_input_tokens,
            add_special_tokens=False,
        )
        prompt_lens = enc["attention_mask"].sum(dim=1).tolist()
        padded_len = int(enc["input_ids"].size(1))

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.eos_token_ids,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with self.cuda_lock:
            model = self.residency.ensure_on_cuda(self.model_id)
            input_ids = enc["input_ids"].to("cuda", non_blocking=True)
            attention_mask = enc["attention_mask"].to("cuda", non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype):
                out_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **gen_kwargs,
                )
            gen_only = out_ids[:, padded_len:].detach().cpu()
            del input_ids, attention_mask, out_ids

        eos_set = set(self.eos_token_ids)
        pad_id = self.tokenizer.pad_token_id
        outputs: list[dict[str, Any]] = []
        for idx, job in enumerate(jobs):
            seq = gen_only[idx].tolist()
            trimmed: list[int] = []
            hit_eos = False
            for tid in seq:
                if tid in eos_set or tid == pad_id:
                    hit_eos = True
                    break
                trimmed.append(tid)
            raw_text = self.tokenizer.decode(trimmed, skip_special_tokens=False)
            reasoning, visible = split_thinking_output(raw_text)
            p_toks = int(prompt_lens[idx])
            c_toks = len(trimmed)
            self.completed_requests += 1
            self.total_prompt_tokens += p_toks
            self.total_completion_tokens += c_toks
            outputs.append(
                {
                    "content": visible,
                    "reasoning_content": reasoning,
                    "finish_reason": "stop" if hit_eos else "length",
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                }
            )
        return outputs


class DecisionJudgeEngine:
    """Calibrated single-forward-pass verifier backend for vectaix-c1-decision."""

    def __init__(
        self,
        residency: ModelResidencyManager,
        tokenizer: AutoTokenizer,
        temperature: float,
        cuda_lock: threading.Lock,
    ) -> None:
        self.residency = residency
        self.tokenizer = tokenizer
        self.temperature = float(temperature)
        self.cuda_lock = cuda_lock
        self.verdict_token_ids = resolve_verdict_token_ids(tokenizer)
        self.completed_judge_calls = 0
        self.completed_candidate_scores = 0

    def score_judge_candidates(self, question: str, candidates: list[tuple[str, str]]) -> dict[str, Any]:
        items = [(question, cand_text) for _, cand_text in candidates]
        with self.cuda_lock:
            model = self.residency.ensure_on_cuda("vectaix-c1-decision")
            _, probs = score_candidates_fast(
                model,
                self.tokenizer,
                items,
                self.verdict_token_ids,
                batch_size=8,
                max_length=1536,
                temperature=self.temperature,
            )
        scores = {
            member_id: round(float(probs[i, 0]), 6)
            for i, (member_id, _) in enumerate(candidates)
        }
        p_tokens = sum(
            len(self.tokenizer.encode(format_decision_prompt(q, c, thinking=False), add_special_tokens=False))
            for q, c in items
        )
        self.completed_judge_calls += 1
        self.completed_candidate_scores += len(candidates)
        return {
            "scores": scores,
            "prompt_tokens": p_tokens,
        }


class SQLiteResponseCache:
    """Thread-safe exact-key SQLite completion cache with optional periodic Drive backup."""

    def __init__(self, db_path: Path | None, backup_path: Path | None = None, backup_interval_s: int = 180) -> None:
        self.db_path = db_path
        self.backup_path = backup_path
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            # Resume seamlessly from Drive backup if local DB does not exist yet
            if not db_path.is_file() and backup_path is not None and backup_path.is_file():
                import shutil

                shutil.copy2(backup_path, db_path)
                print(f"[sf-server] Restored SQLite cache from {backup_path}", flush=True)
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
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
            if backup_path is not None:
                self._start_backup_thread(backup_interval_s)

    def _start_backup_thread(self, interval_s: int) -> None:
        def _loop() -> None:
            assert self.db_path is not None and self.backup_path is not None
            while True:
                time.sleep(interval_s)
                try:
                    self.backup_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = self.backup_path.with_suffix(".sqlite3.tmp")
                    with sqlite3.connect(str(self.db_path), timeout=30) as src, sqlite3.connect(str(tmp)) as dst:
                        src.backup(dst)
                    tmp.replace(self.backup_path)
                except Exception as exc:
                    print(f"[sf-server] periodic cache backup note: {exc}", flush=True)

        threading.Thread(target=_loop, name="cache-backup", daemon=True).start()

    @staticmethod
    def make_key(model_id: str, messages: list[dict[str, Any]], max_new: int, temp: float, top_p: float) -> str:
        payload = json.dumps(
            {"m": model_id, "msgs": messages, "max": max_new, "t": round(temp, 4), "p": round(top_p, 4)},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        if self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute("SELECT response_json FROM completions WHERE cache_key = ?", (key,)).fetchone()
            if row is not None:
                self.hits += 1
                return json.loads(row[0])
            self.misses += 1
            return None

    def put(self, key: str, model_id: str, response: dict[str, Any]) -> None:
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO completions (cache_key, model_id, response_json, created_at) VALUES (?, ?, ?, ?)",
                (key, model_id, json.dumps(response, ensure_ascii=False), int(time.time())),
            )
            self._conn.commit()

    def count(self) -> int:
        if self._conn is None:
            return 0
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM completions").fetchone()
            return int(row[0]) if row else 0


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str
    messages: list[dict[str, Any]]
    temperature: float | None = 0.0
    top_p: float | None = 0.95
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    seed: int | None = None
    stream: bool | None = False


def build_app(
    models_root: Path,
    model_names: list[str],
    max_batch_size: int | None,
    batch_wait_ms: int,
    default_max_tokens: int,
    hard_max_tokens: int,
    cache_db: Path | None = None,
    cache_backup_db: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Vectaix C1 OpenAI Multi-Model Server", version="1.0.0")
    cuda_lock = threading.Lock()
    resp_cache = SQLiteResponseCache(cache_db, backup_path=cache_backup_db)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_4bit = total_vram_gb < 20.0
    quant_targets = {"vectaix-c1-pro", "vectaix-c1", "vectaix-c1-decision"} if use_4bit else set()

    # Adapt batch sizes cleanly to GPU VRAM tier
    if max_batch_size is not None:
        pro_bsz = c1_bsz = lite_bsz = max_batch_size
    elif total_vram_gb >= 70.0:
        pro_bsz, c1_bsz, lite_bsz = 20, 28, 32
    elif total_vram_gb >= 35.0:
        pro_bsz, c1_bsz, lite_bsz = 14, 20, 24
    elif total_vram_gb >= 20.0:
        pro_bsz, c1_bsz, lite_bsz = 4, 8, 12
    else:
        pro_bsz, c1_bsz, lite_bsz = 4, 6, 8

    print(
        f"[sf-server] GPU={gpu_name} ({total_vram_gb:.1f} GB VRAM, dtype={compute_dtype}, nf4_4bit={sorted(quant_targets)}) | "
        f"Loading {len(model_names)} models from {models_root} | "
        f"batch_sizes=(pro:{pro_bsz}, c1:{c1_bsz}, lite:{lite_bsz})",
        flush=True,
    )

    raw_models: dict[str, AutoModelForCausalLM] = {}
    tokenizers: dict[str, AutoTokenizer] = {}
    loaded_meta: dict[str, dict[str, Any]] = {}
    pinned_cuda: set[str] = set()
    est_vram = dict(MODEL_EST_VRAM_GB)
    boot_ts = int(time.time())

    for mid in model_names:
        mdir = models_root / mid
        if not mdir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {mdir}")
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(mdir, local_files_only=True)
        if mid in quant_targets:
            from transformers import BitsAndBytesConfig

            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            mdl = AutoModelForCausalLM.from_pretrained(
                mdir,
                local_files_only=True,
                quantization_config=qcfg,
                device_map={"": 0},
                low_cpu_mem_usage=True,
            )
            pinned_cuda.add(mid)
            est_vram[mid] = 5.6 if mid == "vectaix-c1-pro" else 2.8
        else:
            mdl = AutoModelForCausalLM.from_pretrained(
                mdir,
                local_files_only=True,
                dtype=compute_dtype,
                low_cpu_mem_usage=True,
            )
            if use_4bit:
                mdl.to("cuda")
                pinned_cuda.add(mid)
        mdl.eval()
        raw_models[mid] = mdl
        tokenizers[mid] = tok
        loaded_meta[mid] = {
            "load_s": round(time.perf_counter() - t0, 2),
            "precision": "nf4-4bit" if mid in quant_targets else str(compute_dtype).removeprefix("torch."),
        }
        print(f"[sf-server] Loaded {mid} ({loaded_meta[mid]['precision']}) in {loaded_meta[mid]['load_s']}s", flush=True)

    residency = ModelResidencyManager(
        raw_models,
        total_vram_gb=total_vram_gb,
        pinned_cuda_models=pinned_cuda,
        est_vram_gb=est_vram,
    )
    gen_workers: dict[str, GenerativeModelWorker] = {}
    decision_engine: DecisionJudgeEngine | None = None

    for mid in model_names:
        tok = tokenizers[mid]
        if mid == "vectaix-c1-decision":
            temp_star = 3.4327
            prog_path = models_root / mid / "progress.json"
            if prog_path.is_file():
                prog = json.loads(prog_path.read_text(encoding="utf-8"))
                if isinstance(prog.get("temperature"), (int, float)):
                    temp_star = float(prog["temperature"])
            decision_engine = DecisionJudgeEngine(residency, tok, temperature=temp_star, cuda_lock=cuda_lock)
            gen_workers[mid] = GenerativeModelWorker(
                mid, residency, tok, cuda_lock=cuda_lock, max_batch_size=c1_bsz, batch_wait_ms=batch_wait_ms
            )
            loaded_meta[mid].update({"role": "decision_verifier", "temperature_star": temp_star})
        else:
            bsz = pro_bsz if mid == "vectaix-c1-pro" else (lite_bsz if mid == "vectaix-c1-lite" else c1_bsz)
            gen_workers[mid] = GenerativeModelWorker(
                mid, residency, tok, cuda_lock=cuda_lock, max_batch_size=bsz, batch_wait_ms=batch_wait_ms
            )
            loaded_meta[mid].update({"role": "generator", "max_batch_size": bsz})

    print(
        f"[sf-server] READY | keep_all_on_gpu={residency.keep_all_on_gpu} | "
        f"resident={residency.resident_models} | VRAM={torch.cuda.memory_allocated() / (1024**3):.2f} GB",
        flush=True,
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        stats = {
            mid: {
                "completed_requests": w.completed_requests,
                "prompt_tokens": w.total_prompt_tokens,
                "completion_tokens": w.total_completion_tokens,
            }
            for mid, w in gen_workers.items()
        }
        if decision_engine is not None:
            stats["vectaix-c1-decision"]["judge_calls"] = decision_engine.completed_judge_calls
            stats["vectaix-c1-decision"]["candidate_scores"] = decision_engine.completed_candidate_scores
        return {
            "status": "ok",
            "gpu": gpu_name,
            "vram_total_gb": round(total_vram_gb, 2),
            "vram_allocated_gb": round(torch.cuda.memory_allocated() / (1024**3), 2),
            "keep_all_on_gpu": residency.keep_all_on_gpu,
            "resident_models": residency.resident_models,
            "swap_count": residency.swap_count,
            "cache": {
                "enabled": resp_cache.db_path is not None,
                "entries": resp_cache.count(),
                "hits": resp_cache.hits,
                "misses": resp_cache.misses,
            },
            "models": list(loaded_meta.keys()),
            "meta": loaded_meta,
            "stats": stats,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        exposed = list(loaded_meta.keys())
        for alias_id, spec in ROUTE_ALIASES.items():
            if spec["base"] in loaded_meta:
                exposed.append(alias_id)
        return {
            "object": "list",
            "data": [
                {
                    "id": mid,
                    "object": "model",
                    "created": boot_ts,
                    "owned_by": "vectaix",
                }
                for mid in exposed
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
        req_model_id = req.model.removeprefix("local/")
        alias_cfg = ROUTE_ALIASES.get(req_model_id)
        model_id = alias_cfg["base"] if alias_cfg is not None else req_model_id
        if model_id not in loaded_meta:
            raise HTTPException(status_code=404, detail=f"Unknown model: {req.model}")
        if req.stream:
            raise HTTPException(status_code=400, detail="Streaming is not enabled on this evaluation server")

        if model_id == "vectaix-c1-decision" and decision_engine is not None:
            parsed = parse_sf_judge_request(req.messages)
            if parsed is not None:
                j_key = resp_cache.make_key(req_model_id, req.messages, 0, 0.0, 1.0)
                cached = resp_cache.get(j_key)
                if cached is not None:
                    return cached
                mode, question, candidates = parsed
                loop = asyncio.get_running_loop()
                scored = await loop.run_in_executor(
                    None, decision_engine.score_judge_candidates, question, candidates
                )
                scores: dict[str, float] = scored["scores"]
                if mode == "scores":
                    content = json.dumps(scores, ensure_ascii=False)
                else:
                    content = max(scores.items(), key=lambda kv: kv[1])[0]
                c_toks = len(decision_engine.tokenizer.encode(content, add_special_tokens=False))
                p_toks = int(scored["prompt_tokens"])
                resp_obj = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req_model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "total_tokens": p_toks + c_toks,
                    },
                }
                resp_cache.put(j_key, req_model_id, resp_obj)
                return resp_obj

        worker = gen_workers[model_id]
        req_max = req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens
        max_new = min(int(req_max), hard_max_tokens) if req_max is not None else default_max_tokens
        max_new = max(16, max_new)
        if alias_cfg is not None:
            temp = float(alias_cfg["temperature"])
            top_p = float(alias_cfg["top_p"])
            seed = int(alias_cfg["seed"])
        else:
            temp = 0.0 if req.temperature is None else max(0.0, float(req.temperature))
            top_p = 0.95 if req.top_p is None else min(1.0, max(0.05, float(req.top_p)))
            seed = req.seed

        c_key = resp_cache.make_key(req_model_id, req.messages, max_new, temp, top_p)
        cached = resp_cache.get(c_key)
        if cached is not None:
            return cached

        prompt = format_chatml_thinking(req.messages, thinking=True)
        res = await worker.submit(
            prompt=prompt,
            max_new_tokens=max_new,
            temperature=temp,
            top_p=top_p,
            seed=seed,
        )
        msg_obj: dict[str, Any] = {"role": "assistant", "content": res["content"]}
        if res["reasoning_content"]:
            msg_obj["reasoning_content"] = res["reasoning_content"]
        resp_obj = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": res["finish_reason"],
                }
            ],
            "usage": {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
            },
        }
        resp_cache.put(c_key, req_model_id, resp_obj)
        return resp_obj

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Vectaix C1 OpenAI-compatible multi-model server for ScreamingFace.")
    p.add_argument("--models-root", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=1234)
    p.add_argument("--max-batch-size", type=int, default=None)
    p.add_argument("--batch-wait-ms", type=int, default=80)
    p.add_argument("--default-max-tokens", type=int, default=1536)
    p.add_argument("--hard-max-tokens", type=int, default=2048)
    p.add_argument("--cache-db", type=Path, default=None)
    p.add_argument("--cache-backup-db", type=Path, default=None)
    args = p.parse_args()

    app = build_app(
        models_root=args.models_root,
        model_names=args.models,
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
        default_max_tokens=args.default_max_tokens,
        hard_max_tokens=args.hard_max_tokens,
        cache_db=args.cache_db,
        cache_backup_db=args.cache_backup_db,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
