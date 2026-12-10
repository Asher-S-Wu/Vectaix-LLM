"""High-Throughput Async vLLM Multimodal & Text Benchmark Evaluator for Vectaix C1 Ultra.

Connects to a local OpenAI-compatible vLLM server (Qwen4-35B-A3B or Vectaix C1 Ultra)
at 16-32 concurrent requests to benchmark:
  1. ChemVision-120 (held-out zero-overlap 6-panel chemistry visual benchmark)
  2. Full MMLU-Pro Chemistry (1,132 OOD items)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

SUB_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")


def normalize_chem(text: str) -> str:
    return re.sub(r"[*_`\\${}]", "", text.translate(SUB_MAP))


def grade_mm_item(content: str, verify_spec: dict[str, Any], gt: dict[str, Any]) -> tuple[bool, str]:
    if not content or len(content.strip()) < 10:
        return False, "empty"
    norm = normalize_chem(content)
    norm_compact = re.sub(r"\s+", "", norm)

    if "must_match_formula" in verify_spec:
        f = verify_spec["must_match_formula"]
        if f not in norm_compact:
            return False, f"formula_miss({f})"

    if "must_match_chiral" in verify_spec:
        ch = verify_spec["must_match_chiral"]
        pat = re.search(
            rf"(?:\({ch}\)|\b{ch}-configuration|\b{ch}\s+configuration|构型[为是：:\s]*\(?{ch}\)?|\b{ch}\b\s*(?:enantiomer|isomer|stereocenter|center))",
            norm,
            re.I,
        )
        if not pat:
            return False, f"chiral_miss({ch})"

    if "num_targets" in verify_spec:
        nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", norm)]
        for targ in verify_spec["num_targets"]:
            val, tol = float(targ["val"]), float(targ["tol"])
            if not any(abs(x - val) <= tol or abs(abs(x) - abs(val)) <= tol for x in nums):
                return False, f"num_miss({val})"

    if "mw_tol" in verify_spec:
        val, tol = float(verify_spec["mw_tol"][0]), float(verify_spec["mw_tol"][1])
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", norm)]
        if not any(abs(x - val) <= tol for x in nums):
            return False, f"mw_miss({val})"

    if "unpaired" in verify_spec:
        if str(int(verify_spec["unpaired"])) not in norm:
            return False, "unpaired_miss"

    if "must_contain_any" in verify_spec:
        low = norm.lower()
        name_main = str(gt.get("name", "")).lower().split("(")[0].strip()
        cands = [str(c).lower() for c in verify_spec["must_contain_any"]] + ([name_main] if name_main else [])
        if not any(c and (c in low or c in content) for c in cands):
            if not (gt.get("formula") and gt["formula"] in norm_compact):
                return False, f"name_miss({cands[0]})"

    return True, "correct"


def split_think(text: str) -> tuple[str, str]:
    m = re.search(r"<think>(.*?)</think>(.*)", text, re.S)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    if "</think>" in text:
        a, b = text.split("</think>", 1)
        return a.strip(), b.strip()
    return "", text.strip()


async def query_vllm(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    effort: str = "high",
    max_tokens: int = 2048,
) -> tuple[str, str, int]:
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": effort, "preserve_thinking": True},
    }
    r = await client.post(f"{base_url}/chat/completions", json=payload, timeout=240.0)
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    rc = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    ans = (msg.get("content") or "").strip()
    if not rc and "</think>" in ans:
        rc, ans = split_think(ans)
    toks = int(data.get("usage", {}).get("completion_tokens", 0))
    return rc, ans, toks


async def run_chemvision(
    base_url: str,
    model_name: str,
    test_jsonl: Path,
    img_root: Path,
    out_json: Path,
    effort: str = "high",
    concurrency: int = 12,
    max_tokens: int = 3072,
) -> dict[str, Any]:
    items = [json.loads(l) for l in test_jsonl.open("r", encoding="utf-8") if l.strip()]
    sem = asyncio.Semaphore(concurrency)
    results: list[dict[str, Any]] = [None] * len(items)  # type: ignore
    t0 = time.time()

    done = 0
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency + 4)) as client:
        async def one(i: int, it: dict[str, Any]) -> None:
            nonlocal done
            b64 = base64.b64encode((img_root / it["image_relpath"]).read_bytes()).decode("ascii")
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": it["question"]},
                    ],
                }
            ]
            async with sem:
                try:
                    think, ans, n_tok = await query_vllm(client, base_url, model_name, msgs, effort=effort, max_tokens=max_tokens)
                    ok, reason = grade_mm_item(ans or think, it["verify_spec"], it["ground_truth"])
                except Exception as e:
                    think, ans, n_tok, ok, reason = "", "", 0, False, f"err:{str(e)[:60]}"
            results[i] = {
                "item_id": it["item_id"],
                "panel": it["panel"],
                "lang": it["lang"],
                "ok": ok,
                "reason": reason,
                "gen_tokens": n_tok,
                "answer_preview": (ans or think)[:350],
            }
            done += 1
            if done % 20 == 0 or done == len(items):
                acc_now = sum(1 for r in results if r and r["ok"]) / done
                print(f"[ChemVision {done}/{len(items)}] acc={acc_now:.3f} t={time.time()-t0:.1f}s", flush=True)

        await asyncio.gather(*(one(i, it) for i, it in enumerate(items)))

    by_panel: dict[str, list[int]] = {}
    for r in results:
        by_panel.setdefault(r["panel"], []).append(int(r["ok"]))
    summary = {
        "benchmark": "ChemVision-120",
        "model": model_name,
        "n": len(results),
        "accuracy": round(sum(r["ok"] for r in results) / max(1, len(results)), 4),
        "mean_gen_tokens": round(sum(r["gen_tokens"] for r in results) / max(1, len(results)), 1),
        "by_panel": {p: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for p, v in sorted(by_panel.items())},
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"summary": summary, "cases": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("VLLM_CHEMVISION_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


async def run_mmlu_pro(
    base_url: str,
    model_name: str,
    out_json: Path,
    effort: str = "high",
    concurrency: int = 24,
    max_tokens: int = 3072,
) -> dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    chem = [row for row in ds if row.get("category") == "chemistry"]
    letters = "ABCDEFGHIJ"
    sem = asyncio.Semaphore(concurrency)
    results: list[dict[str, Any]] = [None] * len(chem)  # type: ignore
    t0 = time.time()
    done = 0

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency + 8)) as client:
        async def one(i: int, row: dict[str, Any]) -> None:
            nonlocal done
            opts = "\n".join(f"({letters[j]}) {opt}" for j, opt in enumerate(row["options"]))
            q = (
                "Solve the following chemistry problem carefully. End your response with `Answer: (X)` where X is the single correct option letter.\n\n"
                f"Question: {row['question']}\n\nOptions:\n{opts}"
            )
            async with sem:
                try:
                    think, ans, n_tok = await query_vllm(client, base_url, model_name, [{"role": "user", "content": q}], effort=effort, max_tokens=max_tokens)
                except Exception:
                    think, ans, n_tok = "", "", 0
            full = ans if ans else think
            m = re.findall(r"(?:Answer|答案)\s*[:：]?\s*\(?([A-J])\)?", full, re.I)
            pred = m[-1].upper() if m else (re.findall(r"\b([A-J])\b", full[-80:])[-1].upper() if re.findall(r"\b([A-J])\b", full[-80:]) else "")
            gold = str(row["answer"]).strip().upper()
            results[i] = {"idx": i, "gold": gold, "pred": pred, "ok": pred == gold, "gen_tokens": n_tok}
            done += 1
            if done % 100 == 0 or done == len(chem):
                acc_now = sum(1 for r in results if r and r["ok"]) / done
                print(f"[MMLU-Pro {done}/{len(chem)}] acc={acc_now:.3f} t={time.time()-t0:.1f}s", flush=True)

        await asyncio.gather(*(one(i, row) for i, row in enumerate(chem)))

    summary = {
        "benchmark": "MMLU-Pro Chemistry (Full 1,132)",
        "model": model_name,
        "n": len(results),
        "accuracy": round(sum(r["ok"] for r in results) / max(1, len(results)), 4),
        "mean_gen_tokens": round(sum(r["gen_tokens"] for r in results) / max(1, len(results)), 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"summary": summary, "cases": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("VLLM_MMLU_PRO_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--test-jsonl", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--concurrency-mm", type=int, default=12)
    ap.add_argument("--concurrency-text", type=int, default=24)
    ap.add_argument("--skip-chemvision", action="store_true")
    ap.add_argument("--skip-mmlu", action="store_true")
    args = ap.parse_args()

    async def go():
        if not args.skip_chemvision:
            await run_chemvision(args.base_url, args.model, args.test_jsonl, args.img_root, args.out_dir / "chemvision_120.json", args.effort, args.concurrency_mm, args.max_tokens)
        if not args.skip_mmlu:
            await run_mmlu_pro(args.base_url, args.model, args.out_dir / "mmlu_pro_chem_1132.json", args.effort, args.concurrency_text, args.max_tokens)

    asyncio.run(go())
