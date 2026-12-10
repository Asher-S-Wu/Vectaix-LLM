"""OpenMined ScreamingFace-Style Multimodal & Text Fusion Evaluator for Vectaix C1 Ultra.

Runs multi-candidate panel generation and disagreement-triggered Adjudicator synthesis
against a live vLLM-Qwen4 server for:
  1. ChemVision-120 (3-candidate Ultra panel + Multimodal Adjudicator on disagreements)
  2. MMLU-Pro Chemistry (Full 1,132-item 3-candidate Ultra panel Vote + Adjudicator)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
from eval_ultra_vllm import grade_mm_item, split_think


async def query_vllm_sample(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.0,
    top_p: float = 0.95,
    effort: str = "high",
    max_tokens: int = 3072,
    seed: int | None = None,
) -> tuple[str, str, int]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": effort, "preserve_thinking": True},
    }
    if temperature > 0.0:
        payload["top_p"] = top_p
    if seed is not None:
        payload["seed"] = seed
    r = await client.post(f"{base_url}/chat/completions", json=payload, timeout=300.0)
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    rc = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    ans = (msg.get("content") or "").strip()
    if not rc and "</think>" in ans:
        rc, ans = split_think(ans)
    toks = int(data.get("usage", {}).get("completion_tokens", 0))
    return rc, ans, toks


def extract_mcq_letter(text: str) -> str:
    m = re.findall(r"(?:Answer|答案)\s*[:：]?\s*\(?([A-J])\)?", text, re.I)
    if m:
        return m[-1].upper()
    tail = re.findall(r"\b([A-J])\b", text[-100:])
    return tail[-1].upper() if tail else ""


def extract_mm_signature(text: str) -> str:
    """Lightweight canonical signature to detect inter-candidate disagreement on vision tasks."""
    ch = re.findall(r"\(([RS])\)|\b([RS])-configuration|\b([RS])\s+configuration", text, re.I)
    ch_tok = "".join(next(x for x in tup if x).upper() for tup in ch[:2]) if ch else ""
    fm = re.findall(r"\bC\d*H\d+[A-Za-z0-9]*\b", text)
    fm_tok = fm[-1] if fm else ""
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", text[-160:])
    num_tok = nums[-1] if nums else ""
    return f"{ch_tok}|{fm_tok}|{num_tok}"


async def run_chemvision_sf_fusion(
    base_url: str,
    model_name: str,
    test_jsonl: Path,
    img_root: Path,
    solo_json: Path | None,
    out_json: Path,
    effort: str = "high",
    concurrency: int = 12,
    max_tokens: int = 3072,
) -> dict[str, Any]:
    items = [json.loads(l) for l in test_jsonl.open("r", encoding="utf-8") if l.strip()]
    solo_map: dict[str, dict[str, Any]] = {}
    if solo_json and solo_json.exists():
        sd = json.loads(solo_json.read_text(encoding="utf-8"))
        for c in sd.get("cases", []):
            solo_map[c["item_id"]] = c

    sem = asyncio.Semaphore(concurrency)
    results: list[dict[str, Any]] = [None] * len(items)  # type: ignore
    t0 = time.time()
    done = 0

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency + 6)) as client:
        async def one(i: int, it: dict[str, Any]) -> None:
            nonlocal done
            b64 = base64.b64encode((img_root / it["image_relpath"]).read_bytes()).decode("ascii")
            base_msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": it["question"]},
                    ],
                }
            ]
            cands: list[tuple[str, int]] = []
            async with sem:
                # Candidate 0: greedy T=0.0
                if it["item_id"] in solo_map and solo_map[it["item_id"]].get("answer_preview"):
                    c0_txt = solo_map[it["item_id"]]["answer_preview"]
                    c0_tok = int(solo_map[it["item_id"]].get("gen_tokens", 0))
                else:
                    rc0, ans0, c0_tok = await query_vllm_sample(
                        client, base_url, model_name, base_msgs, temperature=0.0, effort=effort, max_tokens=max_tokens
                    )
                    c0_txt = ans0 or rc0
                cands.append((c0_txt, c0_tok))

                # Candidates 1 & 2: diverse T=0.6 samples (ScreamingFace committee members)
                for s_idx, seed in enumerate((101, 202), start=1):
                    try:
                        rc, ans, ntok = await query_vllm_sample(
                            client, base_url, model_name, base_msgs, temperature=0.6, top_p=0.95, effort=effort, max_tokens=max_tokens, seed=seed
                        )
                        cands.append((ans or rc, ntok))
                    except Exception:
                        cands.append((c0_txt, 0))

                sigs = [extract_mm_signature(txt) for txt, _ in cands]
                adjudicated = False
                adj_tok = 0
                if len(set(sigs)) == 1 and sigs[0] != "||":
                    final_txt = cands[0][0]
                else:
                    # ScreamingFace Multimodal Adjudicator: re-inspects the original figure + all 3 candidate analyses
                    adj_prompt = (
                        f"You are the ScreamingFace Chemistry Adjudicator. Carefully re-inspect the attached figure and the user question:\n\n"
                        f"{it['question']}\n\n"
                        f"Three independent chemistry analyses produced potentially conflicting conclusions:\n"
                        f"--- Candidate A ---\n{cands[0][0][:1200]}\n\n"
                        f"--- Candidate B ---\n{cands[1][0][:1200]}\n\n"
                        f"--- Candidate C ---\n{cands[2][0][:1200]}\n\n"
                        f"Verify every stereocenter CIP priority, molecular formula atom count, and numerical reading directly from the figure, resolve all discrepancies, and provide one definitive final answer."
                    )
                    adj_msgs = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                                {"type": "text", "text": adj_prompt},
                            ],
                        }
                    ]
                    try:
                        rc_a, ans_a, adj_tok = await query_vllm_sample(
                            client, base_url, model_name, adj_msgs, temperature=0.0, effort=effort, max_tokens=max_tokens
                        )
                        final_txt = ans_a or rc_a or cands[0][0]
                        adjudicated = True
                    except Exception:
                        final_txt = cands[0][0]

            cand_oks = [grade_mm_item(txt, it["verify_spec"], it["ground_truth"])[0] for txt, _ in cands]
            vote_ok = sum(cand_oks) >= 2
            adj_ok, adj_reason = grade_mm_item(final_txt, it["verify_spec"], it["ground_truth"])
            oracle_ok = any(cand_oks) or adj_ok
            results[i] = {
                "item_id": it["item_id"],
                "panel": it["panel"],
                "lang": it["lang"],
                "solo_ok": cand_oks[0],
                "vote3_ok": vote_ok,
                "adjudicator_ok": adj_ok,
                "oracle_ok": oracle_ok,
                "adjudicated": adjudicated,
                "reason": adj_reason,
                "total_tokens": sum(t for _, t in cands) + adj_tok,
            }
            done += 1
            if done % 20 == 0 or done == len(items):
                acc_adj = sum(1 for r in results if r and r["adjudicator_ok"]) / done
                acc_v3 = sum(1 for r in results if r and r["vote3_ok"]) / done
                print(f"[SF-ChemVision {done}/{len(items)}] vote3={acc_v3:.4f} adj={acc_adj:.4f} t={time.time()-t0:.1f}s", flush=True)

        await asyncio.gather(*(one(i, it) for i, it in enumerate(items)))

    by_panel: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_panel.setdefault(r["panel"], []).append(r)

    summary = {
        "benchmark": "ChemVision-120 (ScreamingFace Fusion)",
        "model": model_name,
        "n": len(results),
        "solo_acc": round(sum(r["solo_ok"] for r in results) / len(results), 4),
        "sf_vote3_acc": round(sum(r["vote3_ok"] for r in results) / len(results), 4),
        "sf_adjudicator_acc": round(sum(r["adjudicator_ok"] for r in results) / len(results), 4),
        "panel_oracle_acc": round(sum(r["oracle_ok"] for r in results) / len(results), 4),
        "adjudication_rate": round(sum(r["adjudicated"] for r in results) / len(results), 4),
        "mean_total_tokens": round(sum(r["total_tokens"] for r in results) / len(results), 1),
        "by_panel": {
            p: {
                "n": len(v),
                "solo": round(sum(x["solo_ok"] for x in v) / len(v), 4),
                "sf_vote3": round(sum(x["vote3_ok"] for x in v) / len(v), 4),
                "sf_adjudicator": round(sum(x["adjudicator_ok"] for x in v) / len(v), 4),
            }
            for p, v in sorted(by_panel.items())
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"summary": summary, "cases": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SF_CHEMVISION_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


async def run_mmlu_sf_fusion(
    base_url: str,
    model_name: str,
    solo_json: Path,
    out_json: Path,
    effort: str = "high",
    concurrency: int = 24,
    max_tokens: int = 3072,
) -> dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    chem = [row for row in ds if row.get("category") == "chemistry"]
    solo_cases = json.loads(solo_json.read_text(encoding="utf-8"))["cases"]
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
            gold = str(row["answer"]).strip().upper()
            p0 = str(solo_cases[i]["pred"]).strip().upper()
            t0_tok = int(solo_cases[i].get("gen_tokens", 0))

            preds = [p0]
            bodies = [f"Candidate A selected ({p0})."]
            toks = [t0_tok]

            async with sem:
                # Sample 2 diverse committee voters (T=0.6)
                for seed, label in ((101, "B"), (202, "C")):
                    try:
                        rc, ans, nt = await query_vllm_sample(
                            client, base_url, model_name, [{"role": "user", "content": q}],
                            temperature=0.6, top_p=0.95, effort=effort, max_tokens=max_tokens, seed=seed,
                        )
                        body = ans if ans else rc
                        pr = extract_mcq_letter(body)
                    except Exception:
                        body, pr, nt = "", p0, 0
                    preds.append(pr)
                    bodies.append(f"Candidate {label} ({pr}): {body[-500:]}")
                    toks.append(nt)

                # Majority vote (tie breaks to greedy p0)
                cnt = Counter(p for p in preds if p)
                if cnt:
                    top_p, top_c = cnt.most_common(1)[0]
                    vote_pred = top_p if top_c >= 2 else p0
                else:
                    vote_pred = p0

                # Trigger ScreamingFace Adjudicator ONLY on disagreement!
                adj_pred = vote_pred
                adj_tok = 0
                adjudicated = False
                if len(set(p for p in preds if p)) > 1:
                    adj_q = (
                        "You are the ScreamingFace Chemistry Adjudicator. Three independent derivations disagreed on the problem below.\n"
                        "Re-derive the chemistry from first principles, identify the flaw in the wrong candidates, and end with `Answer: (X)`.\n\n"
                        f"Question: {row['question']}\n\nOptions:\n{opts}\n\n"
                        + "\n\n".join(bodies)
                    )
                    try:
                        rc_a, ans_a, adj_tok = await query_vllm_sample(
                            client, base_url, model_name, [{"role": "user", "content": adj_q}],
                            temperature=0.0, effort=effort, max_tokens=max_tokens,
                        )
                        ap_l = extract_mcq_letter(ans_a if ans_a else rc_a)
                        if ap_l:
                            adj_pred = ap_l
                            adjudicated = True
                    except Exception:
                        pass

            results[i] = {
                "idx": i,
                "gold": gold,
                "solo_pred": p0,
                "preds": preds,
                "vote3_pred": vote_pred,
                "adj_pred": adj_pred,
                "solo_ok": p0 == gold,
                "vote3_ok": vote_pred == gold,
                "adj_ok": adj_pred == gold,
                "oracle_ok": (gold in preds) or (adj_pred == gold),
                "adjudicated": adjudicated,
                "total_tokens": sum(toks) + adj_tok,
            }
            done += 1
            if done % 100 == 0 or done == len(chem):
                s_acc = sum(1 for r in results if r and r["solo_ok"]) / done
                v_acc = sum(1 for r in results if r and r["vote3_ok"]) / done
                a_acc = sum(1 for r in results if r and r["adj_ok"]) / done
                print(f"[SF-MMLU-Pro {done}/{len(chem)}] solo={s_acc:.4f} vote3={v_acc:.4f} adj={a_acc:.4f} t={time.time()-t0:.1f}s", flush=True)

        await asyncio.gather(*(one(i, row) for i, row in enumerate(chem)))

    summary = {
        "benchmark": "MMLU-Pro Chemistry (Full 1,132 ScreamingFace Fusion)",
        "model": model_name,
        "n": len(results),
        "solo_acc": round(sum(r["solo_ok"] for r in results) / len(results), 4),
        "sf_vote3_acc": round(sum(r["vote3_ok"] for r in results) / len(results), 4),
        "sf_adjudicator_acc": round(sum(r["adj_ok"] for r in results) / len(results), 4),
        "panel_oracle_acc": round(sum(r["oracle_ok"] for r in results) / len(results), 4),
        "disagreement_rate": round(sum(r["adjudicated"] for r in results) / len(results), 4),
        "mean_total_tokens": round(sum(r["total_tokens"] for r in results) / len(results), 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"summary": summary, "cases": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SF_MMLU_PRO_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--test-jsonl", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--solo-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=3072)
    args = ap.parse_args()

    async def go():
        await run_chemvision_sf_fusion(
            args.base_url, args.model, args.test_jsonl, args.img_root,
            args.solo_dir / "chemvision_120.json", args.out_dir / "sf_chemvision_120.json",
            effort=args.effort, max_tokens=args.max_tokens,
        )
        await run_mmlu_sf_fusion(
            args.base_url, args.model,
            args.solo_dir / "mmlu_pro_chem_1132.json", args.out_dir / "sf_mmlu_pro_chem_1132.json",
            effort=args.effort, max_tokens=args.max_tokens,
        )

    asyncio.run(go())
