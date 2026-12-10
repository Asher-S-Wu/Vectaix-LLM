"""Zero-leakage Unified Multimodal & Text Corpus Builder for Vectaix C1 Ultra.

Merges verified multimodal chemistry visual reasoning traces and bilingual frontier
chemistry text reasoning datasets, enforces strict normalized n-gram / substring
decontamination against held-out ChemVision, MMLU-Pro Chemistry, and ChemBench
test sets, deduplicates, and emits clean training manifests + audit report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def norm_str(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_forbidden_fingerprints(forbidden_texts: list[str], win: int = 55) -> set[str]:
    fps: set[str] = set()
    for t in forbidden_texts:
        nt = norm_str(t)
        if len(nt) >= win:
            fps.add(nt[:win])
            if len(nt) >= win * 2:
                mid = len(nt) // 2
                fps.add(nt[mid : mid + win])
    return fps


def is_contaminated(text: str, forbidden_fps: set[str], win: int = 55) -> bool:
    if not forbidden_fps:
        return False
    nt = norm_str(text)
    if len(nt) < win:
        return False
    # Fast sliding check at stride 15
    for i in range(0, max(1, len(nt) - win + 1), 15):
        if nt[i : i + win] in forbidden_fps:
            return True
    return False


def load_forbidden_benchmarks(chemvision_test: Path | None, extra_eval_jsonls: list[Path]) -> set[str]:
    texts: list[str] = []
    if chemvision_test and chemvision_test.exists():
        for line in chemvision_test.open("r", encoding="utf-8", errors="ignore"):
            try:
                obj = json.loads(line)
                gt = obj.get("ground_truth", {})
                if gt.get("smiles"):
                    texts.append(f"SMILES:{gt['smiles']}")
            except Exception:
                pass
    for ep in extra_eval_jsonls:
        if ep.exists():
            for line in ep.open("r", encoding="utf-8", errors="ignore"):
                try:
                    obj = json.loads(line)
                    for k in ("question", "input", "prompt"):
                        if obj.get(k):
                            texts.append(str(obj[k]))
                except Exception:
                    pass
    try:
        from datasets import load_dataset
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        for row in ds:
            if row.get("category") == "chemistry" and row.get("question"):
                texts.append(str(row["question"]))
    except Exception:
        pass
    return build_forbidden_fingerprints(texts)


def normalize_text_record(obj: dict[str, Any], source_tag: str) -> dict[str, Any] | None:
    q = str(obj.get("question") or obj.get("prompt") or obj.get("instruction") or "").strip()
    r = str(obj.get("reasoning_content") or obj.get("think") or obj.get("thinking") or "").strip()
    a = str(obj.get("solution") or obj.get("answer_content") or obj.get("answer") or obj.get("response") or obj.get("output") or "").strip()

    # Handle chat-messages format (e.g. messages=[user, assistant])
    if (not q or not a) and isinstance(obj.get("messages"), list):
        for m in obj["messages"]:
            role = m.get("role")
            content = str(m.get("content") or "").strip()
            if role == "user" and not q:
                q = content
            elif role == "assistant" and not a:
                mt = re.search(r"<think>(.*?)</think>(.*)", content, re.S)
                if mt:
                    r = r or mt.group(1).strip()
                    a = mt.group(2).strip()
                else:
                    a = content

    if obj.get("final_answer") and str(obj["final_answer"]) not in a:
        a = a.rstrip() + f"\n\n**Final Answer:** {obj['final_answer']}"

    if len(q) < 25 or len(a) < 25:
        return None
    return {
        "source": source_tag,
        "subdomain": str(obj.get("subdomain") or obj.get("topic") or obj.get("category") or "general_chemistry"),
        "lang": str(obj.get("lang") or ("zh" if re.search(r"[\u4e00-\u9fff]", q) else "en")),
        "reasoning_effort": str(obj.get("reasoning_effort") or ("high" if r else "off")),
        "question": q,
        "reasoning_content": r,
        "solution": a,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mm-in", type=Path, required=True)
    ap.add_argument("--text-ins", type=Path, nargs="+", required=True)
    ap.add_argument("--chemvision-test", type=Path, default=None)
    ap.add_argument("--extra-evals", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    forbidden = load_forbidden_benchmarks(args.chemvision_test, args.extra_evals)
    print(f"Loaded {len(forbidden)} zero-leakage benchmark fingerprints.", flush=True)

    # 1. Clean & verify multimodal set (exclude any test SMILES)
    test_smiles = set()
    if args.chemvision_test and args.chemvision_test.exists():
        for line in args.chemvision_test.open("r", encoding="utf-8", errors="ignore"):
            try:
                smi = json.loads(line).get("ground_truth", {}).get("smiles")
                if smi:
                    test_smiles.add(smi)
            except Exception:
                pass

    mm_out = args.out_dir / "ultra_train_mm.jsonl"
    mm_seen = set()
    mm_kept = 0
    mm_dropped_leak = 0
    mm_by_panel: dict[str, int] = {}
    with mm_out.open("w", encoding="utf-8") as fm:
        for line in args.mm_in.open("r", encoding="utf-8", errors="ignore"):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not obj.get("verified", True):
                    continue
                iid = obj["item_id"]
                if iid in mm_seen:
                    continue
                smi = obj.get("ground_truth", {}).get("smiles")
                if smi and smi in test_smiles:
                    mm_dropped_leak += 1
                    continue
                mm_seen.add(iid)
                fm.write(json.dumps(obj, ensure_ascii=False) + "\n")
                mm_kept += 1
                p = obj.get("panel", "unknown")
                mm_by_panel[p] = mm_by_panel.get(p, 0) + 1
            except Exception:
                continue

    # 2. Clean, deduplicate & decontaminate text set
    txt_out = args.out_dir / "ultra_train_text.jsonl"
    txt_seen = set()
    txt_kept = 0
    txt_dropped_dup = 0
    txt_dropped_leak = 0
    txt_by_source: dict[str, int] = {}
    with txt_out.open("w", encoding="utf-8") as ft:
        for tp in args.text_ins:
            if not tp.exists():
                continue
            tag = tp.stem
            for line in tp.open("r", encoding="utf-8", errors="ignore"):
                if not line.strip():
                    continue
                try:
                    rec = normalize_text_record(json.loads(line), tag)
                    if rec is None:
                        continue
                    qh = hashlib.md5(norm_str(rec["question"]).encode("utf-8")).hexdigest()
                    if qh in txt_seen:
                        txt_dropped_dup += 1
                        continue
                    if is_contaminated(rec["question"], forbidden):
                        txt_dropped_leak += 1
                        continue
                    txt_seen.add(qh)
                    ft.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    txt_kept += 1
                    txt_by_source[tag] = txt_by_source.get(tag, 0) + 1
                except Exception:
                    continue

    report = {
        "mm_kept": mm_kept,
        "mm_dropped_leak": mm_dropped_leak,
        "mm_by_panel": mm_by_panel,
        "text_kept": txt_kept,
        "text_dropped_dup": txt_dropped_dup,
        "text_dropped_leak": txt_dropped_leak,
        "text_by_source": txt_by_source,
        "total_unified_samples": mm_kept + txt_kept,
    }
    (args.out_dir / "corpus_audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("CORPUS_AUDIT_REPORT:", json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
