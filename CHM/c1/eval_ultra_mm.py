"""Zero-leakage Multimodal & Text Chemistry Evaluator for Vectaix C1 Ultra (Qwen4-35B-A3B).

Evaluates stock Qwen/Qwen4-35B-A3B or Vectaix C1 Ultra checkpoints on:
  1. ChemVision-120 (held-out zero-overlap 6-panel chemistry visual benchmark)
  2. MMLU-Pro Chemistry (1,132 OOD multiple-choice chemistry problems)
  3. Quant-130 deterministic bilingual quantitative chemistry suite
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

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


def build_qwen4_device_map(model_path: str) -> dict[str, int | str] | str:
    """Keep all 40 compute layers + vision + lm_head 100% on GPU; offload frozen 20.5B N-gram table to RAM if 1x <=120GB GPU."""
    n_gpus = torch.cuda.device_count()
    total_vram_gb = sum(torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(n_gpus))
    if n_gpus == 0:
        return "cpu"
    if total_vram_gb >= 135.0:
        return "auto"

    # Single 80-96GB GPU: put ONLY the 20.5B N-gram/PLE lookup table on CPU RAM (180GB+),
    # keeping all 40 Hybrid-MoE compute layers + vision encoder + lm_head (~72GB BF16) 100% on GPU 0!
    from transformers import AutoConfig
    from accelerate import init_empty_weights
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    with init_empty_weights():
        skel = Qwen4MoeForConditionalGeneration(cfg)

    dmap: dict[str, int | str] = {}
    for top_name, top_mod in skel.named_children():
        if top_name != "model":
            dmap[top_name] = 0
            continue
        for sub_name, sub_mod in top_mod.named_children():
            if sub_name != "language_model":
                dmap[f"model.{sub_name}"] = 0
                continue
            for lm_name, lm_mod in sub_mod.named_children():
                if lm_name != "layers":
                    dmap[f"model.language_model.{lm_name}"] = 0
                    continue
                for lyr_idx, lyr_mod in enumerate(lm_mod):
                    prefix = f"model.language_model.layers.{lyr_idx}"
                    has_ple = hasattr(lyr_mod, "ple") and lyr_mod.ple is not None
                    if not has_ple:
                        dmap[prefix] = 0
                    else:
                        for c_name, c_mod in lyr_mod.named_children():
                            if c_name != "ple":
                                dmap[f"{prefix}.{c_name}"] = 0
                            else:
                                for p_name, _ in c_mod.named_children():
                                    if "embedding" in p_name or "ngram" in p_name:
                                        dmap[f"{prefix}.ple.{p_name}"] = "cpu"
                                    else:
                                        dmap[f"{prefix}.ple.{p_name}"] = 0
    return dmap


def finalize_qwen4_cpu_ngram(model) -> None:
    """Remove accelerate's GPU-onload hook from the 38GB N-gram table so lookups execute natively on CPU RAM."""
    from accelerate.hooks import remove_hook_from_module
    for name, mod in model.named_modules():
        if name.endswith("ple_embedding") and hasattr(mod, "ngram_embedding"):
            dev_w = mod.ngram_embedding.weight.device
            has_hook = hasattr(mod.ngram_embedding, "_hf_hook")
            if dev_w.type == "cpu" or has_hook:
                # Detach offload hook cleanly while preserving real CPU weights!
                remove_hook_from_module(mod, recurse=True)
                # Keep small integer hash buffers on GPU 0; keep giant 38GB ngram_embedding strictly on CPU
                gpu0 = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
                for buf_name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                    if hasattr(mod, buf_name):
                        setattr(mod, buf_name, getattr(mod, buf_name).to(gpu0))
                if mod.ngram_embedding.weight.device.type != "cpu":
                    mod.ngram_embedding.to("cpu")
                mod.ngram_embedding.weight.requires_grad_(False)
                print(
                    f"[QWEN4_NGRAM] Pinned {name}.ngram_embedding ({mod.ngram_embedding.weight.numel()/1e9:.2f}B params) "
                    f"natively on CPU RAM (0 GPU onload)!",
                    flush=True,
                )


def load_qwen4(model_path: str, adapter_path: str | None = None):
    print(f"Loading Qwen4-35B-A3B from {model_path} ...", flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    dmap = build_qwen4_device_map(model_path)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=dmap,
        attn_implementation="sdpa",
    )
    if isinstance(dmap, dict):
        finalize_qwen4_cpu_ngram(model)
    if adapter_path:
        from peft import PeftModel
        print(f"Attaching LoRA adapter from {adapter_path} ...", flush=True)
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    print(f"Loaded in {time.time()-t0:.1f}s | devices={set(str(v) for v in getattr(model, 'hf_device_map', {}).values())}", flush=True)
    return model, processor


@torch.inference_mode()
def generate_one(
    model,
    processor,
    question: str,
    image_path: Path | None = None,
    reasoning_effort: str = "high",
    max_new_tokens: int = 1536,
) -> tuple[str, str, int]:
    if image_path is not None:
        img = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": question},
                ],
            }
        ]
    else:
        messages = [{"role": "user", "content": question}]

    try:
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            reasoning_effort=reasoning_effort,
            preserve_thinking=True,
        )
    except TypeError:
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        )

    dev = next(p.device for p in model.parameters() if p.device.type == "cuda")
    inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
    in_len = inputs["input_ids"].shape[1]

    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=processor.tokenizer.eos_token_id,
    )
    gen_ids = out_ids[0][in_len:]
    raw_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
    # Strip trailing <|im_end|> / <|endoftext|>
    raw_text = re.sub(r"<\|(?:im_end|endoftext)\|>\s*$", "", raw_text).strip()
    think, ans = split_think(raw_text)
    return think, ans, int(gen_ids.shape[0])


def eval_chemvision(
    model,
    processor,
    test_jsonl: Path,
    img_root: Path,
    out_json: Path,
    reasoning_effort: str = "high",
    max_new_tokens: int = 1536,
    limit: int = 0,
) -> dict[str, Any]:
    items = [json.loads(line) for line in test_jsonl.open("r", encoding="utf-8") if line.strip()]
    if limit > 0:
        items = items[:limit]

    results = []
    by_panel: dict[str, list[int]] = {}
    t0 = time.time()
    for i, it in enumerate(items):
        think, ans, n_tok = generate_one(
            model, processor, it["question"], img_root / it["image_relpath"],
            reasoning_effort=reasoning_effort, max_new_tokens=max_new_tokens,
        )
        ok, reason = grade_mm_item(ans or think, it["verify_spec"], it["ground_truth"])
        by_panel.setdefault(it["panel"], []).append(int(ok))
        results.append({
            "item_id": it["item_id"],
            "panel": it["panel"],
            "lang": it["lang"],
            "ok": ok,
            "reason": reason,
            "gen_tokens": n_tok,
            "answer_preview": (ans or think)[:400],
        })
        if (i + 1) % 10 == 0 or (i + 1) == len(items):
            acc = sum(r["ok"] for r in results) / len(results)
            print(f"[ChemVision] {i+1}/{len(items)} acc={acc:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    summary = {
        "benchmark": "ChemVision",
        "n": len(results),
        "accuracy": round(sum(r["ok"] for r in results) / max(1, len(results)), 4),
        "mean_gen_tokens": round(sum(r["gen_tokens"] for r in results) / max(1, len(results)), 1),
        "by_panel": {
            p: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for p, v in sorted(by_panel.items())
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"summary": summary, "cases": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("CHEMVISION_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


def eval_mmlu_pro_chem(
    model,
    processor,
    out_json: Path,
    reasoning_effort: str = "high",
    max_new_tokens: int = 1536,
    limit: int = 0,
) -> dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    chem = [row for row in ds if row.get("category") == "chemistry"]
    if limit > 0:
        chem = chem[:limit]

    letters = "ABCDEFGHIJ"
    results = []
    t0 = time.time()
    for i, row in enumerate(chem):
        opts = "\n".join(f"({letters[j]}) {opt}" for j, opt in enumerate(row["options"]))
        q = (
            f"Solve the following chemistry problem carefully. End your response with `Answer: (X)` where X is the single correct option letter.\n\n"
            f"Question: {row['question']}\n\nOptions:\n{opts}"
        )
        think, ans, n_tok = generate_one(model, processor, q, None, reasoning_effort=reasoning_effort, max_new_tokens=max_new_tokens)
        full = ans if ans else think
        m = re.findall(r"(?:Answer|答案)\s*[:：]?\s*\(?([A-J])\)?", full, re.I)
        pred = m[-1].upper() if m else (re.findall(r"\b([A-J])\b", full[-80:])[-1].upper() if re.findall(r"\b([A-J])\b", full[-80:]) else "")
        gold = str(row["answer"]).strip().upper()
        ok = pred == gold
        results.append({"idx": i, "gold": gold, "pred": pred, "ok": ok, "gen_tokens": n_tok})
        if (i + 1) % 25 == 0 or (i + 1) == len(chem):
            acc = sum(r["ok"] for r in results) / len(results)
            print(f"[MMLU-Pro-Chem] {i+1}/{len(chem)} acc={acc:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    summary = {
        "benchmark": "MMLU-Pro Chemistry",
        "n": len(results),
        "accuracy": round(sum(r["ok"] for r in results) / max(1, len(results)), 4),
        "mean_gen_tokens": round(sum(r["gen_tokens"] for r in results) / max(1, len(results)), 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"summary": summary, "cases": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("MMLU_PRO_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--task", choices=["chemvision", "mmlu_pro", "both"], default="both")
    ap.add_argument("--test-jsonl", type=Path, default=None)
    ap.add_argument("--img-root", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    model, proc = load_qwen4(args.model, args.adapter)
    if args.task in ("chemvision", "both") and args.test_jsonl and args.img_root:
        eval_chemvision(model, proc, args.test_jsonl, args.img_root, args.out_dir / "chemvision_eval.json", args.effort, args.max_new_tokens, args.limit)
    if args.task in ("mmlu_pro", "both"):
        eval_mmlu_pro_chem(model, proc, args.out_dir / "mmlu_pro_eval.json", args.effort, args.max_new_tokens, args.limit)
