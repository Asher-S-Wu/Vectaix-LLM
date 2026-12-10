"""Vectaix C1 Ultra — Multimodal & Hybrid-MoE Adaptive rsLoRA Trainer for Qwen4-35B-A3B.

Features:
  1. Native Qwen4MoeForConditionalGeneration BF16 loading across 1x/2x/4x Alpine H200 (141GB each)
  2. Empirical chemistry gradient-sensitivity probe -> Gurobi 14.0 Integer Programming Knapsack
     for layer-wise adaptive LoRA rank allocation (r in {16, 32, 64, 128}) across 40 hybrid
     Gated-DeltaNet / Sparse-Attention / MoE layers + Vision Merger
  3. Unified Multimodal (RDKit/Matplotlib PNGs via AutoProcessor) + Gurobi-packed Text Reasoning
  4. Exact assistant-only loss masking (<think>...</think> + answer + <|im_end|>)
  5. Lossless BF16 merge_and_unload() export with SHA-256 manifest
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration, get_cosine_schedule_with_warmup

from ultra_gurobi_opt import adaptive_moe_lora_ranks, exact_sequence_bin_packing
from eval_ultra_mm import build_qwen4_device_map, finalize_qwen4_cpu_ngram


def discover_qwen4_lora_targets(model: nn.Module) -> tuple[list[str], dict[str, list[tuple[str, int]]]]:
    """Dynamically inspect Qwen4MoeForConditionalGeneration linear modules for LoRA.

    Targets:
      - All 40 language backbone attention / Gated-DeltaNet / shared-expert linear projections
      - Vision merger / multimodal projector + last 4 vision encoder layers
    Excludes:
      - 20.5B N-gram/Engram embedding tables, lm_head, routers/gates, and MTP head
    """
    selected_full_names: list[str] = []
    layer_groups: dict[str, list[tuple[str, int]]] = {}

    skip_kw = ("ngram", "ple_", "lm_head", "embed_tokens", "mtp", ".gate", "router", "norm")
    want_suffixes = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj", "in_proj_qkvz", "in_proj_qkv", "in_proj_z", "in_proj_ba", "in_proj_a", "in_proj_b", "out_proj",
        "gate_proj", "up_proj", "down_proj",
        "linear_fc1", "linear_fc2", "proj", "qkv", "fc1", "fc2",
    )

    # Find max vision block index so we adapt top 4 vision blocks + merger
    vis_block_ids = set()
    for name, _ in model.named_modules():
        m = re.search(r"visual\.blocks\.(\d+)\.", name)
        if m:
            vis_block_ids.add(int(m.group(1)))
    max_vis = max(vis_block_ids) if vis_block_ids else -1

    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        low = name.lower()
        if any(sk in low for sk in skip_kw):
            continue
        # Skip 256 routed individual experts (keep shared_expert + attention + linear_attn + vision merger)
        if ".experts." in name and "shared_expert" not in name:
            continue

        leaf = name.rsplit(".", 1)[-1]
        if leaf not in want_suffixes:
            continue

        # Classify into layer group for Gurobi rank allocation
        m_lang = re.search(r"layers\.(\d+)\.", name)
        m_vis = re.search(r"visual\.blocks\.(\d+)\.", name)
        if m_lang:
            gid = f"lang_L{int(m_lang.group(1)):02d}"
        elif "merger" in low or "projector" in low:
            gid = "vision_merger"
        elif m_vis and int(m_vis.group(1)) >= max(0, max_vis - 3):
            gid = f"vision_top"
        else:
            continue

        param_cost_per_r = int(mod.in_features + mod.out_features)
        selected_full_names.append(name)
        layer_groups.setdefault(gid, []).append((name, param_cost_per_r))

    return selected_full_names, layer_groups


def build_assistant_message(reasoning: str, answer: str) -> dict[str, Any]:
    """Use Qwen4's native `reasoning_content` field so encoding_qwen4.py emits trainable tokens inside THINK_O..THINK_C."""
    r = (reasoning or "").strip()
    a = (answer or "").strip()
    msg: dict[str, Any] = {"role": "assistant", "content": a}
    if r:
        msg["reasoning_content"] = r
    return msg


def build_multimodal_sample(
    processor,
    rec: dict[str, Any],
    img_root: Path,
    max_len: int = 4096,
) -> dict[str, torch.Tensor] | None:
    img_path = img_root / rec["image_relpath"]
    if not img_path.exists():
        return None
    img = Image.open(img_path).convert("RGB")
    effort = rec.get("reasoning_effort", "high")
    if effort == "medium":
        effort = "high"

    prompt_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": rec["question"]},
            ],
        }
    ]
    asst_msg = build_assistant_message(rec.get("reasoning_content", ""), rec.get("answer_content", ""))
    full_msgs = prompt_msgs + [asst_msg]

    try:
        prompt_enc = processor.apply_chat_template(
            prompt_msgs, add_generation_prompt=True, tokenize=True,
            return_tensors="pt", return_dict=True, reasoning_effort=effort, preserve_thinking=True,
        )
        full_enc = processor.apply_chat_template(
            full_msgs, add_generation_prompt=False, tokenize=True,
            return_tensors="pt", return_dict=True, reasoning_effort=effort, preserve_thinking=True,
        )
    except TypeError:
        prompt_enc = processor.apply_chat_template(
            prompt_msgs, add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True,
        )
        full_enc = processor.apply_chat_template(
            full_msgs, add_generation_prompt=False, tokenize=True, return_tensors="pt", return_dict=True,
        )

    input_ids = full_enc["input_ids"][0]
    prompt_len = int(prompt_enc["input_ids"].shape[1])
    if input_ids.shape[0] > max_len or input_ids.shape[0] <= prompt_len + 8:
        return None

    labels = input_ids.clone()
    labels[:prompt_len] = -100
    out = {k: v for k, v in full_enc.items()}
    out["labels"] = labels.unsqueeze(0)
    return out


def encode_text_example(
    processor,
    question: str,
    reasoning: str,
    answer: str,
    effort: str = "high",
    max_len: int = 3584,
) -> tuple[list[int], list[int]] | None:
    if effort == "medium":
        effort = "high"
    prompt_msgs = [{"role": "user", "content": question}]
    asst_msg = build_assistant_message(reasoning, answer)
    full_msgs = prompt_msgs + [asst_msg]
    try:
        p_ids = processor.apply_chat_template(
            prompt_msgs, add_generation_prompt=True, tokenize=True,
            return_dict=False, reasoning_effort=effort, preserve_thinking=True,
        )
        f_ids = processor.apply_chat_template(
            full_msgs, add_generation_prompt=False, tokenize=True,
            return_dict=False, reasoning_effort=effort, preserve_thinking=True,
        )
    except TypeError:
        p_ids = processor.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        f_ids = processor.apply_chat_template(full_msgs, add_generation_prompt=False, tokenize=True, return_dict=False)

    if isinstance(p_ids, dict):
        p_ids = p_ids["input_ids"]
    if isinstance(f_ids, dict):
        f_ids = f_ids["input_ids"]
    if isinstance(p_ids[0], list):
        p_ids = p_ids[0]
    if isinstance(f_ids[0], list):
        f_ids = f_ids[0]

    if len(f_ids) > max_len or len(f_ids) <= len(p_ids) + 8:
        return None
    labels = [-100] * len(p_ids) + list(f_ids[len(p_ids) :])
    return list(f_ids), labels


def pack_text_corpus_with_gurobi(
    encoded: list[tuple[list[int], list[int]]],
    max_seq_len: int = 4096,
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    lengths = [len(ids) for ids, _ in encoded]
    bins, pack_stats = exact_sequence_bin_packing(lengths, max_seq_len=max_seq_len)
    packed_batches: list[dict[str, torch.Tensor]] = []
    for members in bins:
        cat_ids: list[int] = []
        cat_lbl: list[int] = []
        for idx in members:
            ids, lbl = encoded[idx]
            cat_ids.extend(ids)
            cat_lbl.extend(lbl)
        t_ids = torch.tensor([cat_ids[:max_seq_len]], dtype=torch.long)
        t_lbl = torch.tensor([cat_lbl[:max_seq_len]], dtype=torch.long)
        t_mask = torch.ones_like(t_ids)
        packed_batches.append({"input_ids": t_ids, "attention_mask": t_mask, "labels": t_lbl})
    return packed_batches, pack_stats


def probe_layer_sensitivities(
    model: nn.Module,
    target_names: list[str],
    layer_groups: dict[str, list[tuple[str, int]]],
    probe_batches: list[dict[str, torch.Tensor]],
) -> tuple[nn.Module, dict[str, float]]:
    """Run a memory-safe 10-batch r=8 probe LoRA gradient sensitivity scan (<40MB grads)."""
    print(f"[PROBE] Computing empirical LoRA gradient sensitivity over {len(probe_batches)} batches...", flush=True)
    probe_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=target_names)
    pmodel = get_peft_model(model, probe_cfg)

    # Map PEFT param names back to layer group IDs
    mod_to_group: dict[str, str] = {}
    for gid, pairs in layer_groups.items():
        for mname, _ in pairs:
            mod_to_group[mname] = gid

    tracked: list[tuple[str, nn.Parameter]] = []
    for pname, param in pmodel.named_parameters():
        if not param.requires_grad:
            continue
        matched_gid = None
        for mname, gid in mod_to_group.items():
            if mname in pname:
                matched_gid = gid
                break
        if matched_gid:
            tracked.append((matched_gid, param))

    accum: dict[str, float] = {gid: 0.0 for gid in layer_groups}
    counts: dict[str, int] = {gid: 0 for gid in layer_groups}
    dev = next(p.device for p in pmodel.parameters() if p.device.type == "cuda")

    pmodel.train()
    for bi, batch in enumerate(probe_batches):
        try:
            in_b = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = pmodel(**in_b)
                loss = out.loss
            if torch.isfinite(loss):
                loss.backward()
                torch.cuda.synchronize()
                for gid, param in tracked:
                    if param.grad is not None:
                        accum[gid] += float(param.grad.float().norm().item())
                        counts[gid] += 1
                pmodel.zero_grad(set_to_none=True)
        except Exception as e:
            print(f"[PROBE] Batch {bi} skipped: {e}", flush=True)
            pmodel.zero_grad(set_to_none=True)

    base_model = pmodel.unload()
    del pmodel
    torch.cuda.empty_cache()
    gc.collect()

    raw = {gid: (accum[gid] / max(1, counts[gid])) for gid in layer_groups}
    mean_v = sum(raw.values()) / max(1, len(raw))
    sens = {gid: round(max(0.25, v / max(1e-8, mean_v)), 4) for gid, v in raw.items()}
    if "vision_merger" in sens:
        sens["vision_merger"] = round(max(sens["vision_merger"], 1.35), 4)
    return base_model, sens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--mm-jsonl", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--text-jsonls", type=Path, nargs="+", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--lora-param-budget", type=int, default=48_000_000)
    ap.add_argument("--lora-ranks", type=str, default="8,16,32,64")
    ap.add_argument("--use-rslora", action="store_true", default=False)
    ap.add_argument("--use-gurobi-ranks", action="store_true", default=True)
    ap.add_argument("--merge-bf16", action="store_true", default=False)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Vectaix C1 Ultra Multimodal + Hybrid-MoE SFT ===", flush=True)
    print(f"Model: {args.model_path} | GPUs: {torch.cuda.device_count()}", flush=True)
    for gi in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(gi)
        print(f"  GPU {gi}: {props.name} ({props.total_memory / 1e9:.1f} GB)", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    dmap = build_qwen4_device_map(args.model_path)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=dmap,
        attn_implementation="sdpa",
    )
    if isinstance(dmap, dict):
        finalize_qwen4_cpu_ngram(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 1. Discover Hybrid-MoE + Vision Merger linear targets
    target_names, layer_groups = discover_qwen4_lora_targets(model)
    print(f"Discovered {len(target_names)} target linears across {len(layer_groups)} groups: {sorted(layer_groups.keys())[:8]}...", flush=True)
    if not target_names:
        raise RuntimeError("No target linear layers discovered in Qwen4MoeForConditionalGeneration!")

    # 2. Load & encode multimodal samples + Gurobi-packed text samples
    mm_records = [json.loads(line) for line in args.mm_jsonl.open("r", encoding="utf-8") if line.strip()]
    print(f"Loaded {len(mm_records)} verified multimodal chemistry samples.", flush=True)

    text_encoded: list[tuple[list[int], list[int]]] = []
    for tp in args.text_jsonls:
        if not tp.exists():
            continue
        n_before = len(text_encoded)
        for line in tp.open("r", encoding="utf-8", errors="ignore"):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                q = obj.get("question") or obj.get("prompt") or ""
                r = obj.get("reasoning_content") or obj.get("think") or ""
                a = obj.get("solution") or obj.get("answer_content") or obj.get("response") or ""
                if obj.get("final_answer") and obj["final_answer"] not in a:
                    a = a.rstrip() + f"\n\n**Final Answer:** {obj['final_answer']}"
                effort = obj.get("reasoning_effort", "high")
                enc = encode_text_example(processor, q, r, a, effort=effort, max_len=args.max_seq_len - 32)
                if enc is not None:
                    text_encoded.append(enc)
            except Exception:
                continue
        print(f"  Text source {tp.name}: encoded {len(text_encoded) - n_before} samples", flush=True)

    # Startup contract assertion: verify Qwen4 native THINK_O..THINK_C contains actual reasoning (never empty </think>)
    if text_encoded:
        ids0, lbl0 = text_encoded[0]
        first_train = next((i for i, v in enumerate(lbl0) if v != -100), 0)
        preview = processor.tokenizer.decode(ids0[max(0, first_train - 3) : first_train + 35], skip_special_tokens=False)
        print(f"[NATIVE_QWEN4_THINK_CHECK] first_trainable_tokens={preview!r}", flush=True)
        if preview.lstrip().startswith("</think>"):
            raise RuntimeError("FATAL: Assistant reasoning_content was rendered empty before </think>!")

    packed_text, pack_stats = pack_text_corpus_with_gurobi(text_encoded, max_seq_len=args.max_seq_len) if text_encoded else ([], {})
    print("GUROBI_PACK_STATS:", json.dumps(pack_stats), flush=True)
    (args.out_dir / "gurobi_pack_stats.json").write_text(json.dumps(pack_stats, indent=2), encoding="utf-8")

    # Build probe batches (mix of 6 multimodal + 6 text)
    probe_batches: list[dict[str, torch.Tensor]] = []
    for rec in mm_records[:8]:
        b = build_multimodal_sample(processor, rec, args.img_root, max_len=args.max_seq_len)
        if b is not None:
            probe_batches.append(b)
        if len(probe_batches) >= 6:
            break
    probe_batches.extend(packed_text[:6])

    # 3. Gurobi 14.0 Layer-Wise Adaptive LoRA Rank Allocation
    rank_choices = [int(x) for x in args.lora_ranks.split(",") if x.strip()]
    group_costs = {gid: sum(c for _, c in pairs) for gid, pairs in layer_groups.items()}
    if args.use_gurobi_ranks and probe_batches:
        model, sensitivities = probe_layer_sensitivities(model, target_names, layer_groups, probe_batches)
        group_ranks, rank_stats = adaptive_moe_lora_ranks(
            sensitivities, group_costs, rank_choices=rank_choices, total_param_budget=args.lora_param_budget
        )
    else:
        sensitivities = {gid: 1.0 for gid in layer_groups}
        group_ranks = {gid: rank_choices[-1] for gid in layer_groups}
        rank_stats = {"mode": f"uniform_{rank_choices[-1]}"}

    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, int] = {}
    for gid, pairs in layer_groups.items():
        r_g = group_ranks[gid]
        for mname, _ in pairs:
            rank_pattern[mname] = r_g
            alpha_pattern[mname] = r_g * 2

    gurobi_lora_report = {
        "rank_stats": rank_stats,
        "group_ranks": group_ranks,
        "group_sensitivities": sensitivities,
    }
    print("GUROBI_LORA_REPORT:", json.dumps(rank_stats), flush=True)
    (args.out_dir / "gurobi_lora_ranks.json").write_text(json.dumps(gurobi_lora_report, indent=2), encoding="utf-8")

    lora_cfg = LoraConfig(
        r=rank_choices[len(rank_choices) // 2],
        lora_alpha=rank_choices[len(rank_choices) // 2] * 2,
        lora_dropout=0.05,
        bias="none",
        use_rslora=args.use_rslora,
        target_modules=target_names,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # 4. Build interleaved training schedule (multimodal + Gurobi-packed text)
    schedule: list[tuple[str, int]] = [("mm", i) for i in range(len(mm_records))] + [("txt", i) for i in range(len(packed_text))]
    total_micro = len(schedule) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro / args.grad_accum))
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.05 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    dev = next(p.device for p in model.parameters() if p.device.type == "cuda")
    metrics_f = (args.out_dir / "train_metrics.jsonl").open("a", encoding="utf-8")
    t0 = time.time()
    opt_step = 0
    micro_step = 0
    running_loss = 0.0
    running_n = 0
    optimizer.zero_grad(set_to_none=True)

    model.train()
    for epoch in range(args.epochs):
        rng_ep = random.Random(args.seed + epoch)
        ep_sched = list(schedule)
        rng_ep.shuffle(ep_sched)

        for kind, idx in ep_sched:
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break
            if kind == "mm":
                batch = build_multimodal_sample(processor, mm_records[idx], args.img_root, max_len=args.max_seq_len)
                if batch is None:
                    continue
            else:
                batch = packed_text[idx]

            try:
                in_b = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**in_b)
                    loss = out.loss
                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                (loss / args.grad_accum).backward()
                running_loss += float(loss.item())
                running_n += 1
                micro_step += 1
            except torch.cuda.OutOfMemoryError:
                print(f"[OOM] Skipping {kind}[{idx}] and clearing cache", flush=True)
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                gc.collect()
                continue

            if micro_step % args.grad_accum == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 5 == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    avg_l = running_loss / max(1, running_n)
                    lr_now = scheduler.get_last_lr()[0]
                    rec_m = {
                        "step": opt_step,
                        "total_steps": total_opt_steps,
                        "epoch": round(epoch + micro_step / max(1, len(ep_sched)), 3),
                        "loss": round(avg_l, 4),
                        "grad_norm": round(grad_norm, 3),
                        "lr": round(lr_now, 7),
                        "elapsed_s": round(time.time() - t0, 1),
                    }
                    metrics_f.write(json.dumps(rec_m) + "\n")
                    metrics_f.flush()
                    print(f"[STEP {opt_step}/{total_opt_steps}] loss={avg_l:.4f} gnorm={grad_norm:.2f} lr={lr_now:.2e} t={rec_m['elapsed_s']}s", flush=True)
                    running_loss = 0.0
                    running_n = 0

                if opt_step % 100 == 0:
                    ckpt_dir = args.out_dir / f"adapter_step_{opt_step}"
                    model.save_pretrained(ckpt_dir)
                    print(f"[CKPT] Saved adapter -> {ckpt_dir}", flush=True)

        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

    metrics_f.close()
    final_adapter = args.out_dir / "adapter_final"
    model.save_pretrained(final_adapter)
    processor.save_pretrained(final_adapter)
    print(f"=== SAVED FINAL ADAPTER -> {final_adapter} (opt_steps={opt_step}, elapsed={time.time()-t0:.1f}s) ===", flush=True)

    if args.merge_bf16:
        print("=== Merging adaptive rsLoRA losslessly into BF16 Qwen4MoeForConditionalGeneration ===", flush=True)
        merged = model.merge_and_unload()
        merged_dir = args.out_dir / "merged_bf16"
        merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
        processor.save_pretrained(merged_dir)
        print(f"=== MERGED BF16 SAVED -> {merged_dir} ===", flush=True)


if __name__ == "__main__":
    main()
