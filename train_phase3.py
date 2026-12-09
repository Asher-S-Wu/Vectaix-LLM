"""Phase 3 continuation pretraining & final annealing (+3.0B tokens -> ~5.24B cumulative) for Vectaix-Chem-1B."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaForCausalLM

from train_anneal import ANNEAL_POOL_WEIGHTS
from train_h100 import (
    EXPECTED_PARAMS,
    REPLAY_WEIGHTS,
    ShuffledBlockSource,
    append_log,
    objective,
    sha256_file,
    validate,
    verify_hf_dir,
)


def build_phase3_sources(data_root, scale_name, length, seed):
    scale_dir = data_root / scale_name
    scale_bins = sorted(scale_dir.glob("train-*.bin"))
    if not scale_bins:
        raise FileNotFoundError(f"No train-*.bin shards in {scale_dir}")
    scale_arrays = [np.memmap(p, mode="r", dtype="<u2") for p in scale_bins]
    scale_weights = [float(len(a)) for a in scale_arrays]
    scale_src = ShuffledBlockSource(scale_arrays, scale_weights, length, seed + 101)

    chem_arrays, chem_weights = [], []
    for name, w in ANNEAL_POOL_WEIGHTS.items():
        p = data_root / name / "train.bin"
        if not p.is_file():
            raise FileNotFoundError(p)
        chem_arrays.append(np.memmap(p, mode="r", dtype="<u2"))
        chem_weights.append(w)
    chem_src = ShuffledBlockSource(chem_arrays, chem_weights, length, seed + 202)

    replay_arrays, replay_weights = [], []
    for name, w in REPLAY_WEIGHTS.items():
        p = data_root / name / "train.bin"
        if not p.is_file():
            raise FileNotFoundError(p)
        replay_arrays.append(np.memmap(p, mode="r", dtype="<u2"))
        replay_weights.append(w)
    v1_bins = sorted((data_root / "h100-scale-v1").glob("train-*.bin"))
    if v1_bins:
        v1_total = sum(len(np.memmap(p, mode="r", dtype="<u2")) for p in v1_bins)
        for p in v1_bins:
            arr = np.memmap(p, mode="r", dtype="<u2")
            replay_arrays.append(arr)
            replay_weights.append(0.30 * (len(arr) / max(1, v1_total)))
    replay_src = ShuffledBlockSource(replay_arrays, replay_weights, length, seed + 303)

    vals = {}
    if (scale_dir / "val.bin").is_file():
        vals["scale_v2_val"] = np.memmap(scale_dir / "val.bin", mode="r", dtype="<u2")
    vals.update({
        "scale_v1_val": np.memmap(data_root / "h100-scale-v1" / "val.bin", mode="r", dtype="<u2"),
        "specialist_val": np.memmap(data_root / "specialist" / "val.bin", mode="r", dtype="<u2"),
        "domain_val": np.memmap(data_root / "domain" / "val.bin", mode="r", dtype="<u2"),
        "chem_ext_val": np.memmap(data_root / "chemistry-extension-v2" / "val.bin", mode="r", dtype="<u2"),
        "arxiv_comp_val": np.memmap(data_root / "arxiv-computational-chemistry-v1" / "val.bin", mode="r", dtype="<u2"),
        "textbooks_val": np.memmap(data_root / "bilingual-chem-textbooks-v1" / "val.bin", mode="r", dtype="<u2"),
        "tmqmg_val": np.memmap(data_root / "tmqmg-property-reading-v1" / "val.bin", mode="r", dtype="<u2"),
    })
    return scale_src, chem_src, replay_src, vals


def sample_three_way(scale_src, chem_src, replay_src, micro, probs, rng):
    counts = rng.multinomial(micro, probs)
    parts = []
    if counts[0] > 0:
        parts.append(scale_src.sample_batch(int(counts[0])))
    if counts[1] > 0:
        parts.append(chem_src.sample_batch(int(counts[1])))
    if counts[2] > 0:
        parts.append(replay_src.sample_batch(int(counts[2])))
    seqs = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    ids = torch.from_numpy(seqs).to("cuda", non_blocking=True)
    return ids[:, :-1], ids[:, 1:]


def export_sharded_hf_local(raw_model, parent_hf, out_dir, stage_name, step, tokens):
    target = out_dir / f"hf-step-{step:06d}"
    tmp = out_dir / f"hf-step-{step:06d}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    # Save 95MB sharded BF16 safetensors directly from CPU copy without disturbing GPU FP32 weights
    cpu_state = {
        k: v.detach().to("cpu", torch.bfloat16).contiguous()
        for k, v in raw_model.state_dict().items()
        if k != "lm_head.weight"
    }
    raw_model.save_pretrained(
        tmp,
        state_dict=cpu_state,
        max_shard_size="95MB",
        safe_serialization=True,
    )
    del cpu_state
    for name in ("tokenizer.json", "special_tokens_map.json", "generation_config.json", "tokenizer_config.json"):
        src = parent_hf / name
        if src.is_file():
            shutil.copyfile(src, tmp / name)
    (tmp / "progress.json").write_text(
        json.dumps({"stage": stage_name, "device": torch.cuda.get_device_name(0), "step": step, "tokens": tokens}),
        encoding="utf-8",
    )
    lines = [
        f"{sha256_file(p)}  {p.name}\n"
        for p in sorted(f for f in tmp.iterdir() if f.is_file() and f.name != "SHA256SUMS")
    ]
    (tmp / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    if target.exists():
        shutil.rmtree(target)
    tmp.rename(target)
    return target


def train(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16-capable GPU is required.")
    physical_batch = args.physical_batch if args.physical_batch is not None else args.micro
    if physical_batch < args.micro or physical_batch % args.micro or (args.accum * args.micro) % physical_batch:
        raise ValueError("Physical batch must be a multiple of --micro and divide --micro * --accum")
    group_size = physical_batch // args.micro
    loss_divisor = args.accum // group_size

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    args.out.mkdir(parents=True, exist_ok=True)
    local_metrics = args.out / "metrics.jsonl"
    local_ckpt = args.out / "latest.pt"

    verify_hf_dir(args.parent_hf)
    parent_progress = json.loads((args.parent_hf / "progress.json").read_text(encoding="utf-8"))
    base_tokens = int(parent_progress["tokens"])

    model = LlamaForCausalLM.from_pretrained(
        args.parent_hf,
        local_files_only=True,
        attn_implementation="sdpa",
    ).to(device="cuda", dtype=torch.float32)
    nparams = sum(p.numel() for p in model.parameters())
    if nparams != EXPECTED_PARAMS:
        raise ValueError(f"Expected {EXPECTED_PARAMS} params, got {nparams}")

    groups = [
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.1},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    scale_src, chem_src, replay_src, val_arrays = build_phase3_sources(
        args.data_root, args.scale_name, args.length, args.seed
    )
    mix_rng = np.random.default_rng(args.seed + 777)
    replay_ratio = round(1.0 - args.scale_ratio - args.chem_ratio, 6)
    probs = np.array([args.scale_ratio, args.chem_ratio, replay_ratio], dtype=np.float64)
    if np.any(probs < 0) or not math.isclose(float(probs.sum()), 1.0, abs_tol=1e-9):
        raise ValueError("Mixture ratios must be nonnegative and sum to 1.0")

    batch_tokens = args.micro * args.accum * args.length
    if args.resume:
        state = torch.load(local_ckpt, map_location="cpu", weights_only=False, mmap=True)
        step = int(state["step"])
        base_tokens = int(state["base_tokens"])
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        del state
        event_kind = "resume"
    elif args.init_ckpt:
        if local_metrics.exists() or local_ckpt.exists():
            raise FileExistsError("Run already exists in --out; pass --resume.")
        state = torch.load(args.init_ckpt, map_location="cpu", weights_only=False, mmap=True)
        step = int(state["step"])
        base_tokens = int(state["base_tokens"])
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        del state
        event_kind = "initialize_from_ckpt"
    else:
        if local_metrics.exists() or local_ckpt.exists():
            raise FileExistsError("Run already exists in --out; pass --resume.")
        step = int(args.init_step)
        if step > 0:
            base_tokens = int(parent_progress["tokens"]) - step * batch_tokens
        event_kind = "initialize_from_hf"

    raw_model = model
    compiled_model = torch.compile(model)
    tokens = base_tokens + step * batch_tokens
    stop_step = args.stop_step if args.stop_step is not None else args.total_steps
    fresh_start_step = step if event_kind == "initialize_from_hf" and step > 0 else -1

    append_log(
        local_metrics,
        event=event_kind,
        stage=args.out.name,
        parameters=nparams,
        step=step,
        stop_step=stop_step,
        total_steps=args.total_steps,
        base_tokens=base_tokens,
        tokens=tokens,
        batch_tokens=batch_tokens,
        context=args.length,
        micro=args.micro,
        physical_batch=physical_batch,
        accum=args.accum,
        scale_name=args.scale_name,
        scale_ratio=args.scale_ratio,
        chem_ratio=args.chem_ratio,
        replay_ratio=replay_ratio,
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
    )

    if event_kind.startswith("initialize"):
        val_res = validate(compiled_model, val_arrays, args.length, args.micro, args.val_blocks)
        append_log(local_metrics, event="validation", step=step, tokens=tokens, **val_res)

    warmup = args.warmup
    while step < stop_step:
        t0 = time.monotonic()
        if step < warmup:
            lr_scale = (step + 1) / warmup
        else:
            progress = (step - warmup) / max(1, args.total_steps - warmup - 1)
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        if fresh_start_step >= 0 and (step - fresh_start_step) < 50:
            lr_scale *= (step - fresh_start_step + 1) / 50.0
        for g in optim.param_groups:
            g["lr"] = lr_scale * args.lr

        optim.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device="cuda")
        for _ in range(args.accum // group_size):
            inps, tgts = zip(
                *(sample_three_way(scale_src, chem_src, replay_src, args.micro, probs, mix_rng) for _ in range(group_size))
            )
            loss = objective(compiled_model, torch.cat(inps, dim=0), torch.cat(tgts, dim=0))
            (loss / loss_divisor).backward()
            loss_sum += loss.detach() / loss_divisor

        grad = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        step += 1
        tokens = base_tokens + step * batch_tokens

        if step % args.log_every == 0 or step == stop_step:
            elapsed = max(1e-6, time.monotonic() - t0)
            append_log(
                local_metrics,
                event="train",
                step=step,
                tokens=tokens,
                loss=loss_sum.item(),
                grad_norm=grad.item(),
                lr=lr_scale * args.lr,
                tokens_per_s=round(batch_tokens / elapsed, 1),
            )

        if step % args.save_every == 0 or step == stop_step:
            val_res = validate(compiled_model, val_arrays, args.length, args.micro, args.val_blocks)
            append_log(local_metrics, event="validation", step=step, tokens=tokens, **val_res)
            tmp_ckpt = local_ckpt.with_suffix(".partial")
            torch.save(
                {
                    "step": step,
                    "base_tokens": base_tokens,
                    "tokens": tokens,
                    "model": raw_model.state_dict(),
                    "optimizer": optim.state_dict(),
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, local_ckpt)
            hf_dir = export_sharded_hf_local(raw_model, args.parent_hf, args.out, args.out.name, step, tokens)
            for old in args.out.glob("hf-step-*"):
                if old.is_dir() and old.name != hf_dir.name:
                    shutil.rmtree(old)
            append_log(local_metrics, event="checkpoint", step=step, tokens=tokens, hf_dir=hf_dir.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parent-hf", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--scale-name", type=str, default="h100-scale-v2")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--physical-batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=32)
    p.add_argument("--total-steps", type=int, default=11445)
    p.add_argument("--stop-step", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--scale-ratio", type=float, default=0.80)
    p.add_argument("--chem-ratio", type=float, default=0.12)
    p.add_argument("--val-blocks", type=int, default=32)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--init-step", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
