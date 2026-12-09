"""Chemistry bilingual textbook annealing stage (Step 6400 -> 7630) continuing FP32 weights & AdamW state."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import LlamaForCausalLM

from train_h100 import (
    EXPECTED_PARAMS,
    REPLAY_WEIGHTS,
    ShuffledBlockSource,
    append_log,
    export_hf_local,
    objective,
    validate,
    verify_hf_dir,
)


ANNEAL_POOL_WEIGHTS = {
    "chemistry-extension-v2": 0.55,
    "arxiv-computational-chemistry-v1": 0.25,
    "bilingual-chem-textbooks-v1": 0.16,
    "tmqmg-property-reading-v1": 0.04,
}


def build_anneal_sources(data_root, length, seed):
    scale_dir = data_root / "h100-scale-v1"
    scale_bins = sorted(scale_dir.glob("train-*.bin"))
    if not scale_bins:
        raise FileNotFoundError(f"No train-*.bin shards in {scale_dir}")
    scale_arrays = [np.memmap(p, mode="r", dtype="<u2") for p in scale_bins]
    scale_weights = [float(len(a)) for a in scale_arrays]
    base_src = ShuffledBlockSource(scale_arrays, scale_weights, length, seed + 101)

    replay_arrays, replay_weights = [], []
    for name, w in REPLAY_WEIGHTS.items():
        p = data_root / name / "train.bin"
        if not p.is_file():
            raise FileNotFoundError(p)
        replay_arrays.append(np.memmap(p, mode="r", dtype="<u2"))
        replay_weights.append(w)
    replay_src = ShuffledBlockSource(replay_arrays, replay_weights, length, seed + 202)

    chem_arrays, chem_weights = [], []
    for name, w in ANNEAL_POOL_WEIGHTS.items():
        p = data_root / name / "train.bin"
        if not p.is_file():
            raise FileNotFoundError(p)
        chem_arrays.append(np.memmap(p, mode="r", dtype="<u2"))
        chem_weights.append(w)
    chem_src = ShuffledBlockSource(chem_arrays, chem_weights, length, seed + 303)

    vals = {
        "scale_val": np.memmap(scale_dir / "val.bin", mode="r", dtype="<u2"),
        "specialist_val": np.memmap(data_root / "specialist" / "val.bin", mode="r", dtype="<u2"),
        "domain_val": np.memmap(data_root / "domain" / "val.bin", mode="r", dtype="<u2"),
        "chem_ext_val": np.memmap(data_root / "chemistry-extension-v2" / "val.bin", mode="r", dtype="<u2"),
        "arxiv_comp_val": np.memmap(data_root / "arxiv-computational-chemistry-v1" / "val.bin", mode="r", dtype="<u2"),
        "textbooks_val": np.memmap(data_root / "bilingual-chem-textbooks-v1" / "val.bin", mode="r", dtype="<u2"),
        "tmqmg_val": np.memmap(data_root / "tmqmg-property-reading-v1" / "val.bin", mode="r", dtype="<u2"),
    }
    return base_src, replay_src, chem_src, vals


def sample_anneal_micro(base_src, replay_src, chem_src, micro, probs, rng):
    counts = rng.multinomial(micro, probs)
    parts = []
    if counts[0] > 0:
        parts.append(chem_src.sample_batch(int(counts[0])))
    if counts[1] > 0:
        parts.append(base_src.sample_batch(int(counts[1])))
    if counts[2] > 0:
        parts.append(replay_src.sample_batch(int(counts[2])))
    seqs = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    ids = torch.from_numpy(seqs).to("cuda", non_blocking=True)
    return ids[:, :-1], ids[:, 1:]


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
    parent_tokens = int(parent_progress["tokens"])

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

    base_src, replay_src, chem_src, val_arrays = build_anneal_sources(args.data_root, args.length, args.seed)
    mix_rng = np.random.default_rng(args.seed + 999)
    probs = np.array([args.chem_ratio, args.base_ratio, 1.0 - args.chem_ratio - args.base_ratio], dtype=np.float64)
    if np.any(probs < 0) or not math.isclose(float(probs.sum()), 1.0, abs_tol=1e-9):
        raise ValueError("Mixture ratios must be nonnegative and sum to 1.0")

    batch_tokens = args.micro * args.accum * args.length
    if args.resume:
        state = torch.load(local_ckpt, map_location="cpu", weights_only=False, mmap=True)
        step = int(state["step"])
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        del state
        event_kind = "resume"
    else:
        if local_metrics.exists() or local_ckpt.exists():
            raise FileExistsError("Anneal run already exists in --out; pass --resume.")
        state = torch.load(args.init_ckpt, map_location="cpu", weights_only=False, mmap=True)
        step = int(state["step"])
        if state["parent_tokens"] != parent_tokens or state["tokens"] != parent_tokens + step * batch_tokens:
            raise ValueError("Init checkpoint parent_tokens or tokens mismatch")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        del state
        event_kind = "initialize_anneal"

    raw_model = model
    compiled_model = torch.compile(model)
    tokens = parent_tokens + step * batch_tokens

    append_log(
        local_metrics,
        event=event_kind,
        stage=args.out.name,
        parameters=nparams,
        step=step,
        steps=args.steps,
        parent_tokens=parent_tokens,
        tokens=tokens,
        batch_tokens=batch_tokens,
        context=args.length,
        micro=args.micro,
        physical_batch=physical_batch,
        accum=args.accum,
        chem_ratio=args.chem_ratio,
        base_ratio=args.base_ratio,
        replay_ratio=round(1.0 - args.chem_ratio - args.base_ratio, 4),
        anneal_pool_weights=ANNEAL_POOL_WEIGHTS,
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
    )

    if event_kind == "initialize_anneal":
        val_res = validate(compiled_model, val_arrays, args.length, args.micro, args.val_blocks)
        append_log(local_metrics, event="validation", step=step, tokens=tokens, **val_res)

    warmup = args.warmup
    while step < args.steps:
        t0 = time.monotonic()
        if step < warmup:
            lr_scale = (step + 1) / warmup
        else:
            progress = (step - warmup) / max(1, args.steps - warmup - 1)
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for g in optim.param_groups:
            g["lr"] = lr_scale * args.lr

        optim.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device="cuda")
        for _ in range(args.accum // group_size):
            inps, tgts = zip(*(sample_anneal_micro(base_src, replay_src, chem_src, args.micro, probs, mix_rng) for _ in range(group_size)))
            loss = objective(compiled_model, torch.cat(inps, dim=0), torch.cat(tgts, dim=0))
            (loss / loss_divisor).backward()
            loss_sum += loss.detach() / loss_divisor

        grad = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        step += 1
        tokens = parent_tokens + step * batch_tokens

        if step % args.log_every == 0 or step == args.steps:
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

        if step % args.save_every == 0 or step == args.steps:
            val_res = validate(compiled_model, val_arrays, args.length, args.micro, args.val_blocks)
            append_log(local_metrics, event="validation", step=step, tokens=tokens, **val_res)
            tmp_ckpt = local_ckpt.with_suffix(".partial")
            torch.save(
                {
                    "step": step,
                    "parent_tokens": parent_tokens,
                    "tokens": tokens,
                    "model": raw_model.state_dict(),
                    "optimizer": optim.state_dict(),
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, local_ckpt)
            hf_dir = export_hf_local(raw_model, args.parent_hf, args.out, args.out.name, step, tokens)
            for old in args.out.glob("hf-step-*"):
                if old.is_dir() and old.name != hf_dir.name:
                    shutil.rmtree(old)
            append_log(local_metrics, event="checkpoint", step=step, tokens=tokens)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parent-hf", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, help="Starting native .pt checkpoint (e.g. Step 6400)")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--physical-batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=32)
    p.add_argument("--steps", type=int, default=7630)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--chem-ratio", type=float, default=0.40)
    p.add_argument("--base-ratio", type=float, default=0.40)
    p.add_argument("--val-blocks", type=int, default=64)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
