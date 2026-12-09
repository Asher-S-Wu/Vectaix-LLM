"""Full-parameter chemistry Continual Pretraining (CPT) for Vectaix C1 (Qwen3.5 0.8B / 4B / 9B)."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from c1.config import chunked_causal_lm_loss, export_verified_c1_hf

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Balanced high-purity chemistry CPT mix + 12% bilingual STEM anti-forgetting anchor
CPT_WEIGHTS = {
    "bilingual_textbooks": 0.22,
    "chemistry-extension-v2": 0.20,
    "arxiv-computational-chemistry-v1": 0.12,
    "specialist": 0.10,
    "domain": 0.08,
    "papers": 0.08,
    "curriculum": 0.05,
    "tmqmg-property-reading-v1": 0.03,
    "bilingual_replay": 0.12,
}


class U4BlockSource:
    """Random contiguous block sampler over uint32 (<u4) Qwen3.5 token memmaps."""

    def __init__(self, arrays: list[np.ndarray], weights: list[float], length: int, seed: int):
        self.arrays = arrays
        w = np.asarray(weights, dtype=np.float64)
        self.probs = w / w.sum()
        self.length = length
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        idxs = self.rng.choice(len(self.arrays), size=batch_size, p=self.probs)
        seqs = np.empty((batch_size, self.length + 1), dtype=np.int64)
        for i, arr_idx in enumerate(idxs):
            arr = self.arrays[int(arr_idx)]
            hi = len(arr) - self.length - 1
            if hi <= 0:
                raise ValueError(f"Pool {arr_idx} too short ({len(arr)}) for length {self.length}")
            pos = int(self.rng.integers(0, hi))
            seqs[i] = arr[pos : pos + self.length + 1].astype(np.int64)
        t = torch.from_numpy(seqs).to("cuda", non_blocking=True)
        return t[:, :-1], t[:, 1:]


@torch.inference_mode()
def validate_panels(model, val_arrays: dict[str, np.ndarray], length: int, batch_size: int, max_blocks: int = 24):
    model.eval()
    results = {}
    for name, arr in val_arrays.items():
        n_blocks = min(max_blocks, (len(arr) - 1) // length)
        if n_blocks <= 0:
            continue
        loss_sum = 0.0
        tok_sum = 0
        for start in range(0, n_blocks, batch_size):
            end = min(n_blocks, start + batch_size)
            bsz = end - start
            seqs = np.empty((bsz, length + 1), dtype=np.int64)
            for j, b in enumerate(range(start, end)):
                off = b * length
                seqs[j] = arr[off : off + length + 1].astype(np.int64)
            t = torch.from_numpy(seqs).to("cuda")
            inp, tgt = t[:, :-1], t[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss_mean, n_tok = chunked_causal_lm_loss(model, inp, tgt, shift=False, chunk_size=1024)
            loss_sum += float(loss_mean.item()) * n_tok
            tok_sum += n_tok
        results[name] = round(loss_sum / max(1, tok_sum), 4)
    model.train()
    return results


def append_log(path: Path, **row):
    row = {"time": round(time.time(), 2), **row}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-repo", type=str, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--accum", type=int, default=32)
    p.add_argument("--target-tokens", type=int, default=420_000_000)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--optim", choices=("adamw", "adamw8bit"), default="adamw")
    p.add_argument("--save-every", type=int, default=400)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--val-blocks", type=int, default=24)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--drive-ckpt-dir", type=Path, default=None)
    args = p.parse_args()

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 GPU required")

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / "metrics.jsonl"
    ckpt_path = args.out / "latest.pt"

    tokenizer = AutoTokenizer.from_pretrained(args.base_repo)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_repo,
        dtype=torch.bfloat16,
    ).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    nparams = sum(x.numel() for x in model.parameters())
    print(f"[c1-cpt] Loaded {args.base_repo} ({type(model).__name__}) params={nparams:,} optim={args.optim}", flush=True)

    train_arrays, train_weights, val_arrays = [], [], {}
    for name, w in CPT_WEIGHTS.items():
        tp = args.data_root / name / "train.bin"
        vp = args.data_root / name / "val.bin"
        if not tp.is_file():
            raise FileNotFoundError(tp)
        train_arrays.append(np.memmap(tp, mode="r", dtype="<u4"))
        train_weights.append(w)
        if vp.is_file():
            val_arrays[name] = np.memmap(vp, mode="r", dtype="<u4")

    source = U4BlockSource(train_arrays, train_weights, args.length, args.seed)
    batch_tokens = args.micro * args.accum * args.length
    total_steps = max(1, math.ceil(args.target_tokens / batch_tokens))
    warmup_steps = max(20, int(total_steps * args.warmup_ratio))

    groups = [
        {"params": [x for x in model.parameters() if x.requires_grad and x.ndim >= 2], "weight_decay": 0.1},
        {"params": [x for x in model.parameters() if x.requires_grad and x.ndim < 2], "weight_decay": 0.0},
    ]
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        optim = bnb.optim.AdamW8bit(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    else:
        optim = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    step = 0
    if args.resume and ckpt_path.is_file():
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        step = int(st["step"])
        model.load_state_dict(st["model"])
        optim.load_state_dict(st["optimizer"])
        del st
        append_log(metrics_path, event="resume", base_repo=args.base_repo, step=step, total_steps=total_steps, tokens=step * batch_tokens)
    else:
        append_log(
            metrics_path,
            event="init",
            base_repo=args.base_repo,
            parameters=nparams,
            total_steps=total_steps,
            batch_tokens=batch_tokens,
            target_tokens=total_steps * batch_tokens,
            lr=args.lr,
            optim=args.optim,
            device=torch.cuda.get_device_name(0),
        )
        v0 = validate_panels(model, val_arrays, args.length, args.micro, args.val_blocks)
        append_log(metrics_path, event="validation", step=0, tokens=0, **v0)

    while step < total_steps:
        t0 = time.monotonic()
        if step < warmup_steps:
            lr_scale = (step + 1) / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in optim.param_groups:
            g["lr"] = lr_scale * args.lr

        optim.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device="cuda")
        for _ in range(args.accum):
            inp, tgt = source.sample_batch(args.micro)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = chunked_causal_lm_loss(model, inp, tgt, shift=False, chunk_size=1024)
            (loss / args.accum).backward()
            loss_sum += loss.detach() / args.accum

        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        step += 1
        tokens = step * batch_tokens

        if step % args.log_every == 0 or step == total_steps:
            elapsed = max(1e-6, time.monotonic() - t0)
            append_log(
                metrics_path,
                event="train",
                step=step,
                tokens=tokens,
                loss=round(float(loss_sum.item()), 4),
                grad=round(float(grad.item()), 4),
                lr=lr_scale * args.lr,
                tok_s=round(batch_tokens / elapsed, 1),
            )

        if step % args.save_every == 0 or step == total_steps:
            vr = validate_panels(model, val_arrays, args.length, args.micro, args.val_blocks)
            append_log(metrics_path, event="validation", step=step, tokens=tokens, **vr)
            tmp_pt = ckpt_path.with_suffix(".partial")
            torch.save({"step": step, "tokens": tokens, "model": model.state_dict(), "optimizer": optim.state_dict()}, tmp_pt)
            os.replace(tmp_pt, ckpt_path)
            if args.drive_ckpt_dir is not None and step < total_steps:
                args.drive_ckpt_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(ckpt_path), str(args.drive_ckpt_dir / "latest.pt.tmp"))
                os.replace(str(args.drive_ckpt_dir / "latest.pt.tmp"), str(args.drive_ckpt_dir / "latest.pt"))
                shutil.copy2(str(metrics_path), str(args.drive_ckpt_dir / "metrics.jsonl"))
                os.sync()
                append_log(metrics_path, event="drive_ckpt_sync", step=step, tokens=tokens)
            hf_dir = export_verified_c1_hf(
                model,
                tokenizer,
                args.out / f"hf-step-{step:06d}",
                meta={
                    "stage": "cpt",
                    "base_repo": args.base_repo,
                    "step": step,
                    "tokens": tokens,
                    "val": vr,
                    "device": torch.cuda.get_device_name(0),
                },
            )
            for old in args.out.glob("hf-step-*"):
                if old.is_dir() and old.name != hf_dir.name:
                    shutil.rmtree(old)
            append_log(metrics_path, event="checkpoint", step=step, tokens=tokens, hf_dir=hf_dir.name)


if __name__ == "__main__":
    main()
