"""Continue from-scratch pretraining of Vectaix-Chem-1B on a high-VRAM BF16 GPU (H100 / G4 Blackwell / A100) with async rclone persistence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import LlamaForCausalLM


EXPECTED_PARAMS = 1_007_514_368
REPLAY_WEIGHTS = {
    "specialist": 0.25,
    "curriculum": 0.15,
    "papers": 0.15,
    "domain": 0.20,
    "stage1": 0.15,
    "extension": 0.10,
}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_hf_dir(hf_dir):
    sums = hf_dir / "SHA256SUMS"
    if not sums.is_file():
        raise FileNotFoundError(sums)
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(None, 1)
        if sha256_file(hf_dir / name) != expected:
            raise ValueError(f"SHA-256 mismatch for {hf_dir / name}")


def rclone_copyto(src, dst):
    subprocess.run(["rclone", "copyto", str(src), str(dst), "--drive-chunk-size", "256M", "--tpslimit", "1"], check=True)


def rclone_copy(src, dst):
    subprocess.run(["rclone", "copy", str(src), str(dst), "--transfers", "1", "--drive-chunk-size", "256M",
                    "--tpslimit", "1"], check=True)


def append_log(local_metrics, **fields):
    row = json.dumps(dict(time=time.time(), **fields), allow_nan=False)
    with local_metrics.open("a", encoding="utf-8") as f:
        f.write(row + "\n")
    print(row, flush=True)


class ShuffledBlockSource:
    def __init__(self, arrays, weights, length, seed):
        self.arrays = []
        self.n_blocks = []
        self.weights = []
        for arr, w in zip(arrays, weights):
            n = (len(arr) - 1) // length
            if n > 0:
                self.arrays.append(arr)
                self.n_blocks.append(n)
                self.weights.append(w)
        total_w = sum(self.weights)
        self.probs = np.array([w / total_w for w in self.weights], dtype=np.float64)
        self.length = length
        self.rng = np.random.default_rng(seed)
        self.epochs = [0] * len(self.arrays)
        self.cursors = [0] * len(self.arrays)
        self.orders = [self._make_order(i, 0) for i in range(len(self.arrays))]

    def _make_order(self, idx, epoch):
        r = np.random.default_rng(int(self.rng.integers(0, 2**31 - 1)) ^ (idx * 1315423911 + epoch))
        return r.permutation(self.n_blocks[idx])

    def draw_blocks(self, count):
        choices = self.rng.choice(len(self.arrays), size=count, p=self.probs)
        blocks = []
        for idx in choices:
            pos = self.cursors[idx]
            if pos >= self.n_blocks[idx]:
                self.epochs[idx] += 1
                self.orders[idx] = self._make_order(idx, self.epochs[idx])
                pos = 0
            blk = int(self.orders[idx][pos])
            self.cursors[idx] = pos + 1
            blocks.append((idx, blk))
        return blocks

    def sample_batch(self, count):
        seqs = np.empty((count, self.length + 1), dtype=np.int64)
        for k, (idx, blk) in enumerate(self.draw_blocks(count)):
            start = blk * self.length
            seqs[k] = self.arrays[idx][start : start + self.length + 1]
        return seqs

    def state_dict(self):
        return {
            "rng_state": self.rng.bit_generator.state,
            "epochs": list(self.epochs),
            "cursors": list(self.cursors),
        }


def restore_sampling(new_src, replay_src, mix_rng, state, metrics):
    # The checkpoint stores cursors but omits the active permutations. Replay only
    # block selections from the original seed, without reading any token arrays.
    segments = []
    for line in metrics.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["event"] in ("initialize", "resume"):
            while segments and segments[-1]["step"] >= row["step"]:
                segments.pop()
            segments.append(row)
    if not segments or segments[0]["step"] != 0:
        raise ValueError("Sampling replay requires the training log from step 0")
    stop = state["step"]
    for index, row in enumerate(segments):
        if row["step"] >= stop:
            break
        end = min(segments[index + 1]["step"], stop) if index + 1 < len(segments) else stop
        for _ in range((end - row["step"]) * row["accum"]):
            count = int(mix_rng.binomial(row["micro"], row["new_ratio"]))
            if count:
                new_src.draw_blocks(count)
            if count < row["micro"]:
                replay_src.draw_blocks(row["micro"] - count)
    if (new_src.state_dict() != state["new_src"] or replay_src.state_dict() != state["replay_src"]
            or mix_rng.bit_generator.state != state["mix_rng"]):
        raise ValueError("Replayed sampling state differs from the checkpoint; verify seed, data and log")


def build_sources(data_root, length, seed):
    scale_dir = data_root / "h100-scale-v1"
    scale_bins = sorted(scale_dir.glob("train-*.bin"))
    if not scale_bins:
        raise FileNotFoundError(f"No train-*.bin shards in {scale_dir}")
    scale_arrays = [np.memmap(p, mode="r", dtype="<u2") for p in scale_bins]
    scale_weights = [float(len(a)) for a in scale_arrays]
    new_src = ShuffledBlockSource(scale_arrays, scale_weights, length, seed)

    replay_arrays = []
    replay_weights = []
    for name, w in REPLAY_WEIGHTS.items():
        p = data_root / name / "train.bin"
        if p.is_file():
            replay_arrays.append(np.memmap(p, mode="r", dtype="<u2"))
            replay_weights.append(w)
    if not replay_arrays:
        raise FileNotFoundError(f"No replay train.bin corpora found under {data_root}")
    replay_src = ShuffledBlockSource(replay_arrays, replay_weights, length, seed + 17)

    vals = {
        "scale_val": np.memmap(scale_dir / "val.bin", mode="r", dtype="<u2"),
        "specialist_val": np.memmap(data_root / "specialist" / "val.bin", mode="r", dtype="<u2"),
        "domain_val": np.memmap(data_root / "domain" / "val.bin", mode="r", dtype="<u2"),
    }
    return new_src, replay_src, vals


def sample_mixed_micro(new_src, replay_src, micro, new_ratio, rng):
    n_new = int(rng.binomial(micro, new_ratio))
    n_rep = micro - n_new
    parts = []
    if n_new > 0:
        parts.append(new_src.sample_batch(n_new))
    if n_rep > 0:
        parts.append(replay_src.sample_batch(n_rep))
    seqs = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    ids = torch.from_numpy(seqs).to("cuda", non_blocking=True)
    return ids[:, :-1], ids[:, 1:]


def objective(model, inputs, targets):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(inputs, use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), targets.reshape(-1))


@torch.inference_mode()
def validate(model, val_arrays, length, micro, max_blocks):
    model.eval()
    results = {}
    for name, data in val_arrays.items():
        n = (len(data) - 1) // length
        indices = np.linspace(0, n - 1, min(max_blocks, n), dtype=int)
        losses = []
        for i in range(0, len(indices), micro):
            subset = indices[i : i + micro]
            starts = subset[:, None] * length
            pos = starts + np.arange(length + 1)
            ids = torch.from_numpy(data[pos].astype(np.int64)).to("cuda", non_blocking=True)
            loss = objective(model, ids[:, :-1], ids[:, 1:])
            losses.extend([loss.item()] * len(subset))
        results[name] = float(np.mean(losses))
    model.train()
    return results


def export_hf_local(raw_model, parent_hf, out_dir, stage_name, step, tokens):
    target = out_dir / f"hf-step-{step:06d}"
    tmp = out_dir / f"hf-step-{step:06d}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    weights = {
        k: v.detach().to("cpu", torch.bfloat16).contiguous()
        for k, v in raw_model.state_dict().items()
        if k != "lm_head.weight"
    }
    save_file(weights, tmp / "model.safetensors", metadata={"format": "pt"})
    for name in ("tokenizer.json", "special_tokens_map.json", "generation_config.json", "tokenizer_config.json", "config.json"):
        shutil.copyfile(parent_hf / name, tmp / name)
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


def upload_checkpoint_bundle(rclone_out, metrics_snap, ckpt_snap, hf_dir):
    rclone_copyto(metrics_snap, f"{rclone_out}/metrics.jsonl")
    rclone_copyto(ckpt_snap, f"{rclone_out}/latest.pt")
    rclone_copy(hf_dir, f"{rclone_out}/{hf_dir.name}")


def train(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16-capable GPU is required.")
    gradient_batch = args.gradient_microbatch if args.gradient_microbatch is not None else args.micro
    if gradient_batch < 1 or args.micro % gradient_batch:
        raise ValueError("Gradient microbatch must be a positive divisor of the sampler microbatch")
    physical_batch = args.physical_batch if args.physical_batch is not None else args.micro
    if physical_batch < args.micro or physical_batch % args.micro or (args.accum * args.micro) % physical_batch:
        raise ValueError("Physical batch must be a multiple of --micro and divide --micro * --accum")
    if physical_batch > args.micro and gradient_batch != args.micro:
        raise ValueError("Cannot combine --physical-batch > --micro with --gradient-microbatch < --micro")
    group_size = physical_batch // args.micro
    loss_divisor = (args.accum // group_size) * (args.micro // gradient_batch)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    args.out.mkdir(parents=True, exist_ok=True)
    local_metrics = args.out / "metrics.jsonl"
    local_ckpt = args.out / "latest.pt"
    rclone_out = args.rclone_out.rstrip("/") if args.rclone_out else None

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

    new_src, replay_src, val_arrays = build_sources(args.data_root, args.length, args.seed)
    mix_rng = np.random.default_rng(args.seed + 99)

    step = 0
    resumed = False
    if args.resume:
        for path in (local_ckpt, local_metrics):
            if not path.is_file() and rclone_out:
                rclone_copyto(f"{rclone_out}/{path.name}", path)
            if not path.is_file():
                raise FileNotFoundError(path)
        state = torch.load(local_ckpt, map_location="cpu", weights_only=False, mmap=True)
        step = int(state["step"])
        if (state["parent_tokens"] != parent_tokens or
                state["tokens"] != parent_tokens + step * args.micro * args.accum * args.length):
            raise ValueError("Parent or token budget differs from the checkpoint")
        restore_sampling(new_src, replay_src, mix_rng, state, local_metrics)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        del state
        resumed = True
    elif local_metrics.exists() or local_ckpt.exists():
        raise FileExistsError("Run already exists in --out; pass --resume to continue.")

    if args.activation_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    raw_model = model
    compiled_model = torch.compile(model)
    uploader = ThreadPoolExecutor(max_workers=1) if rclone_out else None
    upload_future = None

    def sync_metrics_if_idle():
        if uploader is None:
            return
        if upload_future is not None:
            if not upload_future.done():
                return
            upload_future.result()
        snap = args.out / "metrics.sync.jsonl"
        shutil.copyfile(local_metrics, snap)
        return uploader.submit(rclone_copyto, snap, f"{rclone_out}/metrics.jsonl")

    batch_tokens = args.micro * args.accum * args.length
    stop_at = args.stop_at_step if args.stop_at_step is not None else args.steps
    if not step <= stop_at <= args.steps:
        raise ValueError("Stop step must be between the recovered step and the schedule horizon")
    append_log(
        local_metrics,
        event="resume" if resumed else "initialize",
        stage=args.out.name,
        parameters=nparams,
        step=step,
        steps=args.steps,
        stop_at_step=stop_at,
        activation_checkpointing=args.activation_checkpointing,
        gradient_microbatch=gradient_batch,
        parent_tokens=parent_tokens,
        batch_tokens=batch_tokens,
        context=args.length,
        micro=args.micro,
        physical_batch=physical_batch,
        accum=args.accum,
        new_ratio=args.new_ratio,
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
    )

    if step == 0:
        val_res = validate(compiled_model, val_arrays, args.length, args.micro, args.val_blocks)
        append_log(local_metrics, event="validation", step=0, tokens=parent_tokens, **val_res)
        upload_future = sync_metrics_if_idle()

    warmup = args.warmup
    while step < stop_at:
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
        if group_size > 1:
            for _ in range(args.accum // group_size):
                inps, tgts = zip(*(sample_mixed_micro(new_src, replay_src, args.micro, args.new_ratio, mix_rng) for _ in range(group_size)))
                loss = objective(compiled_model, torch.cat(inps, dim=0), torch.cat(tgts, dim=0))
                (loss / loss_divisor).backward()
                loss_sum += loss.detach() / loss_divisor
        else:
            for _ in range(args.accum):
                inp, tgt = sample_mixed_micro(new_src, replay_src, args.micro, args.new_ratio, mix_rng)
                for inputs, targets in zip(inp.split(gradient_batch), tgt.split(gradient_batch), strict=True):
                    loss = objective(compiled_model, inputs, targets)
                    (loss / loss_divisor).backward()
                    loss_sum += loss.detach() / loss_divisor

        grad = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        step += 1
        tokens = parent_tokens + step * batch_tokens

        if step <= 5 or step % args.log_every == 0 or step == stop_at:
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
            fut = sync_metrics_if_idle()
            if fut is not None:
                upload_future = fut

        if step % args.save_every == 0 or step == stop_at:
            val_res = validate(compiled_model, val_arrays, args.length, args.micro, args.val_blocks)
            append_log(local_metrics, event="validation", step=step, tokens=tokens, **val_res)
            if upload_future is not None:
                upload_future.result()
            tmp_ckpt = local_ckpt.with_suffix(".partial")
            torch.save(
                {
                    "step": step,
                    "parent_tokens": parent_tokens,
                    "tokens": tokens,
                    "model": raw_model.state_dict(),
                    "optimizer": optim.state_dict(),
                    "new_src": new_src.state_dict(),
                    "replay_src": replay_src.state_dict(),
                    "mix_rng": mix_rng.bit_generator.state,
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, local_ckpt)
            hf_dir = export_hf_local(raw_model, args.parent_hf, args.out, args.out.name, step, tokens)
            for old in args.out.glob("hf-step-*"):
                if old.is_dir() and old.name != hf_dir.name:
                    shutil.rmtree(old)
            append_log(local_metrics, event="checkpoint", step=step, tokens=tokens)
            if uploader is not None:
                metrics_snap = args.out / "metrics.ckpt.jsonl"
                ckpt_snap = args.out / "latest.sync.pt"
                shutil.copyfile(local_metrics, metrics_snap)
                shutil.copyfile(local_ckpt, ckpt_snap)
                upload_future = uploader.submit(upload_checkpoint_bundle, rclone_out, metrics_snap, ckpt_snap, hf_dir)

    if upload_future is not None:
        upload_future.result()
    if uploader is not None:
        rclone_copyto(local_metrics, f"{rclone_out}/metrics.jsonl")
        uploader.shutdown(wait=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parent-hf", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rclone-out")
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--micro", type=int, default=16)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--steps", type=int, default=7630)
    p.add_argument("--stop-at-step", type=int, help="Save and stop at this update within the full learning-rate schedule")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--new-ratio", type=float, default=0.80)
    p.add_argument("--val-blocks", type=int, default=64)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--activation-checkpointing", action="store_true",
                   help="Recompute intermediate activations during backpropagation to reduce GPU memory usage")
    p.add_argument("--gradient-microbatch", type=int,
                   help="Split each sampled microbatch into equal groups for gradient accumulation")
    p.add_argument("--physical-batch", type=int,
                   help="Concatenate multiple logical microbatches into a single forward/backward pass")
    train(p.parse_args())
