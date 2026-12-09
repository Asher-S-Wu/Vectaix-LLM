"""Continue from-scratch pretraining of Vectaix-Chem-1B on a Colab TPU (v5e1 / v6e1) with async rclone persistence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch
from safetensors import safe_open
from safetensors.torch import save_file


LAYERS = 26
D = 1792
HEAD = 128
EXPECTED_PARAMS = 1_007_514_368
NAMES = {
    "q": "self_attn.q_proj",
    "k": "self_attn.k_proj",
    "v": "self_attn.v_proj",
    "o": "self_attn.o_proj",
    "gate": "mlp.gate_proj",
    "up": "mlp.up_proj",
    "down": "mlp.down_proj",
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
}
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


def rclone_exists(remote_file):
    res = subprocess.run(["rclone", "lsf", str(remote_file)], capture_output=True, text=True)
    return res.returncode == 0 and bool(res.stdout.strip())


def rclone_copyto(src, dst):
    subprocess.run(["rclone", "copyto", str(src), str(dst), "--drive-chunk-size", "64M"], check=True)


def rclone_copy(src, dst):
    subprocess.run(["rclone", "copy", str(src), str(dst), "--transfers", "4", "--drive-chunk-size", "64M"], check=True)


def append_log(local_metrics, **fields):
    row = json.dumps(dict(time=time.time(), **fields), allow_nan=False)
    with local_metrics.open("a", encoding="utf-8") as f:
        f.write(row + "\n")
    print(row, flush=True)


def load_parent(path):
    expected = {line.split(None, 1)[1]: line[:64] for line in (path / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if line.strip()}
    if any(sha256_file(path / name) != value for name, value in expected.items()):
        raise ValueError("Parent export SHA-256 mismatch")
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as store:
        def value(name):
            return store.get_tensor(name).float().numpy()

        params = {
            "embed": jnp.asarray(value("model.embed_tokens.weight")),
            "norm": jnp.asarray(value("model.norm.weight")),
            "layers": {},
        }
        for key, name in NAMES.items():
            a = np.stack([value(f"model.layers.{i}.{name}.weight") for i in range(LAYERS)])
            params["layers"][key] = jnp.asarray(a).block_until_ready()
    if sum(x.size for x in jax.tree.leaves(params)) != EXPECTED_PARAMS:
        raise ValueError("Unexpected model parameter count")
    return params


def normalize(x, scale):
    f = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(f * f, axis=-1, keepdims=True) + 1e-5)
    return (f * inv).astype(jnp.bfloat16) * scale.astype(jnp.bfloat16)


def project(x, weight):
    return x @ weight.astype(jnp.bfloat16).T


def forward(params, input_ids):
    batch, length = input_ids.shape
    freq = 1.0 / (10000.0 ** (jnp.arange(0, HEAD, 2, dtype=jnp.float32) / HEAD))
    phase = jnp.arange(length, dtype=jnp.float32)[:, None] * freq[None, :]
    cos = jnp.cos(phase).astype(jnp.bfloat16)[None, :, None, :]
    sin = jnp.sin(phase).astype(jnp.bfloat16)[None, :, None, :]

    def rotate(x):
        left, right = jnp.split(x, 2, axis=-1)
        return jnp.concatenate((left * cos - right * sin, right * cos + left * sin), axis=-1)

    def layer(x, w):
        h = normalize(x, w["attn_norm"])
        q = rotate(project(h, w["q"]).reshape(batch, length, 14, HEAD))
        k = rotate(project(h, w["k"]).reshape(batch, length, 2, HEAD))
        v = project(h, w["v"]).reshape(batch, length, 2, HEAD)
        attended = jax.nn.dot_product_attention(q, k, v, is_causal=True, implementation="xla")
        x = x + project(attended.reshape(batch, length, D), w["o"])
        h = normalize(x, w["ffn_norm"])
        x = x + project(jax.nn.silu(project(h, w["gate"])) * project(h, w["up"]), w["down"])
        return x, None

    x = params["embed"][input_ids].astype(jnp.bfloat16)
    x, _ = jax.lax.scan(jax.checkpoint(layer), x, params["layers"])
    return project(normalize(x, params["norm"]), params["embed"]).astype(jnp.float32)


def objective(params, tokens):
    logits = forward(params, tokens[:, :-1])
    return optax.softmax_cross_entropy_with_integer_labels(logits, tokens[:, 1:]).mean()


def export_hf_local(params, parent, out_dir, stage_name, step, tokens):
    final = out_dir / f"hf-step-{step:06d}"
    tmp = out_dir / f"hf-step-{step:06d}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    def tensor(array):
        return torch.from_numpy(np.array(jax.device_get(array), copy=True)).to(torch.bfloat16)

    state = {
        "model.embed_tokens.weight": tensor(params["embed"]),
        "model.norm.weight": tensor(params["norm"]),
    }
    for key, name in NAMES.items():
        host = np.asarray(jax.device_get(params["layers"][key]))
        for i in range(LAYERS):
            state[f"model.layers.{i}.{name}.weight"] = torch.tensor(host[i], dtype=torch.bfloat16)
    save_file(state, tmp / "model.safetensors", metadata={"format": "pt"})
    for name in ("tokenizer.json", "special_tokens_map.json", "generation_config.json", "tokenizer_config.json", "config.json"):
        shutil.copyfile(parent / name, tmp / name)
    (tmp / "progress.json").write_text(
        json.dumps({"stage": stage_name, "device": jax.devices()[0].device_kind, "step": step, "tokens": tokens}),
        encoding="utf-8",
    )
    lines = [
        f"{sha256_file(p)}  {p.name}\n"
        for p in sorted(f for f in tmp.iterdir() if f.is_file() and f.name != "SHA256SUMS")
    ]
    (tmp / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return final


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

    def sample_batch(self, count):
        choices = self.rng.choice(len(self.arrays), size=count, p=self.probs)
        seqs = np.empty((count, self.length + 1), dtype=np.int32)
        for k, idx in enumerate(choices):
            pos = self.cursors[idx]
            if pos >= self.n_blocks[idx]:
                self.epochs[idx] += 1
                self.orders[idx] = self._make_order(idx, self.epochs[idx])
                pos = 0
            blk = int(self.orders[idx][pos])
            self.cursors[idx] = pos + 1
            start = blk * self.length
            seqs[k] = self.arrays[idx][start : start + self.length + 1]
        return seqs

    def state_dict(self):
        return {
            "rng_state": self.rng.bit_generator.state,
            "epochs": list(self.epochs),
            "cursors": list(self.cursors),
        }

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state["rng_state"]
        self.epochs = list(state["epochs"])
        self.cursors = list(state["cursors"])
        self.orders = [self._make_order(i, e) for i, e in enumerate(self.epochs)]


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


def sample_step_batch(new_src, replay_src, accum, micro, new_ratio, rng):
    total = accum * micro
    n_new = int(rng.binomial(total, new_ratio))
    n_rep = total - n_new
    parts = []
    if n_new > 0:
        parts.append(new_src.sample_batch(n_new))
    if n_rep > 0:
        parts.append(replay_src.sample_batch(n_rep))
    seqs = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    rng.shuffle(seqs, axis=0)
    return seqs.reshape(accum, micro, -1)


def upload_checkpoint_bundle(rclone_out, metrics_snap, ckpt_snap, hf_dir):
    rclone_copyto(metrics_snap, f"{rclone_out}/metrics.jsonl")
    rclone_copyto(ckpt_snap, f"{rclone_out}/latest.pkl")
    rclone_copy(hf_dir, f"{rclone_out}/{hf_dir.name}")


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    local_metrics = args.out / "metrics.jsonl"
    local_ckpt = args.out / "latest.pkl"
    rclone_out = args.rclone_out.rstrip("/") if args.rclone_out else None

    schedule = optax.warmup_cosine_decay_schedule(0.0, args.lr, args.warmup, args.steps, end_value=args.lr * 0.1)
    optimizer = optax.adafactor(
        learning_rate=schedule,
        multiply_by_parameter_scale=False,
        clipping_threshold=1.0,
        momentum=None,
        weight_decay_rate=0.0,
        factored=True,
    )

    new_src, replay_src, val_arrays = build_sources(args.data_root, args.length, args.seed)
    mix_rng = np.random.default_rng(args.seed + 99)

    step = 0
    resumed = False
    if args.resume:
        if not local_ckpt.is_file() and rclone_out and rclone_exists(f"{rclone_out}/latest.pkl"):
            rclone_copyto(f"{rclone_out}/latest.pkl", local_ckpt)
            if not local_metrics.is_file() and rclone_exists(f"{rclone_out}/metrics.jsonl"):
                rclone_copyto(f"{rclone_out}/metrics.jsonl", local_metrics)
        if local_ckpt.is_file():
            with local_ckpt.open("rb") as stream:
                state = pickle.load(stream)
            params, opt = jax.device_put((state["params"], state["opt"]))
            step = int(state["step"])
            parent_tokens = int(state["parent_tokens"])
            new_src.load_state_dict(state["new_src"])
            replay_src.load_state_dict(state["replay_src"])
            mix_rng.bit_generator.state = state["mix_rng"]
            del state
            resumed = True
    elif local_metrics.exists() or local_ckpt.exists():
        raise FileExistsError("Run already exists in --out; pass --resume to continue.")

    if not resumed:
        params = load_parent(args.parent_hf)
        parent_tokens = int(json.loads((args.parent_hf / "progress.json").read_text(encoding="utf-8"))["tokens"])
        opt = optimizer.init(params)

    accum = args.accum

    def update(p, opt_state, batch_micros):
        def body(carry, micro_batch):
            acc_loss, acc_grads = carry
            loss, grads = jax.value_and_grad(objective)(p, micro_batch)
            return (acc_loss + loss / accum, jax.tree.map(jnp.add, acc_grads, grads)), None

        init_grads = jax.tree.map(jnp.zeros_like, p)
        (mean_loss, sum_grads), _ = jax.lax.scan(body, (jnp.float32(0.0), init_grads), batch_micros)
        mean_grads = jax.tree.map(lambda g: g / accum, sum_grads)
        changes, new_opt_state = optimizer.update(mean_grads, opt_state, p)
        return optax.apply_updates(p, changes), new_opt_state, mean_loss

    train_step = jax.jit(update, donate_argnums=(0, 1))
    val_step = jax.jit(objective)

    def validate():
        scores = {}
        n_batches = max(1, args.val_blocks // args.micro)
        total_blocks = n_batches * args.micro
        for name, data in val_arrays.items():
            n = (len(data) - 1) // args.length
            idx = np.linspace(0, n - 1, min(total_blocks, n), dtype=int)
            if len(idx) < total_blocks:
                idx = np.resize(idx, total_blocks)
            losses = []
            for j in np.split(idx, n_batches):
                seqs = np.asarray(data[(j[:, None] * args.length) + np.arange(args.length + 1)], dtype=np.int32)
                losses.append(float(val_step(params, seqs)))
            scores[name] = float(np.mean(losses))
        return scores

    uploader = ThreadPoolExecutor(max_workers=1) if rclone_out else None
    upload_future = None

    def sync_metrics_if_idle():
        if uploader is None:
            return None
        if upload_future is not None and not upload_future.done():
            return None
        snap = args.out / "metrics.sync.jsonl"
        shutil.copyfile(local_metrics, snap)
        return uploader.submit(rclone_copyto, snap, f"{rclone_out}/metrics.jsonl")

    batch_tokens = args.micro * args.accum * args.length
    append_log(
        local_metrics,
        event="resume" if resumed else "initialize",
        stage=args.out.name,
        parameters=EXPECTED_PARAMS,
        step=step,
        steps=args.steps,
        parent_tokens=parent_tokens,
        batch_tokens=batch_tokens,
        context=args.length,
        micro=args.micro,
        accum=args.accum,
        new_ratio=args.new_ratio,
        device=str(jax.devices()[0]),
        device_kind=jax.devices()[0].device_kind,
        jax=jax.__version__,
        optax=optax.__version__,
    )

    if step == 0:
        val_res = validate()
        append_log(local_metrics, event="validation", step=0, tokens=parent_tokens, **val_res)
        upload_future = sync_metrics_if_idle()

    while step < args.steps:
        t0 = time.monotonic()
        batch_micros = sample_step_batch(new_src, replay_src, args.accum, args.micro, args.new_ratio, mix_rng)
        params, opt, loss = train_step(params, opt, batch_micros)
        loss_val = float(loss)
        step += 1
        tokens = parent_tokens + step * batch_tokens

        if step <= 5 or step % args.log_every == 0 or step == args.steps:
            elapsed = max(1e-6, time.monotonic() - t0)
            append_log(
                local_metrics,
                event="train",
                step=step,
                tokens=tokens,
                loss=loss_val,
                lr=float(schedule(step - 1)),
                tokens_per_s=round(batch_tokens / elapsed, 1),
            )
            fut = sync_metrics_if_idle()
            if fut is not None:
                upload_future = fut

        if step % args.save_every == 0 or step == args.steps:
            val_res = validate()
            append_log(local_metrics, event="validation", step=step, tokens=tokens, **val_res)
            if upload_future is not None:
                upload_future.result()
            tmp_ckpt = local_ckpt.with_suffix(".partial")
            with tmp_ckpt.open("wb") as stream:
                pickle.dump(
                    {
                        "step": step,
                        "parent_tokens": parent_tokens,
                        "tokens": tokens,
                        "params": jax.device_get(params),
                        "opt": jax.device_get(opt),
                        "new_src": new_src.state_dict(),
                        "replay_src": replay_src.state_dict(),
                        "mix_rng": mix_rng.bit_generator.state,
                    },
                    stream,
                    protocol=5,
                )
            os.replace(tmp_ckpt, local_ckpt)
            hf_dir = export_hf_local(params, args.parent_hf, args.out, args.out.name, step, tokens)
            for old in args.out.glob("hf-step-*"):
                if old.is_dir() and old.name != hf_dir.name:
                    shutil.rmtree(old)
            append_log(local_metrics, event="checkpoint", step=step, tokens=tokens)
            if uploader is not None:
                metrics_snap = args.out / "metrics.ckpt.jsonl"
                ckpt_snap = args.out / "latest.sync.pkl"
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
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--accum", type=int, default=16)
    p.add_argument("--steps", type=int, default=7630)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--new-ratio", type=float, default=0.80)
    p.add_argument("--val-blocks", type=int, default=64)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
