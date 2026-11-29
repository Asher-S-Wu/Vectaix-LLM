"""Random-initialized dense pretraining on a single Colab GPU."""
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
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def batches(data, indices, length, device):
    starts = np.asarray(indices)[:, None] * length
    positions = starts + np.arange(length + 1)
    ids = torch.from_numpy(data[positions].astype(np.int64)).to(device)
    return ids[:, :-1], ids[:, 1:]


def objective(model, inputs, targets, dtype):
    with torch.autocast(inputs.device.type, dtype=dtype, enabled=inputs.is_cuda):
        logits = model(inputs, use_cache=False).logits
        return torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), targets.reshape(-1))


def log(path, **metrics):
    row = json.dumps(dict(time=time.time(), **metrics), allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(row + "\n")
    print(row, flush=True)


@torch.inference_mode()
def validate(model, data, length, micro, device, dtype, max_blocks):
    model.eval()
    n = (len(data) - 1) // length
    indices = np.linspace(0, n-1, min(max_blocks, n), dtype=int)
    losses = []
    for i in range(0, len(indices), micro):
        subset = indices[i:i+micro]
        loss = objective(model, *batches(data, subset, length, device), dtype)
        losses.extend([loss.item()] * len(subset))
    model.train()
    return float(np.mean(losses))


def save_export(model, tokenizer, out, step, tokens):
    target = out / f"hf-step-{step:06}"
    if target.exists():
        return
    temp = out / (target.name + ".partial")
    temp.mkdir(exist_ok=True)
    weights = {k: v.detach().to("cpu", torch.bfloat16) for k, v in model.state_dict().items()}
    # Preserve tied input/output weights when serializing safetensors.
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    model.save_pretrained(temp, state_dict=weights, safe_serialization=True)
    tokenizer.save_pretrained(temp)
    (temp / "progress.json").write_text(json.dumps(dict(step=step, tokens=tokens)), encoding="utf-8")
    temp.rename(target)


def train(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    device = torch.device("cpu" if a.smoke else a.device)
    dtype = torch.bfloat16
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The training profile requires a BF16-capable GPU.")
    manifest = json.loads((a.data / "manifest.json").read_text(encoding="utf-8"))
    for name in ("train.bin", "val.bin", "tokenizer.json"):
        with (a.data / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"Corpus digest mismatch: {name}")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(a.data / "tokenizer.json"), bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>", model_max_length=2048, model_input_names=["input_ids", "attention_mask"])
    config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=64 if a.smoke else 1792, intermediate_size=160 if a.smoke else 5632,
                         num_hidden_layers=2 if a.smoke else 26, num_attention_heads=4 if a.smoke else 14,
                         num_key_value_heads=2, max_position_embeddings=2048, tie_word_embeddings=True,
                         rms_norm_eps=1e-5, rope_theta=10000, attention_dropout=0.0, use_cache=True,
                         bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
                         pad_token_id=tokenizer.pad_token_id, initializer_range=0.02)
    config._attn_implementation = "sdpa"
    model = LlamaForCausalLM(config).to(device)
    if a.activation_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    nparams = sum(p.numel() for p in model.parameters())
    if not a.smoke and not 0.98e9 < nparams < 1.05e9:
        raise ValueError(nparams)
    train_set, val = [np.memmap(a.data / name, mode="r", dtype="<u2") for name in ("train.bin", "val.bin")]
    length, micro, accum = a.length, a.micro, a.accum
    blocks = (len(train_set) - 1) // length
    per_epoch = blocks // (micro * accum)
    steps = min(per_epoch * a.epochs, a.steps) if a.steps else per_epoch * a.epochs
    if steps < 1 or len(val) <= length:
        raise ValueError("The corpus is too small for the configured batch.")
    if a.smoke or a.optimizer == "adamw":
        optimizer_type = torch.optim.AdamW
    else:
        from bitsandbytes.optim import AdamW8bit
        optimizer_type = AdamW8bit
    groups = [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.1},
              {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}]
    optim = optimizer_type(groups, lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    signature = dict(data=manifest["sha256"], seed=a.seed, length=length, micro=micro, accum=accum,
                     steps=steps, lr=a.lr, nparams=nparams, optimizer=optimizer_type.__name__, val_blocks=a.val_blocks)
    a.out.mkdir(parents=True, exist_ok=True)
    metrics = a.out / "metrics.jsonl"
    checkpoint = a.out / "latest.pt"
    step = 0
    parent_tokens = 0
    if a.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Training schedule or corpus differs from checkpoint.")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        step = state["step"]
        parent_tokens = state["parent_tokens"]
        del state
    elif metrics.exists() or checkpoint.exists():
        raise FileExistsError("Run already exists. Choose a new run or pass --resume.")
    elif a.parent:
        state = torch.load(a.parent, map_location="cpu", weights_only=False, mmap=True)
        previous = state["signature"]
        if previous["data"]["tokenizer.json"] != signature["data"]["tokenizer.json"] or previous["nparams"] != nparams:
            raise ValueError("Parent architecture or tokenizer differs.")
        model.load_state_dict(state["model"])
        if previous["optimizer"] == signature["optimizer"]:
            optim.load_state_dict(state["optimizer"])
        parent_tokens = state["tokens"]
        del state
    log(metrics, event="resume" if a.resume else "initialize", parameters=nparams, step=step, steps=steps,
        device=str(device) if device.type == "cpu" else torch.cuda.get_device_name(), torch=torch.__version__,
        parent_tokens=parent_tokens,
        **{"batch_tokens": micro * accum * length, "context": length, "unique_corpus_tokens": len(train_set)})
    if step == 0:
        log(metrics, event="validation", step=0, loss=validate(model, val, length, micro, device, dtype, a.val_blocks))
    order, last_epoch = None, -1
    warmup = max(1, min(80, steps // 20))
    while step < steps:
        epoch, within = divmod(step, per_epoch)
        if epoch != last_epoch:
            order = np.random.default_rng(a.seed + epoch).permutation(blocks)
            last_epoch = epoch
        start = time.monotonic()
        lr_scale = (step+1)/warmup if step < warmup else 0.1+0.9*(1+math.cos(math.pi*(step-warmup)/max(1, steps-warmup-1)))/2
        for g in optim.param_groups:
            g["lr"] = lr_scale * a.lr
        optim.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for part in range(accum):
            j = (within * accum + part) * micro
            loss = objective(model, *batches(train_set, order[j:j+micro], length, device), dtype)
            (loss / accum).backward()
            loss_sum += loss.detach() / accum
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        step += 1
        tokens = parent_tokens + step * length * accum * micro
        if step <= 3 or step % 10 == 0 or step == steps:
            value = loss_sum.item()
            log(metrics, event="train", step=step, tokens=tokens, loss=value, grad_norm=grad.item(),
                lr=lr_scale*a.lr, compute_tokens_per_s=round(length*accum*micro/(time.monotonic()-start),1))
        if step % a.save_every == 0 or step == steps:
            log(metrics, event="validation", step=step, loss=validate(model, val, length, micro, device, dtype, a.val_blocks))
            tmp = checkpoint.with_suffix(".partial")
            torch.save(dict(signature=signature, step=step, parent_tokens=parent_tokens, tokens=tokens,
                            model=model.state_dict(), optimizer=optim.state_dict()), tmp)
            os.replace(tmp, checkpoint)
            if step == a.save_every or step == steps:
                save_export(model, tokenizer, a.out, step, tokens)
            log(metrics, event="checkpoint", step=step, tokens=tokens)
    shutil.copyfile(a.data / "manifest.json", a.out / "corpus-manifest.json")
    save_export(model, tokenizer, a.out, step, parent_tokens + step * length * accum * micro)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--steps", type=int)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--optimizer", choices=["adamw", "adamw8bit"], default="adamw8bit")
    p.add_argument("--val-blocks", type=int, default=128)
    p.add_argument("--parent", type=Path, help="Continue from a Vectaix training checkpoint.")
    p.add_argument("--activation-checkpoint", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Exercise serialization on a tiny CPU model.")
    train(p.parse_args())
