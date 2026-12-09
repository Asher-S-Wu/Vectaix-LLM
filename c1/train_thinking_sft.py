"""Full-parameter Hybrid Thinking SFT for Vectaix C1 using Qwen3.5's exact native ChatML + <think> template."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_scale_corpus import build_chinese_guard, build_english_guard, zh_norm
from corpus import norm
from c1.config import chunked_causal_lm_loss, export_verified_c1_hf, format_c1_completion, format_c1_prompt

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

SHOWCASE_TESTS = [
    ("en_quant_think", True, "Calculate the pH at 25 C of an aqueous buffer containing 0.25 M acetic acid (pKa = 4.76) and 0.50 M sodium acetate. Put the numerical pH rounded to 2 decimal places inside \\boxed{}."),
    ("zh_quant_think", True, "在 298 K 下，某化学反应的标准焓变 ΔH° = -85.0 kJ/mol，标准熵变 ΔS° = -150.0 J/(mol·K)，计算标准吉布斯自由能变 ΔG°（单位 kJ/mol），并将最终数值写入 \\boxed{} 中。"),
    ("en_cft_think", True, "Explain why [Fe(CN)6]4- is diamagnetic whereas [Fe(H2O)6]2+ is paramagnetic with 4 unpaired electrons, and state the d-electron configuration of both."),
    ("zh_organic_think", True, "比较苯酚、乙醇和乙酸在水中的酸性强弱，并从共轭碱稳定性的角度给出清晰解释。"),
    ("en_direct", False, "State the Henderson-Hasselbalch equation and define each term concisely."),
    ("zh_direct", False, "简明说明勒夏特列原理（Le Chatelier's principle）的核心内容。"),
]


def en_overlap(text: str, en_guard) -> bool:
    return any(True for _ in en_guard.iter(" " + norm(text) + " "))


def fetch_chat_template(instruct_ref: str, dst: Path) -> Path:
    if not dst.is_file():
        url = f"https://huggingface.co/{instruct_ref}/raw/main/chat_template.jinja"
        with urllib.request.urlopen(url, timeout=30) as r:
            dst.write_bytes(r.read())
    return dst


def load_examples(jsonl_paths: list[Path], tokenizer, max_length: int, eval_cache: Path, eval_zh_dir: Path | None):
    en_guard = build_english_guard(eval_cache)
    zh_guard = build_chinese_guard(eval_zh_dir) if (eval_zh_dir and eval_zh_dir.is_dir()) else None

    seen = set()
    items = []
    stats = {"think_kept": 0, "direct_kept": 0, "dup": 0, "eval_overlap": 0, "skipped_len": 0}
    for jsonl_path in jsonl_paths:
        if not jsonl_path.is_file():
            continue
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                q = (rec.get("question") or "").strip()
                ans = (rec.get("answer") or "").strip()
                cot = (rec.get("think") or "").strip()
                mode = (rec.get("mode") or "think").strip()
                if not q or not ans:
                    continue
                thinking = mode == "think" and bool(cot)
                full_text = f"{q}\n{cot}\n{ans}"
                h = hashlib.sha256(norm(full_text).encode("utf-8")).hexdigest()
                if h in seen:
                    stats["dup"] += 1
                    continue
                seen.add(h)
                if en_overlap(full_text, en_guard):
                    stats["eval_overlap"] += 1
                    continue
                if zh_guard is not None and any(True for _ in zh_guard.iter(zh_norm(full_text))):
                    stats["eval_overlap"] += 1
                    continue

                prompt = format_c1_prompt(q, thinking=thinking)
                comp = format_c1_completion(cot, ans, thinking=thinking)
                p_ids = tokenizer.encode(prompt, add_special_tokens=False)
                c_ids = tokenizer.encode(comp, add_special_tokens=False)
                if len(p_ids) + len(c_ids) > max_length or len(c_ids) < 4:
                    stats["skipped_len"] += 1
                    continue
                ids = p_ids + c_ids
                lbls = [-100] * len(p_ids) + c_ids
                items.append((ids, lbls))
                stats["think_kept" if thinking else "direct_kept"] += 1

    rng = random.Random(20261204)
    rng.shuffle(items)
    n_val = max(128, int(len(items) * 0.03))
    return items[n_val:], items[:n_val], stats


def collate(batch, pad_id: int):
    max_len = ((max(len(x[0]) for x in batch) + 7) // 8) * 8
    bsz = len(batch)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    lbl = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (ids, y) in enumerate(batch):
        n = len(ids)
        inp[i, :n] = torch.tensor(ids, dtype=torch.long)
        mask[i, :n] = 1
        lbl[i, :n] = torch.tensor(y, dtype=torch.long)
    return inp, mask, lbl


@torch.inference_mode()
def evaluate_loss(model, val_items, batch_size: int, pad_id: int):
    model.eval()
    loss_sum, tok_sum = 0.0, 0
    for i in range(0, len(val_items), batch_size):
        inp, mask, lbl = collate(val_items[i : i + batch_size], pad_id)
        inp, mask, lbl = inp.to("cuda"), mask.to("cuda"), lbl.to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_mean, n = chunked_causal_lm_loss(model, inp, lbl, attention_mask=mask, shift=True, chunk_size=1024)
        if n > 0:
            loss_sum += float(loss_mean.item()) * n
            tok_sum += n
    model.train()
    return loss_sum / max(1, tok_sum)


@torch.inference_mode()
def generate_showcases(model, tokenizer, im_end_id: int, max_new_tokens: int = 512):
    model.eval()
    model.config.use_cache = True
    out = []
    for tag, thinking, q in SHOWCASE_TESTS:
        prompt = format_c1_prompt(q, thinking=thinking)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=[im_end_id, tokenizer.eos_token_id],
                pad_token_id=tokenizer.pad_token_id,
            )
        reply = tokenizer.decode(gen[0][inp.shape[1] :], skip_special_tokens=False)
        reply = reply.split("<|im_end|>")[0].strip()
        out.append({"tag": tag, "thinking": thinking, "question": q, "response": reply})
    model.config.use_cache = False
    model.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-hf", type=Path, required=True)
    p.add_argument("--instruct-ref", type=str, required=True)
    p.add_argument("--thinking-jsonl", type=Path, required=True)
    p.add_argument("--extra-thinking-jsonl", type=Path, action="append", default=[])
    p.add_argument("--eval-cache", type=Path, required=True)
    p.add_argument("--eval-zh-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--optim", choices=("adamw", "adamw8bit"), default="adamw")
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--seed", type=int, default=20261204)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_hf, local_files_only=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    tpl_path = fetch_chat_template(args.instruct_ref, args.out / "chat_template.jinja")

    all_jsonls = [args.thinking_jsonl, *args.extra_thinking_jsonl]
    train_items, val_items, stats = load_examples(
        all_jsonls, tokenizer, args.max_length, args.eval_cache, args.eval_zh_dir
    )
    print(f"[c1-sft] stats={json.dumps(stats)} train={len(train_items)} val={len(val_items)}", flush=True)
    assert stats["think_kept"] > 5000 and stats["direct_kept"] > 1000, f"Unexpected hybrid SFT split: {stats}"

    model = AutoModelForCausalLM.from_pretrained(args.base_hf, local_files_only=True, dtype=torch.bfloat16).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    groups = [
        {"params": [x for x in model.parameters() if x.requires_grad and x.ndim >= 2], "weight_decay": 0.05},
        {"params": [x for x in model.parameters() if x.requires_grad and x.ndim < 2], "weight_decay": 0.0},
    ]
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        optim = bnb.optim.AdamW8bit(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    else:
        optim = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    steps_per_epoch = math.ceil(len(train_items) / (args.micro * args.accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(15, int(0.08 * total_steps))

    init_val = evaluate_loss(model, val_items, args.micro, pad_id)
    metrics_path = args.out / "sft_metrics.jsonl"
    metrics_path.write_text(
        json.dumps({"event": "init", "val_loss": round(init_val, 4), "stats": stats, "train": len(train_items), "val": len(val_items)}) + "\n",
        encoding="utf-8",
    )
    print(f"[c1-sft] init_val={init_val:.4f} total_steps={total_steps}", flush=True)

    step = 0
    t_start = time.monotonic()
    ep_val = init_val
    for epoch in range(args.epochs):
        rng = random.Random(args.seed + epoch)
        order = list(range(len(train_items)))
        rng.shuffle(order)
        span = args.micro * args.accum
        for start in range(0, len(order), span):
            t0 = time.monotonic()
            chunk = order[start : start + span]
            if step < warmup_steps:
                lr_scale = (step + 1) / warmup_steps
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in optim.param_groups:
                g["lr"] = lr_scale * args.lr

            optim.zero_grad(set_to_none=True)
            mbs = [chunk[j : j + args.micro] for j in range(0, len(chunk), args.micro)]
            loss_sum, resp_toks = 0.0, 0
            for mb in mbs:
                inp, mask, lbl = collate([train_items[k] for k in mb], pad_id)
                inp, mask, lbl = inp.to("cuda"), mask.to("cuda"), lbl.to("cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, n_tok = chunked_causal_lm_loss(model, inp, lbl, attention_mask=mask, shift=True, chunk_size=1024)
                resp_toks += n_tok
                (loss / len(mbs)).backward()
                loss_sum += float(loss.detach().item()) / len(mbs)

            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
            optim.step()
            step += 1
            if step % 20 == 0 or step == total_steps:
                row = {"event": "train", "epoch": epoch + 1, "step": step, "loss": round(loss_sum, 4), "grad": round(grad, 4), "lr": lr_scale * args.lr, "tok_s": round(resp_toks / max(1e-6, time.monotonic() - t0), 1)}
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)

        ep_val = evaluate_loss(model, val_items, args.micro, pad_id)
        row = {"event": "epoch_val", "epoch": epoch + 1, "step": step, "val_loss": round(ep_val, 4)}
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    samples = generate_showcases(model, tokenizer, im_end_id)
    (args.out / "samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    for s in samples:
        print(f"\n=== [{s['tag']}] ===\n{s['response'][:500]}", flush=True)

    # Set <|im_end|> as default chat eos_token and embed official chat_template.jinja
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.chat_template = tpl_path.read_text(encoding="utf-8")
    model.config.eos_token_id = [im_end_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")]

    meta = {
        "stage": "hybrid_thinking_sft",
        "base_hf": str(args.base_hf),
        "sft_stats": stats,
        "init_val_loss": round(init_val, 4),
        "final_val_loss": round(ep_val, 4),
        "elapsed_s": round(time.monotonic() - t_start, 1),
    }
    export_verified_c1_hf(model, tokenizer, args.out / "hf-sharded", meta, chat_template_src=tpl_path)
    print(f"[c1-sft] Exported verified sharded SFT model to {args.out / 'hf-sharded'}", flush=True)


if __name__ == "__main__":
    main()
