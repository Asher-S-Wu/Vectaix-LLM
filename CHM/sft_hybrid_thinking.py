"""Hybrid Thinking SFT (<think>...</think> + direct <think></think>) for Vectaix-Chem-1B."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time

import torch
from transformers import AutoTokenizer, LlamaForCausalLM

from build_scale_corpus import build_chinese_guard, build_english_guard, zh_norm
from corpus import norm
from train_h100 import EXPECTED_PARAMS, sha256_file

PROMPTS_BY_CATEGORY = {
    "en_textbook": [
        "Write a rigorous, self-contained chemistry textbook section covering: {topic}.",
        "Explain {topic} from first principles, including mechanisms, governing equations, and worked examples.",
        "Provide a clear university-level lecture note on {topic}.",
    ],
    "en_quant": [
        "Derive the governing equations and solve step-by-step quantitative chemistry problems for: {topic}.",
        "Walk through detailed quantitative calculations with explicit units and numerical checks for {topic}.",
    ],
    "en_spectra_crystal": [
        "Explain the analytical principles and work through concrete structure-determination examples for: {topic}.",
        "Provide a detailed guide with worked examples on {topic}.",
    ],
    "en_mol_gap": [
        "Analyze how molecular structure, orbital interactions, and substituents govern HOMO-LUMO energy gaps in: {topic}.",
        "Compare frontier molecular orbitals and relative HOMO-LUMO gaps with structural reasoning for {topic}.",
    ],
    "concept_distinction": [
        "Compare and contrast the core concepts, first-principles rules, and common misconceptions in: {topic}.",
        "Clarify the exact physical and chemical distinctions in {topic} using concrete examples.",
    ],
    "zh_curriculum": [
        "请系统讲解以下化学专题的核心原理、反应规律与典型例题：{topic}。",
        "请结合化学方程式与分步推导，详细讲授：{topic}。",
    ],
    "zh_university": [
        "请撰写大学化学层面的专题讲义，包含基本原理、公式推导与定量例题：{topic}。",
        "请从物理化学与结构化学原理出发，系统推导并分析：{topic}。",
    ],
}
DEFAULT_EN_PROMPT = "Provide a detailed, first-principles chemistry explanation of: {topic}."
DEFAULT_ZH_PROMPT = "请详细讲解以下化学专题的原理与例题：{topic}。"


def format_prompt(category, lang, topic, doc_hash):
    templates = PROMPTS_BY_CATEGORY.get(category)
    if not templates:
        templates = [DEFAULT_ZH_PROMPT] if lang == "zh" else [DEFAULT_EN_PROMPT]
    idx = int(doc_hash[:8], 16) % len(templates)
    user_text = templates[idx].format(topic=topic.strip())
    return f"### User\n{user_text}\n\n### Assistant\n"


def en_overlap(text: str, en_guard) -> bool:
    padded = " " + norm(text) + " "
    return any(True for _ in en_guard.iter(padded))


QUALITATIVE_TESTS = [
    ("en_quant_think", "think", "Calculate the pH of a buffer solution containing 0.20 M acetic acid (Ka = 1.8e-5) and 0.15 M sodium acetate."),
    ("en_gap_think", "think", "Which constitutional isomer has the smaller HOMO-LUMO energy gap: (A) 1,3-butadiene (C=CC=C) or (B) 1-butene (CCC=C)? Explain and give your final choice in \\boxed{}."),
    ("en_inorg_think", "think", "Using crystal field theory, explain why [Fe(CN)6]4- is diamagnetic whereas [Fe(H2O)6]2+ is paramagnetic, and state the number of unpaired electrons in each."),
    ("en_direct", "direct", "State Le Chatelier's principle concisely and give one chemical equilibrium example."),
    ("zh_quant_think", "think", "取 18.4 g 碳酸钙与碳酸镁的混合物加入足量稀盐酸，在标准状况下生成 4.48 L 二氧化碳。求混合物中碳酸钙的物质的量（mol），并在末尾用 \\boxed{} 给出答案。"),
    ("zh_direct", "direct", "请简明说明苯为什么容易发生亲电取代反应而不是加成反应。"),
]


def zh_overlap(text: str, zh_guard) -> bool:
    if zh_guard is None:
        return False
    normed = zh_norm(text)
    for _ in zh_guard.iter(normed):
        return True
    return False


def format_assistant(mode: str, think: str, answer: str) -> str:
    if mode == "think" and think:
        return f"<think>\n{think.strip()}\n</think>\n\n{answer.strip()}"
    return f"<think>\n</think>\n\n{answer.strip()}"


def load_hybrid_examples(
    thinking_jsonl: Path,
    textbook_jsonl: Path | None,
    tokenizer,
    max_length: int,
    eval_cache_dir: Path,
    eval_zh_dir: Path | None,
    max_textbook_docs: int = 1200,
    val_ratio: float = 0.03,
):
    en_guard = build_english_guard(eval_cache_dir)
    zh_guard = build_chinese_guard(eval_zh_dir) if (eval_zh_dir and eval_zh_dir.is_dir()) else None
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer missing eos_token_id")
    bos_prefix = [bos_id] if bos_id is not None else []

    seen = set()
    train_items, val_items = [], []
    stats = {"think_kept": 0, "direct_kept": 0, "textbook_kept": 0, "dup": 0, "eval_overlap": 0, "too_long_or_short": 0}

    with thinking_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            q = (rec.get("question") or "").strip()
            th = (rec.get("think") or "").strip()
            ans = (rec.get("answer") or "").strip()
            mode = rec.get("mode", "think" if th else "direct")
            if len(q) < 15 or len(ans) < 10:
                stats["too_long_or_short"] += 1
                continue
            full_raw = f"{q}\n{th}\n{ans}"
            h = hashlib.sha256(full_raw.encode("utf-8")).hexdigest()
            if h in seen:
                stats["dup"] += 1
                continue
            seen.add(h)
            if en_overlap(full_raw, en_guard) or zh_overlap(full_raw, zh_guard):
                stats["eval_overlap"] += 1
                continue

            sys_tag = " [mode:think]" if mode == "think" else " [mode:direct]"
            prompt = f"### User{sys_tag}\n{q}\n\n### Assistant\n"
            response = format_assistant(mode, th, ans)

            p_ids = bos_prefix + tokenizer.encode(prompt, add_special_tokens=False)
            r_ids = tokenizer.encode(response, add_special_tokens=False) + [eos_id]
            if len(p_ids) + len(r_ids) > max_length:
                stats["too_long_or_short"] += 1
                continue

            item = (p_ids + r_ids, [-100] * len(p_ids) + r_ids)
            bucket = int(h[:8], 16) / float(0xFFFFFFFF)
            if bucket < val_ratio:
                val_items.append(item)
            else:
                train_items.append(item)
            if mode == "think":
                stats["think_kept"] += 1
            else:
                stats["direct_kept"] += 1

    # Optionally mix a bounded slice of direct textbook instruction chapters for long-form depth
    if textbook_jsonl and textbook_jsonl.is_file() and max_textbook_docs > 0:
        tb_rows = []
        with textbook_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                tb_rows.append(json.loads(line))
        rng = random.Random(42)
        rng.shuffle(tb_rows)
        for rec in tb_rows:
            if stats["textbook_kept"] >= max_textbook_docs:
                break
            text = (rec.get("text") or "").strip()
            topic = (rec.get("topic") or "").strip()
            if len(text) < 300 or not topic:
                continue
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            if en_overlap(text, en_guard) or zh_overlap(text, zh_guard):
                stats["eval_overlap"] += 1
                continue
            prompt = format_prompt(rec.get("category", ""), rec.get("lang", "en"), topic, h).replace(
                "### User\n", "### User [mode:direct]\n", 1
            )
            response = format_assistant("direct", "", text)
            p_ids = bos_prefix + tokenizer.encode(prompt, add_special_tokens=False)
            r_ids = tokenizer.encode(response, add_special_tokens=False) + [eos_id]
            max_r = max_length - len(p_ids)
            if max_r < 256:
                continue
            if len(r_ids) > max_r:
                r_ids = r_ids[:max_r]
            train_items.append((p_ids + r_ids, [-100] * len(p_ids) + r_ids))
            stats["textbook_kept"] += 1

    return train_items, val_items, stats


def collate_batch(items, pad_id):
    max_len = ((max(len(x[0]) for x in items) + 7) // 8) * 8
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (ids, lbls) in enumerate(items):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbls, dtype=torch.long)
    return input_ids, attention_mask, labels


@torch.inference_mode()
def evaluate_sft(model, val_items, batch_size, pad_id):
    model.eval()
    total_loss, total_toks = 0.0, 0
    for i in range(0, len(val_items), batch_size):
        inp, mask, lbl = collate_batch(val_items[i : i + batch_size], pad_id)
        inp, mask, lbl = inp.to("cuda"), mask.to("cuda"), lbl.to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
        sl = logits[:, :-1, :].contiguous()
        sy = lbl[:, 1:].contiguous()
        n = int((sy != -100).sum().item())
        if n > 0:
            loss = torch.nn.functional.cross_entropy(sl.view(-1, sl.size(-1)).float(), sy.view(-1), ignore_index=-100, reduction="sum")
            total_loss += float(loss.item())
            total_toks += n
    model.train()
    return total_loss / max(1, total_toks)


@torch.inference_mode()
def generate_showcase(model, tokenizer, max_new_tokens=640):
    model.eval()
    out = []
    bos_prefix = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    for tag, mode, q in QUALITATIVE_TESTS:
        prompt = f"### User [mode:{mode}]\n{q}\n\n### Assistant\n"
        ids = bos_prefix + tokenizer.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.08,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        reply = tokenizer.decode(gen[0][inp.shape[1] :], skip_special_tokens=True).strip()
        out.append({"tag": tag, "mode": mode, "question": q, "response": reply})
    model.train()
    return out


def export_sharded_hf(model, tokenizer, base_hf, out_dir, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {
        k: v.detach().to("cpu", torch.bfloat16).contiguous()
        for k, v in model.state_dict().items()
        if k != "lm_head.weight"
    }
    model.save_pretrained(out_dir, state_dict=cpu_state, max_shard_size="95MB", safe_serialization=True)
    del cpu_state
    tokenizer.save_pretrained(out_dir)
    if (base_hf / "generation_config.json").is_file():
        shutil.copyfile(base_hf / "generation_config.json", out_dir / "generation_config.json")
    (out_dir / "progress.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    lines = [
        f"{sha256_file(p)}  {p.name}\n"
        for p in sorted(f for f in out_dir.iterdir() if f.is_file() and f.name != "SHA256SUMS")
    ]
    (out_dir / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-hf", type=Path, required=True)
    p.add_argument("--thinking-jsonl", type=Path, required=True)
    p.add_argument("--textbook-jsonl", type=Path, default=None)
    p.add_argument("--max-textbook-docs", type=int, default=1200)
    p.add_argument("--eval-cache", type=Path, required=True)
    p.add_argument("--eval-zh-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--seed", type=int, default=20261202)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_hf, local_files_only=True)
    pad_id = tokenizer.eos_token_id
    train_items, val_items, stats = load_hybrid_examples(
        args.thinking_jsonl,
        args.textbook_jsonl,
        tokenizer,
        args.max_length,
        args.eval_cache,
        args.eval_zh_dir,
        max_textbook_docs=args.max_textbook_docs,
    )
    print(f"[hybrid-sft] stats={json.dumps(stats)} train={len(train_items)} val={len(val_items)}", flush=True)

    model = LlamaForCausalLM.from_pretrained(
        args.base_hf, local_files_only=True, attn_implementation="sdpa"
    ).to(device="cuda", dtype=torch.float32)
    if sum(x.numel() for x in model.parameters()) != EXPECTED_PARAMS:
        raise ValueError("Unexpected parameter count")

    groups = [
        {"params": [x for x in model.parameters() if x.ndim >= 2], "weight_decay": 0.05},
        {"params": [x for x in model.parameters() if x.ndim < 2], "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    steps_per_epoch = math.ceil(len(train_items) / (args.micro * args.accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(15, int(0.08 * total_steps))

    init_val = evaluate_sft(model, val_items, args.micro, pad_id)
    metrics_path = args.out / "sft_metrics.jsonl"
    metrics_path.write_text(
        json.dumps({"event": "init", "val_loss": round(init_val, 4), "stats": stats, "train": len(train_items), "val": len(val_items)}) + "\n",
        encoding="utf-8",
    )
    print(f"[hybrid-sft] init_val={init_val:.4f} total_steps={total_steps}", flush=True)

    step = 0
    t_start = time.monotonic()
    for epoch in range(args.epochs):
        rng = random.Random(args.seed + epoch)
        order = list(range(len(train_items)))
        rng.shuffle(order)
        span = args.micro * args.accum
        for start in range(0, len(order), span):
            t0 = time.monotonic()
            chunk = order[start : start + span]
            if not chunk:
                continue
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
                inp, mask, lbl = collate_batch([train_items[k] for k in mb], pad_id)
                inp, mask, lbl = inp.to("cuda"), mask.to("cuda"), lbl.to("cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
                sl = logits[:, :-1, :].contiguous()
                sy = lbl[:, 1:].contiguous()
                resp_toks += int((sy != -100).sum().item())
                loss = torch.nn.functional.cross_entropy(sl.view(-1, sl.size(-1)).float(), sy.view(-1), ignore_index=-100)
                (loss / len(mbs)).backward()
                loss_sum += float(loss.detach().item()) / len(mbs)

            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
            optim.step()
            step += 1
            if step % 15 == 0 or step == total_steps:
                row = {"event": "train", "epoch": epoch + 1, "step": step, "loss": round(loss_sum, 4), "grad": round(grad, 4), "lr": lr_scale * args.lr, "tok_s": round(resp_toks / max(1e-6, time.monotonic() - t0), 1)}
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)

        ep_val = evaluate_sft(model, val_items, args.micro, pad_id)
        row = {"event": "epoch_val", "epoch": epoch + 1, "step": step, "val_loss": round(ep_val, 4)}
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    samples = generate_showcase(model, tokenizer)
    (args.out / "samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    for s in samples:
        print(f"\n=== [{s['tag']}] ===\n{s['response'][:450]}", flush=True)

    base_prog = json.loads((args.base_hf / "progress.json").read_text(encoding="utf-8"))
    meta = {
        "stage": args.out.name,
        "base_stage": base_prog.get("stage"),
        "base_tokens": base_prog.get("tokens"),
        "sft_stats": stats,
        "init_val_loss": round(init_val, 4),
        "final_val_loss": round(ep_val, 4),
        "elapsed_s": round(time.monotonic() - t_start, 1),
    }
    export_sharded_hf(model, tokenizer, args.base_hf, args.out / "hf-sharded", meta)
    print(f"[hybrid-sft] Exported verified sharded model to {args.out / 'hf-sharded'}", flush=True)


if __name__ == "__main__":
    main()
