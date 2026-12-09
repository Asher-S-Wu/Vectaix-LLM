"""Full-parameter BF16 training & post-hoc probability calibration for Vectaix C1 Decision (0.8B).
Dual-mode generative chemistry verifier & decision gate (ACCEPT / REJECT / ABSTAIN):
  1) Fast Calibrated Scoring Mode (<think>\n\n</think>\n\nVerdict:\n -> 1-forward-pass calibrated probabilities)
  2) Critique-Then-Decide Mode (<think>\n{audit}\n</think>\n\nVerdict:\n{V})
Initialized from Vectaix C1 Lite (0.8B) chemistry backbone.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from c1.config import (
    DECISION_VERDICTS,
    chunked_causal_lm_loss,
    export_verified_c1_hf,
    format_decision_prompt,
    format_decision_target,
    verify_hf_dir,
)


def resolve_verdict_token_ids(tokenizer) -> list[int]:
    """Return distinct first-token IDs for ('ACCEPT', 'REJECT', 'ABSTAIN') after 'Verdict:\\n'."""
    ids = []
    for v in DECISION_VERDICTS:
        toks = tokenizer.encode(v, add_special_tokens=False)
        assert len(toks) >= 1, f"Empty tokenization for verdict {v}"
        ids.append(int(toks[0]))
    assert len(set(ids)) == len(DECISION_VERDICTS), f"Verdict first-token collision: {dict(zip(DECISION_VERDICTS, ids))}"
    return ids


@torch.inference_mode()
def score_candidates_fast(
    model,
    tokenizer,
    items: list[tuple[str, str]],
    verdict_token_ids: list[int],
    batch_size: int = 16,
    max_length: int = 1536,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-forward-pass calibrated 3-class probabilities [P(ACCEPT), P(REJECT), P(ABSTAIN)].
    Uses right-padding + exact last-token indexing for full Gated DeltaNet compatibility.
    Returns (raw_logits [N, 3], probs [N, 3]).
    """
    was_training = model.training
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.convert_tokens_to_ids("<|endoftext|>")
    v_idx = torch.tensor(verdict_token_ids, device="cuda", dtype=torch.long)

    all_logits = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        prompts = [format_decision_prompt(q, c, thinking=False) for q, c in chunk]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to("cuda")
        attn = enc["attention_mask"].to("cuda")
        last_pos = attn.sum(dim=1) - 1
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast("cuda", dtype=amp_dtype):
            out = model.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
            h_last = out.last_hidden_state[torch.arange(input_ids.size(0), device="cuda"), last_pos]
        # Project ONLY the 3 verdict rows of lm_head in FP32 outside autocast -> zero 248K vocab overhead
        w_v = model.lm_head.weight[v_idx].float()
        logits3 = F.linear(h_last.float(), w_v)
        if model.lm_head.bias is not None:
            logits3 = logits3 + model.lm_head.bias[v_idx].float()
        all_logits.append(logits3.float().cpu().numpy())

    tokenizer.padding_side = orig_padding_side
    if was_training:
        model.train()

    raw = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 3), dtype=np.float32)
    scaled = raw / max(float(temperature), 1e-4)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return raw, probs


def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def fit_temperature(raw_logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit post-hoc temperature T* minimizing 3-class validation NLL."""
    logits_t = torch.tensor(raw_logits, dtype=torch.float64)
    y_t = torch.tensor(y_true, dtype=torch.long)

    def _nll(t_val: float) -> float:
        return float(F.cross_entropy(logits_t / t_val, y_t).item())

    grid = np.geomspace(0.25, 4.0, 80)
    best_t = float(min(grid, key=_nll))
    # Local refinement around best_t
    lo, hi = max(0.15, best_t / 1.35), min(5.0, best_t * 1.35)
    fine = np.linspace(lo, hi, 80)
    best_t = float(min(fine, key=_nll))
    return best_t


def compute_decision_metrics(raw_logits: np.ndarray, y_true: np.ndarray, temperature: float = 1.0) -> dict:
    scaled = raw_logits / max(float(temperature), 1e-4)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / probs.sum(axis=1, keepdims=True)

    preds = probs.argmax(axis=1)
    acc3 = float((preds == y_true).mean())
    nll = float(F.cross_entropy(torch.tensor(raw_logits / max(float(temperature), 1e-4), dtype=torch.float64), torch.tensor(y_true, dtype=torch.long)).item())
    onehot = np.eye(3, dtype=np.float64)[y_true]
    brier = float(((probs - onehot) ** 2).sum(axis=1).mean())
    ece = expected_calibration_error(probs, y_true, n_bins=10)

    # Per-class precision/recall/F1
    per_class = {}
    f1s = []
    for ci, name in enumerate(DECISION_VERDICTS):
        tp = int(((preds == ci) & (y_true == ci)).sum())
        fp = int(((preds == ci) & (y_true != ci)).sum())
        fn = int(((preds != ci) & (y_true == ci)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {"precision": prec, "recall": rec, "f1": f1, "support": int((y_true == ci).sum())}
        f1s.append(f1)

    # Binary Verifier AUROC on ACCEPT vs REJECT items
    ar_mask = y_true != 2
    if ar_mask.sum() > 0:
        ar_y = (y_true[ar_mask] == 0).astype(np.int64)
        ar_score = probs[ar_mask, 0] / np.clip(probs[ar_mask, 0] + probs[ar_mask, 1], 1e-9, None)
        verif_auroc = binary_auroc(ar_y, ar_score)
        verif_acc = float(((ar_score >= 0.5).astype(np.int64) == ar_y).mean())
    else:
        verif_auroc, verif_acc = 0.5, 0.0

    # Abstention AUROC (ABSTAIN vs non-ABSTAIN)
    ab_y = (y_true == 2).astype(np.int64)
    ab_auroc = binary_auroc(ab_y, probs[:, 2])

    return {
        "temperature": float(temperature),
        "n": int(len(y_true)),
        "accuracy_3class": acc3,
        "macro_f1": float(np.mean(f1s)),
        "verifier_auroc": verif_auroc,
        "verifier_binary_acc": verif_acc,
        "abstain_auroc": ab_auroc,
        "nll": nll,
        "ece": ece,
        "brier": brier,
        "per_class": per_class,
    }


def build_training_examples(rows: list[dict], tokenizer, max_len: int, critique_ratio: float, seed: int) -> list[tuple[list[int], list[int]]]:
    rng = random.Random(seed)
    examples = []
    dropped = 0
    for row in rows:
        q = row["question"]
        c = row["candidate"]
        v = row["verdict"]
        crit = row.get("critique", "")

        # Mode A: Fast Calibrated Verdict (100% of items, loss strictly on verdict + <|im_end|>)
        p_fast = tokenizer.encode(format_decision_prompt(q, c, thinking=False), add_special_tokens=False)
        t_fast = tokenizer.encode(format_decision_target(v, thinking=False), add_special_tokens=False)
        if len(p_fast) + len(t_fast) <= max_len:
            examples.append((p_fast + t_fast, [-100] * len(p_fast) + t_fast))
        else:
            dropped += 1

        # Mode B: Critique-Then-Decide (60% of ACCEPT/REJECT, 100% of ABSTAIN)
        if crit and (v == "ABSTAIN" or rng.random() < critique_ratio):
            p_th = tokenizer.encode(format_decision_prompt(q, c, thinking=True), add_special_tokens=False)
            t_th = tokenizer.encode(format_decision_target(v, crit, thinking=True), add_special_tokens=False)
            if len(p_th) + len(t_th) <= max_len:
                examples.append((p_th + t_th, [-100] * len(p_th) + t_th))
            else:
                dropped += 1

    print(f"[decision-sft] Built {len(examples)} dual-mode training sequences (dropped_long={dropped})", flush=True)
    return examples


def collate_batch(batch: list[tuple[list[int], list[int]]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(len(x[0]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)
    attn = torch.zeros((bsz, max_t), dtype=torch.long)
    for i, (ids, lbl) in enumerate(batch):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        labels[i, :L] = torch.tensor(lbl, dtype=torch.long)
        attn[i, :L] = 1
    return input_ids, labels, attn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init-hf", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--max-len", type=int, default=1536)
    p.add_argument("--critique-ratio", type=float, default=0.6)
    p.add_argument("--optim", choices=("adamw", "adamw8bit"), default="adamw")
    p.add_argument("--model-name", type=str, default="Vectaix C1 Decision")
    p.add_argument("--seed", type=int, default=20261205)
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.init_hf, local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.convert_tokens_to_ids("<|endoftext|>")
    verdict_token_ids = resolve_verdict_token_ids(tokenizer)
    print(f"[decision-sft] Verdict token IDs: {dict(zip(DECISION_VERDICTS, verdict_token_ids))}", flush=True)

    train_rows = [json.loads(l) for l in (args.data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (args.data_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_pairs = [(r["question"], r["candidate"]) for r in val_rows]
    label_map = {v: i for i, v in enumerate(DECISION_VERDICTS)}
    val_y = np.array([label_map[r["verdict"]] for r in val_rows], dtype=np.int64)

    examples = build_training_examples(train_rows, tokenizer, args.max_len, args.critique_ratio, args.seed)
    assert len(examples) > 5000, f"Too few decision training examples: {len(examples)}"

    model = AutoModelForCausalLM.from_pretrained(args.init_hf, local_files_only=True, dtype=torch.bfloat16).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Pre-training zero-shot baseline on val
    raw0, _ = score_candidates_fast(model, tokenizer, val_pairs, verdict_token_ids, batch_size=16, max_length=args.max_len)
    base_metrics = compute_decision_metrics(raw0, val_y, temperature=1.0)
    print(f"[decision-sft] Epoch 0 (init) val: acc3={base_metrics['accuracy_3class']:.4f} auroc={base_metrics['verifier_auroc']:.4f} macro_f1={base_metrics['macro_f1']:.4f} ece={base_metrics['ece']:.4f}", flush=True)

    decay_params, no_decay_params = [], []
    for n, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in n.lower() or "bias" in n.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    param_groups = [{"params": decay_params, "weight_decay": 0.01}, {"params": no_decay_params, "weight_decay": 0.0}]
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        optim = bnb.optim.AdamW8bit(param_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    else:
        optim = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    steps_per_epoch = math.ceil(len(examples) / (args.micro * args.accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(20, int(total_steps * 0.05))
    print(f"[decision-sft] Training {len(examples)} seqs x {args.epochs} epochs -> {total_steps} optim steps (warmup={warmup_steps})", flush=True)

    metrics_path = args.out / "decision_metrics.jsonl"
    chat_tpl = args.init_hf / "chat_template.jinja"
    best_score = -1.0
    best_calib = None
    global_step = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng_ep = random.Random(args.seed + epoch * 1009)
        rng_ep.shuffle(examples)
        optim.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_in_step = 0

        for start in range(0, len(examples), args.micro):
            batch = examples[start : start + args.micro]
            input_ids, labels, attn = collate_batch(batch, pad_id)
            input_ids = input_ids.to("cuda", non_blocking=True)
            labels = labels.to("cuda", non_blocking=True)
            attn = attn.to("cuda", non_blocking=True)

            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast("cuda", dtype=amp_dtype):
                loss, _ = chunked_causal_lm_loss(model, input_ids, labels, attention_mask=attn, shift=True, chunk_size=1024)
                scaled_loss = loss / float(args.accum)
            scaled_loss.backward()
            accum_loss += float(loss.detach().item())
            micro_in_step += 1

            is_last = (start + args.micro) >= len(examples)
            if micro_in_step == args.accum or is_last:
                global_step += 1
                if global_step <= warmup_steps:
                    lr_now = args.lr * (global_step / float(warmup_steps))
                else:
                    prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in optim.param_groups:
                    pg["lr"] = lr_now
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                optim.step()
                optim.zero_grad(set_to_none=True)
                avg_loss = accum_loss / micro_in_step
                accum_loss = 0.0
                micro_in_step = 0

                if global_step == 1 or global_step % 40 == 0 or global_step == total_steps:
                    elapsed = time.time() - t0
                    rec = {"epoch": epoch, "step": global_step, "total_steps": total_steps, "loss": round(avg_loss, 4), "lr": lr_now, "grad_norm": round(gn, 3), "elapsed_s": round(elapsed, 1)}
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")
                    print(f"[decision-sft] ep={epoch} step={global_step}/{total_steps} loss={avg_loss:.4f} lr={lr_now:.2e} gn={gn:.2f} elapsed={elapsed/60:.1f}m", flush=True)

        # End-of-epoch validation + post-hoc temperature calibration
        raw_val, _ = score_candidates_fast(model, tokenizer, val_pairs, verdict_token_ids, batch_size=16, max_length=args.max_len)
        m_raw = compute_decision_metrics(raw_val, val_y, temperature=1.0)
        t_star = fit_temperature(raw_val, val_y)
        m_cal = compute_decision_metrics(raw_val, val_y, temperature=t_star)
        sel_score = 0.5 * m_cal["verifier_auroc"] + 0.5 * m_cal["macro_f1"]
        ep_rec = {"epoch": epoch, "val_raw": m_raw, "val_calibrated": m_cal, "selection_score": sel_score}
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(ep_rec) + "\n")
        print(
            f"[decision-sft] VAL ep={epoch}: acc3={m_cal['accuracy_3class']:.4f} "
            f"auroc={m_cal['verifier_auroc']:.4f} macro_f1={m_cal['macro_f1']:.4f} "
            f"abstain_f1={m_cal['per_class']['ABSTAIN']['f1']:.4f} "
            f"T*={t_star:.3f} ECE={m_raw['ece']:.4f}->{m_cal['ece']:.4f} Brier={m_raw['brier']:.4f}->{m_cal['brier']:.4f}",
            flush=True,
        )

        if sel_score > best_score:
            best_score = sel_score
            best_calib = {
                "model_name": args.model_name,
                "init_checkpoint": str(args.init_hf.name),
                "best_epoch": epoch,
                "verdict_labels": list(DECISION_VERDICTS),
                "verdict_token_ids": verdict_token_ids,
                "temperature": t_star,
                "init_val_metrics": base_metrics,
                "val_raw_metrics": m_raw,
                "val_calibrated_metrics": m_cal,
                "selection_score": sel_score,
            }
            hf_dir = args.out / "hf-sharded"
            export_verified_c1_hf(
                model,
                tokenizer,
                hf_dir,
                meta=best_calib,
                max_shard_size="250MB",
                chat_template_src=chat_tpl if chat_tpl.is_file() else None,
            )
            n_ok = verify_hf_dir(hf_dir)
            (args.out / "decision_calibration.json").write_text(json.dumps(best_calib, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[decision-sft] Saved NEW BEST verified checkpoint (ep={epoch}, sel={sel_score:.4f}, {n_ok} files SHA-256 OK)", flush=True)

    print(f"[decision-sft] COMPLETE best_epoch={best_calib['best_epoch']} T*={best_calib['temperature']:.3f} auroc={best_calib['val_calibrated_metrics']['verifier_auroc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
