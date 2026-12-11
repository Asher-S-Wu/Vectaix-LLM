"""Vectaix C1 Decision Pro (Qwen4-35B-A3B, 56.8B total / 3.0B active) — Dual-Mode Bilingual & Multimodal Calibrated Chemistry Verifier Trainer.

Architecture & Training Innovations:
  1. Single-GPU 96 GB Blackwell BF16 training of Qwen4-35B-A3B via CPU-pinned 20.5B N-gram table
  2. Gurobi 14.0.0 Exact Heterogeneous Layer-Wise LoRA Knapsack (42 module groups, 48M param budget)
     + Gurobi MILP Sequence Packing for Mode B Critique-Then-Decide traces
  3. Dual-Mode Native Qwen4 Supervision:
     - Mode A (Single-Forward Calibrated Scoring): reasoning_effort="off" + "Verdict:\n" -> 3-row FP32
       lm_head projection over distinct first-token IDs [ACCEPT=93997, REJECT=762, ABSTAIN=1803]
       with combined causal-LM + direct 3-class cross-entropy loss (length-bucketed, zero state bleed)
     - Mode B (Bilingual & Multimodal Critique-Then-Decide): native Qwen4 reasoning_content field
       (reasoning_effort="high") auditing stoichiometry, units, sign, chirality, and missing parameters
  4. Native 6-Panel Multimodal Visual Verification (ACCEPT / REJECT / ABSTAIN on chemistry figures)
  5. Post-hoc Temperature Scaling (T*) + Modality-Decoupled WiSE-FT sweep (lambda_lang, lambda_vis)
     + Lossless BF16 safetensors export with SHA-256 verification.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration, get_cosine_schedule_with_warmup

from eval_ultra_mm import build_qwen4_device_map, finalize_qwen4_cpu_ngram
from train_ultra_mm import discover_qwen4_lora_targets, probe_layer_sensitivities
from ultra_gurobi_opt import adaptive_moe_lora_ranks, exact_sequence_bin_packing

DECISION_VERDICTS = ("ACCEPT", "REJECT", "ABSTAIN")
LABEL_MAP = {v: i for i, v in enumerate(DECISION_VERDICTS)}

SYS_DECISION_PRO = (
    "You are Vectaix C1 Decision Pro, a calibrated bilingual and multimodal chemistry verification model. "
    "Evaluate whether the candidate solution is chemically, mathematically, and visually valid for the given problem, "
    "or whether required physical/experimental parameters are missing so that abstention is necessary. "
    "Output exactly one verdict token after 'Verdict:\\n': ACCEPT, REJECT, or ABSTAIN."
)


def resolve_verdict_token_ids(tokenizer) -> list[int]:
    ids = []
    for v in DECISION_VERDICTS:
        toks = tokenizer.encode(v, add_special_tokens=False)
        assert len(toks) >= 1
        ids.append(int(toks[0]))
    assert len(set(ids)) == 3, f"Collision in verdict first-token IDs: {dict(zip(DECISION_VERDICTS, ids))}"
    return ids


def format_verifier_user_text(question: str, candidate: str, max_q_chars: int = 2400, max_c_chars: int = 2600) -> str:
    q = (question or "").strip()
    c = (candidate or "").strip()
    if len(q) > max_q_chars:
        q = q[: max_q_chars - 200].rstrip() + "\n...\n" + q[-180:].lstrip()
    if len(c) > max_c_chars:
        c = c[:1400].rstrip() + "\n...\n" + c[-(max_c_chars - 1420):].lstrip()
    return (
        f"[Chemistry Problem]\n{q}\n\n"
        f"[Candidate Solution]\n{c}\n\n"
        f"Verify the candidate solution strictly. Reply with 'Verdict:\\nACCEPT', 'Verdict:\\nREJECT', or 'Verdict:\\nABSTAIN'."
    )


def encode_mode_a_prompt_safe(tokenizer, question: str, candidate: str, max_len: int = 1536) -> list[int]:
    """Encode Mode A prompt guaranteeing the exact '<|im_start|>assistant\\n<think></think>Verdict:\\n' suffix is never truncated."""
    u_txt = format_verifier_user_text(question, candidate)
    msgs = [
        {"role": "system", "content": SYS_DECISION_PRO},
        {"role": "user", "content": u_txt},
    ]
    prompt_str = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="off"
    ) + "Verdict:\n"
    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    if len(p_ids) <= max_len:
        return p_ids
    suffix_str = "\n\nVerify strictly.<|im_end|>\n<|im_start|>assistant\n<think></think>Verdict:\n"
    suffix_ids = tokenizer.encode(suffix_str, add_special_tokens=False)
    keep = max(64, max_len - len(suffix_ids))
    return p_ids[:keep] + suffix_ids


def build_mode_a_text_pair(tokenizer, row: dict[str, Any], max_len: int = 1536) -> tuple[list[int], list[int], int] | None:
    """Mode A (Single-Forward): reasoning_effort='off' + 'Verdict:\\n' -> target '{V}<|im_end|>\\n'."""
    v_str = row["verdict"].strip().upper()
    target_str = f"{v_str}<|im_end|>\n"
    t_ids = tokenizer.encode(target_str, add_special_tokens=False)
    p_ids = encode_mode_a_prompt_safe(tokenizer, row["question"], row["candidate"], max_len=max_len - len(t_ids))
    if len(p_ids) < 32:
        return None
    full_ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + t_ids
    return full_ids, labels, LABEL_MAP[v_str]


def build_mode_b_text_pair(tokenizer, row: dict[str, Any], max_len: int = 2048) -> tuple[list[int], list[int]] | None:
    """Mode B (Critique-Then-Decide): native Qwen4 reasoning_content -> <think>{critique}</think>Verdict:\\n{V}<|im_end|>."""
    crit = (row.get("critique") or "").strip()
    if not crit:
        return None
    u_txt = format_verifier_user_text(row["question"], row["candidate"])
    v_str = row["verdict"].strip().upper()
    prompt_msgs = [
        {"role": "system", "content": SYS_DECISION_PRO},
        {"role": "user", "content": u_txt},
    ]
    full_msgs = prompt_msgs + [
        {"role": "assistant", "reasoning_content": crit, "content": f"Verdict:\n{v_str}"}
    ]
    p_str = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="high")
    f_str = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="high", preserve_thinking=True)
    p_ids = tokenizer.encode(p_str, add_special_tokens=False)
    f_ids = tokenizer.encode(f_str, add_special_tokens=False)
    if len(f_ids) > max_len or len(f_ids) <= len(p_ids) + 4:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return f_ids, labels


def build_mode_a_mm_sample(
    processor,
    row: dict[str, Any],
    img_root: Path,
    max_len: int = 2048,
    thinking: bool = False,
) -> dict[str, Any] | None:
    img_path = img_root / row["image_relpath"]
    if not img_path.is_file():
        return None
    img = Image.open(img_path).convert("RGB")
    u_txt = format_verifier_user_text(row["question"], row["candidate"], max_q_chars=1600, max_c_chars=1800)
    v_str = row["verdict"].strip().upper()
    prompt_msgs = [
        {"role": "system", "content": SYS_DECISION_PRO},
        {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": u_txt}]},
    ]
    if not thinking:
        p_str = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="off") + "Verdict:\n"
        f_str = p_str + f"{v_str}<|im_end|>\n"
        p_enc = processor(text=[p_str], images=[img], return_tensors="pt")
        f_enc = processor(text=[f_str], images=[img], return_tensors="pt")
        p_len = int(p_enc["input_ids"].shape[1])
        f_ids = f_enc["input_ids"][0]
        if f_ids.shape[0] > max_len or f_ids.shape[0] <= p_len:
            return None
        labels = f_ids.clone()
        labels[:p_len] = -100
        out = {k: v for k, v in f_enc.items()}
        out["labels"] = labels.unsqueeze(0)
        out["verdict_pos"] = p_len - 1
        out["verdict_cls"] = LABEL_MAP[v_str]
        return out
    else:
        crit = (row.get("critique") or "").strip()
        if not crit:
            return None
        full_msgs = prompt_msgs + [{"role": "assistant", "reasoning_content": crit, "content": f"Verdict:\n{v_str}"}]
        p_str = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="high")
        f_str = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="high", preserve_thinking=True)
        p_enc = processor(text=[p_str], images=[img], return_tensors="pt")
        f_enc = processor(text=[f_str], images=[img], return_tensors="pt")
        p_len = int(p_enc["input_ids"].shape[1])
        f_ids = f_enc["input_ids"][0]
        if f_ids.shape[0] > max_len or f_ids.shape[0] <= p_len + 4:
            return None
        labels = f_ids.clone()
        labels[:p_len] = -100
        out = {k: v for k, v in f_enc.items()}
        out["labels"] = labels.unsqueeze(0)
        return out


def get_backbone_and_head(model: nn.Module):
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
    else:
        inner = model
    return inner.model, inner.lm_head


def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = y_score[order]
    i, n = 0, len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def fit_temperature(raw_logits: np.ndarray, y_true: np.ndarray) -> float:
    logits_t = torch.tensor(raw_logits, dtype=torch.float64)
    y_t = torch.tensor(y_true, dtype=torch.long)

    def _nll(t_val: float) -> float:
        return float(F.cross_entropy(logits_t / t_val, y_t).item())

    grid = np.geomspace(0.25, 5.0, 90)
    best_t = float(min(grid, key=_nll))
    fine = np.linspace(max(0.15, best_t / 1.35), min(6.0, best_t * 1.35), 90)
    return float(min(fine, key=_nll))


def compute_decision_metrics(raw_logits: np.ndarray, y_true: np.ndarray, temperature: float = 1.0) -> dict[str, Any]:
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
        if (y_true == ci).sum() > 0:
            f1s.append(f1)

    ar_mask = y_true != 2
    if ar_mask.sum() > 0:
        ar_y = (y_true[ar_mask] == 0).astype(np.int64)
        ar_score = probs[ar_mask, 0] / np.clip(probs[ar_mask, 0] + probs[ar_mask, 1], 1e-9, None)
        verif_auroc = binary_auroc(ar_y, ar_score)
        verif_acc = float(((ar_score >= 0.5).astype(np.int64) == ar_y).mean())
    else:
        verif_auroc, verif_acc = 0.5, 0.0

    ab_y = (y_true == 2).astype(np.int64)
    ab_auroc = binary_auroc(ab_y, probs[:, 2]) if (ab_y.sum() > 0 and (1 - ab_y).sum() > 0) else 1.0

    return {
        "temperature": float(temperature),
        "n": int(len(y_true)),
        "accuracy_3class": acc3,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "verifier_auroc": verif_auroc,
        "verifier_binary_acc": verif_acc,
        "abstain_auroc": ab_auroc,
        "nll": nll,
        "ece": ece,
        "brier": brier,
        "per_class": per_class,
    }


@torch.inference_mode()
def score_text_fast(
    model: nn.Module,
    tokenizer,
    rows: list[dict[str, Any]],
    verdict_token_ids: list[int],
    batch_size: int = 8,
    max_length: int = 1536,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-forward calibrated 3-class probabilities on text items (right-padded, exact 3-row FP32 lm_head)."""
    was_train = model.training
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    backbone, lm_head = get_backbone_and_head(model)
    dev = next(p.device for p in lm_head.parameters())
    v_idx = torch.tensor(verdict_token_ids, device=dev, dtype=torch.long)

    # Encode safely (guaranteed Verdict:\n at last position!) and sort by length for minimal padding waste
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    id_seqs = [encode_mode_a_prompt_safe(tokenizer, r["question"], r["candidate"], max_len=max_length) for r in rows]
    order = sorted(range(len(id_seqs)), key=lambda i: len(id_seqs[i]))
    raw_out = np.zeros((len(id_seqs), 3), dtype=np.float32)

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        chunk = [id_seqs[i] for i in idxs]
        ml = max(len(x) for x in chunk)
        bsz = len(chunk)
        input_ids = torch.full((bsz, ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
        last_pos = torch.zeros(bsz, dtype=torch.long, device=dev)
        for bi, seq in enumerate(chunk):
            L = len(seq)
            input_ids[bi, :L] = torch.tensor(seq, dtype=torch.long, device=dev)
            attn[bi, :L] = 1
            last_pos[bi] = L - 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(input_ids=input_ids, attention_mask=attn, use_cache=False)
            h_last = out.last_hidden_state[torch.arange(bsz, device=dev), last_pos]
        w_v = lm_head.weight[v_idx].float()
        logits3 = F.linear(h_last.float(), w_v)
        if lm_head.bias is not None:
            logits3 = logits3 + lm_head.bias[v_idx].float()
        raw_out[idxs] = logits3.float().cpu().numpy()

    tokenizer.padding_side = orig_side
    if was_train:
        model.train()

    scaled = raw_out / max(float(temperature), 1e-4)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return raw_out, probs


@torch.inference_mode()
def score_mm_fast(
    model: nn.Module,
    processor,
    rows: list[dict[str, Any]],
    img_root: Path,
    verdict_token_ids: list[int],
    max_length: int = 2048,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-forward calibrated 3-class probabilities on native multimodal image+text verification items."""
    was_train = model.training
    model.eval()
    backbone, lm_head = get_backbone_and_head(model)
    dev = next(p.device for p in lm_head.parameters())
    v_idx = torch.tensor(verdict_token_ids, device=dev, dtype=torch.long)
    w_v = lm_head.weight[v_idx].float()

    raw_out = np.zeros((len(rows), 3), dtype=np.float32)
    for i, r in enumerate(rows):
        img = Image.open(img_root / r["image_relpath"]).convert("RGB")
        u_txt = format_verifier_user_text(r["question"], r["candidate"], max_q_chars=1500, max_c_chars=1600)
        msgs = [
            {"role": "system", "content": SYS_DECISION_PRO},
            {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": u_txt}]},
        ]
        p_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="off") + "Verdict:\n"
        enc = processor(text=[p_str], images=[img], return_tensors="pt")
        in_b = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(**in_b, use_cache=False)
            h_last = out.last_hidden_state[:, -1, :]
        logits3 = F.linear(h_last.float(), w_v)
        if lm_head.bias is not None:
            logits3 = logits3 + lm_head.bias[v_idx].float()
        raw_out[i] = logits3[0].float().cpu().numpy()

    if was_train:
        model.train()

    scaled = raw_out / max(float(temperature), 1e-4)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return raw_out, probs


def write_sha256_manifest(model_dir: Path) -> int:
    lines = []
    for p in sorted(model_dir.glob("*.safetensors")):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {p.name}")
    (model_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--micro-text", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--critique-ratio", type=float, default=0.22)
    ap.add_argument("--lora-param-budget", type=int, default=48_000_000)
    ap.add_argument("--lora-ranks", type=str, default="8,16,32,64")
    ap.add_argument("--merge-bf16", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Vectaix C1 Decision Pro (Qwen4-35B-A3B, 56.8B / 3.0B active) Training ===", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    verdict_token_ids = resolve_verdict_token_ids(tokenizer)
    print(f"[INIT] Verdict first-token IDs: {dict(zip(DECISION_VERDICTS, verdict_token_ids))} | pad={pad_id}", flush=True)

    dmap = build_qwen4_device_map(args.model_path)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=dmap,
        attn_implementation="sdpa",
    )
    if isinstance(dmap, dict):
        finalize_qwen4_cpu_ngram(model)
        if hasattr(model, "hf_device_map"):
            delattr(model, "hf_device_map")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Load datasets
    train_text_rows = [json.loads(l) for l in (args.data_dir / "train_text.jsonl").open(encoding="utf-8") if l.strip()]
    train_mm_rows = [json.loads(l) for l in (args.data_dir / "train_mm.jsonl").open(encoding="utf-8") if l.strip()]
    val_v2_rows = [json.loads(l) for l in (args.data_dir / "val_v2.jsonl").open(encoding="utf-8") if l.strip()]
    val_frontier_rows = [json.loads(l) for l in (args.data_dir / "val_frontier.jsonl").open(encoding="utf-8") if l.strip()]
    val_mm_rows = [json.loads(l) for l in (args.data_dir / "val_mm.jsonl").open(encoding="utf-8") if l.strip()]
    val_v2_y = np.array([LABEL_MAP[r["verdict"]] for r in val_v2_rows], dtype=np.int64)
    val_frontier_y = np.array([LABEL_MAP[r["verdict"]] for r in val_frontier_rows], dtype=np.int64)
    val_mm_y = np.array([LABEL_MAP[r["verdict"]] for r in val_mm_rows], dtype=np.int64)

    # Zero-shot pre-training baseline on all 3 held-out suites!
    print("[EPOCH 0] Scoring zero-shot Qwen4-35B-A3B baseline on val_v2 (1,169), val_frontier, val_mm...", flush=True)
    raw0_v2, _ = score_text_fast(model, tokenizer, val_v2_rows, verdict_token_ids, batch_size=8, max_length=args.max_seq_len)
    t0_v2 = fit_temperature(raw0_v2, val_v2_y)
    m0_v2 = compute_decision_metrics(raw0_v2, val_v2_y, temperature=t0_v2)
    raw0_fr, _ = score_text_fast(model, tokenizer, val_frontier_rows, verdict_token_ids, batch_size=8, max_length=args.max_seq_len)
    m0_fr = compute_decision_metrics(raw0_fr, val_frontier_y, temperature=t0_v2)
    raw0_mm, _ = score_mm_fast(model, processor, val_mm_rows, args.img_root, verdict_token_ids, max_length=2048)
    m0_mm = compute_decision_metrics(raw0_mm, val_mm_y, temperature=t0_v2)
    print(
        f"[EPOCH 0 ZERO-SHOT] val_v2: acc3={m0_v2['accuracy_3class']:.4f} auroc={m0_v2['verifier_auroc']:.4f} f1={m0_v2['macro_f1']:.4f} | "
        f"val_fr: auroc={m0_fr['verifier_auroc']:.4f} | val_mm: acc3={m0_mm['accuracy_3class']:.4f} auroc={m0_mm['verifier_auroc']:.4f}",
        flush=True,
    )

    # Encode Mode A (length-bucketed, zero state bleed) + Mode B (Gurobi MILP packed!)
    rng_enc = random.Random(args.seed)
    mode_a_text: list[tuple[list[int], list[int], int]] = []
    mode_b_text: list[tuple[list[int], list[int]]] = []
    for r in train_text_rows:
        p_a = build_mode_a_text_pair(tokenizer, r, max_len=args.max_seq_len)
        if p_a is not None:
            mode_a_text.append(p_a)
        if r.get("critique") and (r["verdict"] == "ABSTAIN" or rng_enc.random() < args.critique_ratio):
            p_b = build_mode_b_text_pair(tokenizer, r, max_len=2048)
            if p_b is not None:
                mode_b_text.append(p_b)

    print(f"[DATA] Encoded Mode A text={len(mode_a_text)} | Mode B text={len(mode_b_text)} | MM rows={len(train_mm_rows)}", flush=True)

    # Gurobi 14.0 MILP Sequence Packing on Mode B Critique-Then-Decide traces
    b_lengths = [len(x[0]) for x in mode_b_text]
    b_bins, pack_stats = exact_sequence_bin_packing(b_lengths, max_seq_len=3072)
    packed_mode_b: list[dict[str, torch.Tensor]] = []
    for members in b_bins:
        c_ids, c_lbl = [], []
        for idx in members:
            ids, lbl = mode_b_text[idx]
            c_ids.extend(ids)
            c_lbl.extend(lbl)
        t_ids = torch.tensor([c_ids[:3072]], dtype=torch.long)
        t_lbl = torch.tensor([c_lbl[:3072]], dtype=torch.long)
        packed_mode_b.append({"input_ids": t_ids, "attention_mask": torch.ones_like(t_ids), "labels": t_lbl})
    print("GUROBI_PACK_STATS_MODE_B:", json.dumps(pack_stats), flush=True)
    (args.out_dir / "gurobi_pack_stats.json").write_text(json.dumps(pack_stats, indent=2), encoding="utf-8")

    # Length-bucket Mode A text into micro-batches of args.micro_text (zero cross-example Gated DeltaNet bleed!)
    mode_a_text.sort(key=lambda x: len(x[0]))
    mode_a_batches: list[dict[str, Any]] = []
    for s in range(0, len(mode_a_text), args.micro_text):
        ch = mode_a_text[s : s + args.micro_text]
        ml = max(len(x[0]) for x in ch)
        bsz = len(ch)
        in_ids = torch.full((bsz, ml), pad_id, dtype=torch.long)
        lbls = torch.full((bsz, ml), -100, dtype=torch.long)
        attn = torch.zeros((bsz, ml), dtype=torch.long)
        v_pos = torch.zeros(bsz, dtype=torch.long)
        v_cls = torch.zeros(bsz, dtype=torch.long)
        for bi, (ids, lbl, cls_i) in enumerate(ch):
            L = len(ids)
            in_ids[bi, :L] = torch.tensor(ids, dtype=torch.long)
            lbls[bi, :L] = torch.tensor(lbl, dtype=torch.long)
            attn[bi, :L] = 1
            # First non -100 position is the verdict token; its predicting hidden state is at pos - 1
            first_t = next(j for j, v in enumerate(lbl) if v != -100)
            v_pos[bi] = first_t - 1
            v_cls[bi] = cls_i
        mode_a_batches.append({
            "kind": "mode_a_text",
            "input_ids": in_ids,
            "attention_mask": attn,
            "labels": lbls,
            "verdict_pos": v_pos,
            "verdict_cls": v_cls,
        })

    # Discover 42 Qwen4 LoRA module groups & run Gurobi 14.0 Heterogeneous LoRA Knapsack
    target_names, layer_groups = discover_qwen4_lora_targets(model)
    probe_batches: list[dict[str, torch.Tensor]] = []
    for b in mode_a_batches[:4]:
        probe_batches.append({"input_ids": b["input_ids"], "attention_mask": b["attention_mask"], "labels": b["labels"]})
    for b in packed_mode_b[:3]:
        probe_batches.append(b)
    for r in train_mm_rows[:6]:
        mm_b = build_mode_a_mm_sample(processor, r, args.img_root, max_len=2048, thinking=False)
        if mm_b is not None:
            probe_batches.append({k: v for k, v in mm_b.items() if k not in ("verdict_pos", "verdict_cls")})
        if len(probe_batches) >= 12:
            break

    rank_choices = [int(x) for x in args.lora_ranks.split(",") if x.strip()]
    group_costs = {gid: sum(c for _, c in pairs) for gid, pairs in layer_groups.items()}
    model, sensitivities = probe_layer_sensitivities(model, target_names, layer_groups, probe_batches)
    group_ranks, rank_stats = adaptive_moe_lora_ranks(
        sensitivities, group_costs, rank_choices=rank_choices, total_param_budget=args.lora_param_budget
    )
    rank_pattern, alpha_pattern = {}, {}
    for gid, pairs in layer_groups.items():
        rg = group_ranks[gid]
        for mname, _ in pairs:
            rank_pattern[mname] = rg
            alpha_pattern[mname] = rg * 2

    gurobi_lora_report = {"rank_stats": rank_stats, "group_ranks": group_ranks, "group_sensitivities": sensitivities}
    print("GUROBI_LORA_REPORT:", json.dumps(rank_stats), flush=True)
    (args.out_dir / "gurobi_lora_ranks.json").write_text(json.dumps(gurobi_lora_report, indent=2), encoding="utf-8")

    lora_cfg = LoraConfig(
        r=rank_choices[len(rank_choices) // 2],
        lora_alpha=rank_choices[len(rank_choices) // 2] * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_names,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    # Build unified training schedule: Mode A text batches + Mode B packed batches + Multimodal Mode A (and 20% Mode B)
    mm_items: list[tuple[dict[str, Any], bool]] = []
    for r in train_mm_rows:
        mm_items.append((r, False))
        if r.get("critique") and (r["verdict"] == "ABSTAIN" or rng_enc.random() < 0.15):
            mm_items.append((r, True))

    schedule: list[tuple[str, Any]] = []
    for b in mode_a_batches:
        schedule.append(("mode_a_text", b))
    for b in packed_mode_b:
        schedule.append(("mode_b_text", b))
    for item in mm_items:
        schedule.append(("mm", item))

    total_micro = len(schedule) * args.epochs
    total_steps = math.ceil(total_micro / args.grad_accum)
    warmup_steps = max(20, int(total_steps * 0.06))
    print(f"[TRAIN] Micro-batches/epoch={len(schedule)} (ModeA_txt={len(mode_a_batches)}, ModeB_txt={len(packed_mode_b)}, MM={len(mm_items)}) -> {total_steps} optim steps", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    backbone, lm_head = get_backbone_and_head(model)
    dev = next(p.device for p in lm_head.parameters())
    v_idx = torch.tensor(verdict_token_ids, device=dev, dtype=torch.long)

    metrics_path = args.out_dir / "decision_pro_metrics.jsonl"
    global_step = 0
    best_sel = -1.0
    best_calib: dict[str, Any] = {}
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng_ep = random.Random(args.seed + epoch * 997)
        rng_ep.shuffle(schedule)
        optim.zero_grad(set_to_none=True)
        acc_loss = 0.0
        micro_cnt = 0

        for idx, (kind, payload) in enumerate(schedule):
            try:
                if kind == "mode_a_text":
                    in_ids = payload["input_ids"].to(dev, non_blocking=True)
                    attn = payload["attention_mask"].to(dev, non_blocking=True)
                    lbls = payload["labels"].to(dev, non_blocking=True)
                    v_pos = payload["verdict_pos"].to(dev, non_blocking=True)
                    v_cls = payload["verdict_cls"].to(dev, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out_bb = backbone(input_ids=in_ids, attention_mask=attn, use_cache=False)
                        h_all = out_bb.last_hidden_state
                        # Direct 3-class calibrated loss at exact single-forward position
                        h_v = h_all[torch.arange(in_ids.size(0), device=dev), v_pos]
                        logits3 = F.linear(h_v.float(), lm_head.weight[v_idx].float())
                        if lm_head.bias is not None:
                            logits3 = logits3 + lm_head.bias[v_idx].float()
                        loss_3c = F.cross_entropy(logits3, v_cls)
                        # Full-vocab CE strictly at labeled verdict + <|im_end|> positions (tiny slice: ~8 tokens!)
                        h_shift = h_all[:, :-1, :].reshape(-1, h_all.size(-1))
                        t_shift = lbls[:, 1:].reshape(-1)
                        vm = t_shift != -100
                        loss_lm = F.cross_entropy(lm_head(h_shift[vm]).float(), t_shift[vm])
                        loss = 0.55 * loss_3c + 0.45 * loss_lm

                elif kind == "mode_b_text":
                    in_b = {k: v.to(dev, non_blocking=True) for k, v in payload.items()}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(**in_b).loss

                else:  # multimodal
                    row, is_th = payload
                    mm_b = build_mode_a_mm_sample(processor, row, args.img_root, max_len=2048, thinking=is_th)
                    if mm_b is None:
                        continue
                    v_pos_s = mm_b.pop("verdict_pos", None)
                    v_cls_s = mm_b.pop("verdict_cls", None)
                    in_b = {k: (v.to(dev, non_blocking=True) if hasattr(v, "to") else v) for k, v in mm_b.items()}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if not is_th and v_pos_s is not None:
                            lbls = in_b.pop("labels")
                            out_bb = backbone(**in_b, use_cache=False)
                            h_all = out_bb.last_hidden_state
                            h_v = h_all[:, v_pos_s, :]
                            logits3 = F.linear(h_v.float(), lm_head.weight[v_idx].float())
                            if lm_head.bias is not None:
                                logits3 = logits3 + lm_head.bias[v_idx].float()
                            loss_3c = F.cross_entropy(logits3, torch.tensor([v_cls_s], device=dev, dtype=torch.long))
                            h_shift = h_all[:, :-1, :].reshape(-1, h_all.size(-1))
                            t_shift = lbls[:, 1:].reshape(-1)
                            vm = t_shift != -100
                            loss_lm = F.cross_entropy(lm_head(h_shift[vm]).float(), t_shift[vm])
                            loss = 0.55 * loss_3c + 0.45 * loss_lm
                        else:
                            loss = model(**in_b).loss

                if not torch.isfinite(loss):
                    optim.zero_grad(set_to_none=True)
                    continue
                (loss / float(args.grad_accum)).backward()
                acc_loss += float(loss.detach().item())
                micro_cnt += 1
            except torch.cuda.OutOfMemoryError:
                print(f"[WARN] OOM on {kind} at idx={idx}; skipping", flush=True)
                optim.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue

            is_last = (idx + 1) == len(schedule)
            if micro_cnt >= args.grad_accum or (is_last and micro_cnt > 0):
                global_step += 1
                gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                avg_l = acc_loss / micro_cnt
                acc_loss, micro_cnt = 0.0, 0
                if global_step == 1 or global_step % 25 == 0 or is_last:
                    el = time.time() - t0
                    peak_gb = torch.cuda.max_memory_allocated() / 1e9
                    rec = {
                        "epoch": epoch, "step": global_step, "total_steps": total_steps,
                        "loss": round(avg_l, 4), "lr": round(sched.get_last_lr()[0], 8),
                        "grad_norm": round(gn, 3), "peak_gb": round(peak_gb, 2), "elapsed_s": round(el, 1),
                    }
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")
                    print(
                        f"[dp-train] ep={epoch} step={global_step}/{total_steps} loss={avg_l:.4f} "
                        f"lr={sched.get_last_lr()[0]:.2e} gn={gn:.2f} vram={peak_gb:.1f}GB t={el/60:.1f}m",
                        flush=True,
                    )

        # End-of-epoch full validation + post-hoc Temperature Scaling
        raw_v2, _ = score_text_fast(model, tokenizer, val_v2_rows, verdict_token_ids, batch_size=8, max_length=args.max_seq_len)
        m_v2_raw = compute_decision_metrics(raw_v2, val_v2_y, temperature=1.0)
        t_star = fit_temperature(raw_v2, val_v2_y)
        m_v2_cal = compute_decision_metrics(raw_v2, val_v2_y, temperature=t_star)

        raw_fr, _ = score_text_fast(model, tokenizer, val_frontier_rows, verdict_token_ids, batch_size=8, max_length=args.max_seq_len)
        m_fr_cal = compute_decision_metrics(raw_fr, val_frontier_y, temperature=t_star)

        raw_mm, _ = score_mm_fast(model, processor, val_mm_rows, args.img_root, verdict_token_ids, max_length=2048)
        m_mm_cal = compute_decision_metrics(raw_mm, val_mm_y, temperature=t_star)

        sel = 0.45 * m_v2_cal["verifier_auroc"] + 0.35 * m_v2_cal["macro_f1"] + 0.20 * m_mm_cal["verifier_auroc"]
        print(
            f"[VAL ep={epoch}] val_v2(1169): acc3={m_v2_cal['accuracy_3class']:.4f} f1={m_v2_cal['macro_f1']:.4f} "
            f"auroc={m_v2_cal['verifier_auroc']:.4f} abst_f1={m_v2_cal['per_class']['ABSTAIN']['f1']:.4f} "
            f"T*={t_star:.4f} ECE={m_v2_raw['ece']:.4f}->{m_v2_cal['ece']:.4f} | "
            f"val_fr: acc3={m_fr_cal['accuracy_3class']:.4f} auroc={m_fr_cal['verifier_auroc']:.4f} | "
            f"val_mm: acc3={m_mm_cal['accuracy_3class']:.4f} auroc={m_mm_cal['verifier_auroc']:.4f}",
            flush=True,
        )
        if sel > best_sel:
            best_sel = sel
            adapter_dir = args.out_dir / "adapter_best"
            model.save_pretrained(adapter_dir)
            best_calib = {
                "model_name": "Vectaix C1 Decision Pro",
                "backbone": "Qwen/Qwen4-35B-A3B",
                "total_params": "56.8B (3.0B active)",
                "best_epoch": epoch,
                "verdict_labels": list(DECISION_VERDICTS),
                "verdict_token_ids": verdict_token_ids,
                "temperature": t_star,
                "zero_shot_val_v2": m0_v2,
                "zero_shot_val_frontier": m0_fr,
                "zero_shot_val_mm": m0_mm,
                "val_v2_raw": m_v2_raw,
                "val_v2_calibrated": m_v2_cal,
                "val_frontier_calibrated": m_fr_cal,
                "val_mm_calibrated": m_mm_cal,
                "gurobi_lora_rank_stats": rank_stats,
                "gurobi_mode_b_pack_stats": pack_stats,
            }
            (args.out_dir / "decision_pro_calibration.json").write_text(json.dumps(best_calib, indent=2), encoding="utf-8")

    # Modality-Decoupled WiSE-FT sweep on adapter_best before lossless BF16 export!
    if args.merge_bf16:
        print("=== Running Modality-Decoupled WiSE-FT Sweep on Held-Out Validation ===", flush=True)
        # Save original lora_B weights on CPU so we can test (1.0, 1.0), (1.0, 0.35), (0.8, 0.0) cleanly
        orig_B: dict[str, tuple[bool, torch.Tensor]] = {}
        for name, mod in model.named_modules():
            if hasattr(mod, "base_layer") and hasattr(mod, "lora_B"):
                is_vis = (".visual." in name) or (".vision" in name)
                for an, bl in mod.lora_B.items():
                    orig_B[f"{name}::{an}"] = (is_vis, bl.weight.detach().cpu().clone())

        sweep_results = []
        best_cfg = (1.0, 1.0)
        best_comb = -1.0
        best_t_final = best_calib["temperature"]
        best_m_v2 = best_calib["val_v2_calibrated"]
        best_m_fr = best_calib["val_frontier_calibrated"]
        best_m_mm = best_calib["val_mm_calibrated"]

        for lam_l, lam_v in [(1.0, 1.0), (1.0, 0.35), (0.80, 0.0)]:
            with torch.no_grad():
                for name, mod in model.named_modules():
                    if hasattr(mod, "base_layer") and hasattr(mod, "lora_B"):
                        for an, bl in mod.lora_B.items():
                            is_vis, w0 = orig_B[f"{name}::{an}"]
                            lam = lam_v if is_vis else lam_l
                            bl.weight.copy_(w0.to(bl.weight.device, dtype=bl.weight.dtype) * lam)
            r_v2, _ = score_text_fast(model, tokenizer, val_v2_rows, verdict_token_ids, batch_size=8, max_length=args.max_seq_len)
            ts = fit_temperature(r_v2, val_v2_y)
            mv2 = compute_decision_metrics(r_v2, val_v2_y, temperature=ts)
            r_fr, _ = score_text_fast(model, tokenizer, val_frontier_rows, verdict_token_ids, batch_size=8, max_length=args.max_seq_len)
            mfr = compute_decision_metrics(r_fr, val_frontier_y, temperature=ts)
            r_mm, _ = score_mm_fast(model, processor, val_mm_rows, args.img_root, verdict_token_ids, max_length=2048)
            mmm = compute_decision_metrics(r_mm, val_mm_y, temperature=ts)
            comb = 0.45 * mv2["verifier_auroc"] + 0.30 * mv2["macro_f1"] + 0.25 * mmm["verifier_auroc"]
            rec = {
                "lambda_lang": lam_l, "lambda_vis": lam_v, "T_star": ts, "combined_score": comb,
                "val_v2_acc3": mv2["accuracy_3class"], "val_v2_f1": mv2["macro_f1"], "val_v2_auroc": mv2["verifier_auroc"], "val_v2_ece": mv2["ece"],
                "val_fr_auroc": mfr["verifier_auroc"], "val_mm_acc3": mmm["accuracy_3class"], "val_mm_auroc": mmm["verifier_auroc"],
            }
            sweep_results.append(rec)
            print("[WISE-FT SWEEP]", json.dumps(rec), flush=True)
            if comb > best_comb:
                best_comb = comb
                best_cfg = (lam_l, lam_v)
                best_t_final = ts
                best_m_v2, best_m_fr, best_m_mm = mv2, mfr, mmm

        # Restore optimal (lam_l, lam_v) and merge losslessly into BF16!
        lam_l, lam_v = best_cfg
        print(f"=== Merging Optimal WiSE-FT (lambda_lang={lam_l}, lambda_vis={lam_v}, T*={best_t_final:.4f}) to Lossless BF16 ===", flush=True)
        with torch.no_grad():
            for name, mod in model.named_modules():
                if hasattr(mod, "base_layer") and hasattr(mod, "lora_B"):
                    tgt_dev = mod.base_layer.weight.device
                    mod.lora_A.to(tgt_dev)
                    mod.lora_B.to(tgt_dev)
                    for an, bl in mod.lora_B.items():
                        is_vis, w0 = orig_B[f"{name}::{an}"]
                        lam = lam_v if is_vis else lam_l
                        bl.weight.copy_(w0.to(tgt_dev, dtype=bl.weight.dtype) * lam)

        merged = model.merge_and_unload()
        del model, orig_B
        gc.collect()
        torch.cuda.empty_cache()

        merged_dir = args.out_dir / "vectaix-c1-decision-pro-bf16"
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
        processor.save_pretrained(merged_dir)
        # Copy any custom Qwen4 modeling/tokenizer/chat_template files for standalone trust_remote_code loading
        src_base = Path(args.model_path)
        for pat in ("*.py", "*.tiktoken", "chat_template*"):
            for fp in src_base.glob(pat):
                dst = merged_dir / fp.name
                if not dst.exists():
                    shutil.copy2(fp, dst)
        n_shards = write_sha256_manifest(merged_dir)

        best_calib["wiseft_sweep"] = sweep_results
        best_calib["selected_lambda_lang"] = lam_l
        best_calib["selected_lambda_vis"] = lam_v
        best_calib["temperature"] = best_t_final
        best_calib["val_v2_calibrated"] = best_m_v2
        best_calib["val_frontier_calibrated"] = best_m_fr
        best_calib["val_mm_calibrated"] = best_m_mm
        best_calib["bf16_shards"] = n_shards
        (args.out_dir / "decision_pro_calibration.json").write_text(json.dumps(best_calib, indent=2), encoding="utf-8")
        (merged_dir / "decision_calibration.json").write_text(json.dumps(best_calib, indent=2), encoding="utf-8")
        print(f"=== COMPLETE: Exported {n_shards} BF16 shards with SHA256SUMS -> {merged_dir} ===", flush=True)


if __name__ == "__main__":
    main()
