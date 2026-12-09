"""Model registry, Qwen3.5 native Hybrid Thinking chat formatting, and verified export utilities for Vectaix C1."""
import hashlib
import json
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

C1_MODELS = {
    "vectaix-c1-lite": {
        "display_name": "Vectaix C1 Lite",
        "model_id": "vectaix-c1-lite",
        "base_repo": "Qwen/Qwen3.5-0.8B-Base",
        "instruct_ref": "Qwen/Qwen3.5-0.8B",
        "cpt_tokens_target": 420_000_000,
        "cpt_lr": 3e-5,
        "cpt_micro": 4,
        "cpt_accum": 32,
        "sft_lr": 2e-5,
        "sft_epochs": 3,
        "sft_micro": 4,
        "sft_accum": 8,
        "grpo_steps": 400,
        "grpo_lr": 1.5e-6,
        "grpo_prompts": 4,
        "grpo_group": 8,
        "grpo_max_new": 640,
        "use_8bit_optim": False,
        "drive_prefix": "vectaix-c1-lite",
    },
    "vectaix-c1": {
        "display_name": "Vectaix C1",
        "model_id": "vectaix-c1",
        "base_repo": "Qwen/Qwen3.5-4B-Base",
        "instruct_ref": "Qwen/Qwen3.5-4B",
        "cpt_tokens_target": 262_144_000,
        "cpt_lr": 1.5e-5,
        "cpt_micro": 2,
        "cpt_accum": 64,
        "sft_lr": 1.2e-5,
        "sft_epochs": 3,
        "sft_micro": 2,
        "sft_accum": 16,
        "grpo_steps": 400,
        "grpo_lr": 1e-6,
        "grpo_prompts": 4,
        "grpo_group": 8,
        "grpo_max_new": 640,
        "use_8bit_optim": True,
        "drive_prefix": "vectaix-c1",
    },
    "vectaix-c1-pro": {
        "display_name": "Vectaix C1 Pro",
        "model_id": "vectaix-c1-pro",
        "base_repo": "Qwen/Qwen3.5-9B-Base",
        "instruct_ref": "Qwen/Qwen3.5-9B",
        "cpt_tokens_target": 157_286_400,
        "cpt_lr": 1e-5,
        "cpt_micro": 1,
        "cpt_accum": 128,
        "sft_lr": 6e-6,
        "sft_epochs": 2,
        "sft_micro": 1,
        "sft_accum": 32,
        "grpo_steps": 350,
        "grpo_lr": 6e-7,
        "grpo_prompts": 4,
        "grpo_group": 8,
        "grpo_max_new": 1280,
        "use_8bit_optim": True,
        "drive_prefix": "vectaix-c1-pro",
    },
    "vectaix-c1-decision": {
        "display_name": "Vectaix C1 Decision",
        "model_id": "vectaix-c1-decision",
        "base_repo": "vectaix-c1",
        "instruct_ref": "Qwen/Qwen3.5-4B",
        "use_8bit_optim": True,
        "drive_prefix": "vectaix-c1-decision",
    },
    "vectaix-c1-exp": {
        "display_name": "Vectaix C1 Exp",
        "model_id": "vectaix-c1-exp",
        "base_repo": "from-scratch-dense-llama-1b",
        "instruct_ref": None,
        "use_8bit_optim": False,
        "drive_prefix": "vectaix-c1-exp",
    },
}

# Exact Qwen3.5 native Hybrid Thinking ChatML format:
#   Thinking mode: <|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n{cot}\n</think>\n\n{ans}<|im_end|>\n
#   Direct mode:   <|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{ans}<|im_end|>\n
def format_c1_prompt(question: str, thinking: bool = True) -> str:
    prefix = f"<|im_start|>user\n{question.strip()}<|im_end|>\n<|im_start|>assistant\n"
    if thinking:
        return prefix + "<think>\n"
    return prefix + "<think>\n\n</think>\n\n"


def format_c1_completion(reasoning: str, answer: str, thinking: bool = True) -> str:
    ans = answer.strip()
    if thinking:
        cot = reasoning.strip()
        return f"{cot}\n</think>\n\n{ans}<|im_end|>\n"
    return f"{ans}<|im_end|>\n"


DECISION_SYSTEM_PROMPT = (
    "You are Vectaix C1 Decision, a calibrated bilingual chemistry reasoning verifier and decision gate. "
    "Inspect the chemistry question and candidate response for physical, mathematical, stoichiometric, unit, "
    "and format correctness, then emit exactly one verdict: ACCEPT (verified correct), REJECT (chemistry, math, "
    "unit, or format error), or ABSTAIN (missing required parameters, ill-posed prompt, or unreliable numerical guess)."
)

DECISION_VERDICTS = ("ACCEPT", "REJECT", "ABSTAIN")


def truncate_candidate(candidate: str, max_chars: int = 1800) -> str:
    text = candidate.strip()
    if len(text) <= max_chars:
        return text
    head = max_chars // 3
    tail = max_chars - head - 24
    return text[:head].rstrip() + "\n...[truncated]...\n" + text[-tail:].lstrip()


def format_decision_prompt(question: str, candidate: str, thinking: bool = False) -> str:
    cand = truncate_candidate(candidate)
    user_body = f"[Question]\n{question.strip()}\n\n[Candidate Response]\n{cand}"
    prefix = (
        f"<|im_start|>system\n{DECISION_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_body}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if thinking:
        return prefix + "<think>\n"
    return prefix + "<think>\n\n</think>\n\nVerdict:\n"


def format_decision_target(verdict: str, critique: str = "", thinking: bool = False) -> str:
    v = verdict.strip().upper()
    assert v in DECISION_VERDICTS, f"Invalid verdict: {verdict}"
    if thinking:
        return f"{critique.strip()}\n</think>\n\nVerdict:\n{v}<|im_end|>\n"
    return f"{v}<|im_end|>\n"


def chunked_causal_lm_loss(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    shift: bool = True,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, int]:
    """Exact cross-entropy over large vocab (248K) via checkpointed chunked lm_head projection."""
    out = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state
    if shift:
        hidden = hidden[:, :-1, :].contiguous()
        targets = labels[:, 1:].contiguous()
    else:
        targets = labels
    hidden_flat = hidden.reshape(-1, hidden.size(-1))
    targets_flat = targets.reshape(-1)
    valid_mask = targets_flat != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return hidden_flat.sum() * 0.0, 0

    h_valid = hidden_flat[valid_mask]
    t_valid = targets_flat[valid_mask]
    lm_head = model.lm_head

    def _chunk_ce(h_c, t_c):
        return F.cross_entropy(lm_head(h_c).float(), t_c, reduction="sum")

    loss_sum = torch.zeros((), device=input_ids.device, dtype=torch.float32)
    for start in range(0, n_valid, chunk_size):
        h_c = h_valid[start : start + chunk_size]
        t_c = t_valid[start : start + chunk_size]
        if torch.is_grad_enabled():
            loss_sum = loss_sum + checkpoint(_chunk_ce, h_c, t_c, use_reentrant=False)
        else:
            loss_sum = loss_sum + _chunk_ce(h_c, t_c)
    return loss_sum / float(n_valid), n_valid


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hf_dir(hf_dir: Path) -> int:
    sums = hf_dir / "SHA256SUMS"
    if not sums.is_file():
        raise FileNotFoundError(f"Missing SHA256SUMS in {hf_dir}")
    verified = 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, name = line.split(None, 1)
        fp = hf_dir / name.strip()
        if not fp.is_file():
            raise FileNotFoundError(f"Missing file {fp}")
        actual = sha256_file(fp)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fp}: {actual} != {expected}")
        verified += 1
    return verified


def export_verified_c1_hf(
    model,
    tokenizer,
    out_dir: Path,
    meta: dict,
    max_shard_size: str = "250MB",
    chat_template_src: Path | None = None,
):
    tmp = out_dir.with_name(out_dir.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    # Save BF16 sharded safetensors directly from CPU copy without disturbing GPU training weights
    cpu_state = {
        k: v.detach().to("cpu", torch.bfloat16).contiguous()
        for k, v in model.state_dict().items()
    }
    model.save_pretrained(
        tmp,
        state_dict=cpu_state,
        max_shard_size=max_shard_size,
        safe_serialization=True,
    )
    del cpu_state
    tokenizer.save_pretrained(tmp)
    if chat_template_src and chat_template_src.is_file():
        shutil.copyfile(chat_template_src, tmp / "chat_template.jinja")
    (tmp / "progress.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"{sha256_file(p)}  {p.name}\n"
        for p in sorted(f for f in tmp.iterdir() if f.is_file() and f.name != "SHA256SUMS")
    ]
    (tmp / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return out_dir
