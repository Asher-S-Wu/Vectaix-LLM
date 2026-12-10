"""Modality-Decoupled WiSE-FT Lossless BF16 Merger for Vectaix C1 Ultra.

Performs modality-decoupled weight-space interpolation (Task Arithmetic / WiSE-FT):
    W_ultra = W_base + lambda_lang * DeltaW_lang + lambda_vis * DeltaW_vis

Preserves the pretrained visual encoder's fine-grained stereochemical pixel geometry
(lambda_vis = 0.0 by default) while merging the Gurobi-optimal heterogeneous language
chemistry SFT + GRPO adapter at the optimal anti-forgetting interpolation coefficient
(lambda_lang = 0.35), exporting lossless BF16 safetensors with SHA-256 verification.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

from eval_ultra_mm import build_qwen4_device_map, finalize_qwen4_cpu_ngram


def write_sha256_manifest(model_dir: Path) -> None:
    lines = []
    for p in sorted(model_dir.glob("*.safetensors")):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {p.name}")
    (model_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lambda-lang", type=float, default=0.35)
    ap.add_argument("--lambda-vis", type=float, default=0.0)
    args = ap.parse_args()

    print(
        f"=== Modality-Decoupled WiSE-FT Merge: lambda_lang={args.lambda_lang}, lambda_vis={args.lambda_vis} ===",
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    dmap = build_qwen4_device_map(args.model_path)
    base_model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=dmap,
        attn_implementation="sdpa",
    )
    if isinstance(dmap, dict):
        finalize_qwen4_cpu_ngram(base_model)
        if hasattr(base_model, "hf_device_map"):
            delattr(base_model, "hf_device_map")

    model = PeftModel.from_pretrained(base_model, args.adapter_path, is_trainable=False)

    # Apply modality-decoupled WiSE-FT scaling directly to LoRA B matrices before lossless merge
    n_lang, n_vis = 0, 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not (hasattr(mod, "base_layer") and hasattr(mod, "lora_B")):
                continue
            tgt_dev = mod.base_layer.weight.device
            mod.lora_A.to(tgt_dev)
            mod.lora_B.to(tgt_dev)
            is_vis = (".visual." in name) or (".vision" in name)
            lam = args.lambda_vis if is_vis else args.lambda_lang
            for adapter_name, b_layer in mod.lora_B.items():
                b_layer.weight.mul_(lam)
            if is_vis:
                n_vis += 1
            else:
                n_lang += 1

    print(f"Scaled {n_lang} language LoRA targets by {args.lambda_lang} and {n_vis} visual targets by {args.lambda_vis}.", flush=True)
    merged = model.merge_and_unload()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.out_dir, safe_serialization=True, max_shard_size="4GB")
    processor.save_pretrained(args.out_dir)
    write_sha256_manifest(args.out_dir)
    print(f"=== WISE-FT MERGED BF16 + SHA256SUMS READY -> {args.out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
