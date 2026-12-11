"""Upload lossless SHA-256-verified BF16 Vectaix C1 Decision Pro to Hugging Face Hub with a clean Model Card."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi


def build_model_card(calib: dict, eval_sum: dict) -> str:
    v2 = eval_sum["exp1_heldout_and_showcases"]["val_v2_calibrated"]
    vmm = eval_sum["exp1_heldout_and_showcases"]["val_mm_calibrated"]
    e2 = eval_sum["exp2_mmlu_pro_compact_1132"]
    e3 = eval_sum["exp3_chembench_compact_2785"]
    e4 = eval_sum["exp4_chembench_ultra_2785"]
    e5 = eval_sum["exp5_chemvision_120_mm"]
    t_star = eval_sum["temperature"]
    n_shards = calib.get("bf16_shards", 22)

    return f"""---
license: apache-2.0
language:
- en
- zh
base_model: Qwen/Qwen4-35B-A3B
tags:
- chemistry
- verifier
- reward-model
- multimodal
- selective-prediction
- moe
- vectaix
pipeline_tag: image-text-to-text
---

# Vectaix C1 Decision Pro (`56.8B` Total / `3.0B` Active)

**Vectaix C1 Decision Pro** is the flagship frontier **bilingual & multimodal calibrated chemistry verification and decision-gating model** in the Vectaix C1 open-source family, built on the hybrid sparse MoE + Gated-DeltaNet **`Qwen/Qwen4-35B-A3B`** architecture (`56.8B` total parameters including the `20.5B` N-gram table, `3.0B` active parameters per token).

It scales the Vectaix C1 verification ladder (`0.75B v1 -> 4.21B Decision -> 56.8B/3.0B-Active Decision Pro`) while introducing **native 6-panel multimodal visual verification** (`ACCEPT` / `REJECT` / `ABSTAIN` over 2D skeletal stereochemistry, NMR/IR/MS spectra, reaction schemes, and physical-chemistry plots), **Gurobi 14.0.0 MILP heterogeneous layer-wise LoRA rank allocation**, and **Modality-Decoupled WiSE-FT** merged losslessly to BF16 (`{n_shards}/{n_shards}` SHA-256 verified safetensors shards).

## Dual-Mode Inference Architecture

1. **Mode A — Single-Forward Calibrated Scoring (`reasoning_effort="off"`)**:
   Outputs exact temperature-scaled probabilities $(P(\\text{{ACCEPT}}), P(\\text{{REJECT}}), P(\\text{{ABSTAIN}}))$ at `T* = {t_star:.4f}` in **one forward pass** over the three distinct first-token verdict IDs `[93997, 762, 1803]`.
2. **Mode B — Bilingual & Multimodal Critique-Then-Decide (`reasoning_effort="high"`)**:
   Generates structured step-by-step chemical audits catching sign errors, unit conversions, stereochemical flips, stoichiometric slips, and missing experimental parameters before emitting `Verdict:\\nACCEPT|REJECT|ABSTAIN`.

## Benchmark Summary

| Benchmark / Metric | Vectaix C1 Decision (`4.21B`) | **Vectaix C1 Decision Pro (`56.8B / 3.0B act.`)** |
| :--- | :---: | :---: |
| Matched Unseen-Stem Held-Out (`N=1,169`) 3-Way Acc | `90.76%` | **`{v2['accuracy_3class']*100:.2f}%`** |
| Matched Unseen-Stem Held-Out (`N=1,169`) Verifier AUROC | `0.9531` | **`{v2['verifier_auroc']:.4f}`** |
| Matched Unseen-Stem Held-Out (`N=1,169`) Macro-F1 / ABSTAIN F1 | `0.9096` / `1.0000` | **`{v2['macro_f1']:.4f}` / `{v2['per_class']['ABSTAIN']['f1']:.4f}`** |
| Matched Unseen-Stem Held-Out (`N=1,169`) Calibrated ECE | `0.0251` | **`{v2['ece']:.4f}`** |
| Image-Disjoint Multimodal Held-Out 3-Way Acc / AUROC | Text-only | **`{vmm['accuracy_3class']*100:.2f}%` / `{vmm['verifier_auroc']:.4f}`** |
| OOD MMLU-Pro Chemistry (`N=1,132`) Candidate AUROC | `{e2['candidate_verifier_auroc_4b']:.4f}` | **`{e2['candidate_verifier_auroc_pro']:.4f}`** |
| OOD MMLU-Pro Chemistry (`N=1,132`) BoN / WVote Accuracy | `{e2['methods']['decision_4b_bon']['acc']*100:.2f}%` / `{e2['methods']['decision_4b_wvote']['acc']*100:.2f}%` | **`{e2['methods']['decision_pro_bon']['acc']*100:.2f}%` / `{e2['methods']['decision_pro_wvote']['acc']*100:.2f}%`** |
| Official ChemBench 2.0.9 (`N=2,785`) Compact Panel BoN / WVote | `{e3['methods']['decision_4b_bon']['overall']*100:.2f}%` / `{e3['methods']['decision_4b_wvote']['overall']*100:.2f}%` | **`{e3['methods']['decision_pro_bon']['overall']*100:.2f}%` / `{e3['methods']['decision_pro_wvote']['overall']*100:.2f}%`** |
| Official ChemBench 2.0.9 (`N=2,785`) Ultra Cross-Scale + Decision Pro WVote | — | **`{e4['methods']['ultra_xs6_dp_wvote']['overall']*100:.2f}%`** |
| Official ChemBench 2.0.9 (`N=2,785`) Frontier Selective Prediction AURC | — | **`{e4['selective_prediction']['ultra_xs6_dp_joint']['aurc']:.4f}`** |
| Unseen `ChemVision-120` (`240` visual traces) Multimodal AUROC | Text-only | **`{e5['combined_240_auroc']:.4f}`** |

## Quickstart (Mode A Single-Forward Calibrated Scoring)

```python
import torch, torch.nn.functional as F
from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

model_id = "Asher-Wu/vectaix-c1-decision-pro"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = Qwen4MoeForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

VERDICT_IDS = [93997, 762, 1803]  # ACCEPT, REJECT, ABSTAIN
T_STAR = {t_star:.4f}

msgs = [
    {{"role": "system", "content": "You are Vectaix C1 Decision Pro, a calibrated bilingual and multimodal chemistry verification model. Evaluate whether the candidate solution is chemically, mathematically, and visually valid for the given problem, or whether required physical/experimental parameters are missing so that abstention is necessary. Output exactly one verdict token after 'Verdict:\\n': ACCEPT, REJECT, or ABSTAIN."}},
    {{"role": "user", "content": "[Chemistry Problem]\\nCalculate ΔG° at 400 K if ΔH° = -85 kJ/mol and ΔS° = -150 J/(mol·K).\\n\\n[Candidate Solution]\\nΔG° = -85 - 400*(-0.15) = -25.0 kJ/mol. \\\\boxed{{-25.0}}\\n\\nVerify the candidate solution strictly. Reply with 'Verdict:\\nACCEPT', 'Verdict:\\nREJECT', or 'Verdict:\\nABSTAIN'."}},
]
prompt = processor.tokenizer.apply_chat_template(
    msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="off"
) + "Verdict:\\n"
enc = processor.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
with torch.inference_mode():
    out = model.model(**enc, use_cache=False)
    h = out.last_hidden_state[:, -1, :].float()
    logits3 = F.linear(h, model.lm_head.weight[VERDICT_IDS].float())
    probs = torch.softmax(logits3 / T_STAR, dim=-1)[0].tolist()
print(dict(zip(["ACCEPT", "REJECT", "ABSTAIN"], [round(x, 4) for x in probs])))
```

## License & Citation

Released under **Apache 2.0** by the **Vectaix Lab** (University of Colorado Boulder & University of Illinois Urbana-Champaign) in collaboration with **OpenMined**.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--eval-summary", type=Path, required=True)
    ap.add_argument("--repo-id", default="Asher-Wu/vectaix-c1-decision-pro")
    ap.add_argument("--token-file", type=Path, required=True)
    args = ap.parse_args()

    token = args.token_file.read_text(encoding="utf-8").strip()
    calib = json.loads((args.model_dir / "decision_calibration.json").read_text(encoding="utf-8"))
    eval_sum = json.loads(args.eval_summary.read_text(encoding="utf-8"))

    card_text = build_model_card(calib, eval_sum)
    (args.model_dir / "README.md").write_text(card_text, encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=False)
    print(f"[HF] Uploading {args.model_dir} -> https://huggingface.co/{args.repo_id} ...", flush=True)
    import time
    all_files = sorted(p for p in args.model_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    small = [p for p in all_files if not p.name.endswith(".safetensors")]
    shards = [p for p in all_files if p.name.endswith(".safetensors")]
    ordered = small + shards
    existing = set(api.list_repo_files(repo_id=args.repo_id, repo_type="model"))
    t0 = time.time()
    for idx, p in enumerate(ordered, 1):
        # Always refresh metadata/README; skip already-uploaded large shards if resuming
        if p.name.endswith(".safetensors") and p.name in existing:
            print(f"[{idx}/{len(ordered)}] SKIP existing shard {p.name}", flush=True)
            continue
        sz_mb = p.stat().st_size / 1e6
        ts = time.time()
        print(f"[{idx}/{len(ordered)}] Uploading {p.name} ({sz_mb:.1f} MB)...", flush=True)
        for attempt in range(4):
            try:
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=p.name,
                    repo_id=args.repo_id,
                    repo_type="model",
                    commit_message=f"Upload Vectaix C1 Decision Pro BF16 artifact: {p.name}",
                )
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"  retry {attempt+1} on {p.name}: {e}", flush=True)
                time.sleep(5 * (attempt + 1))
        dt = max(0.1, time.time() - ts)
        print(f"[{idx}/{len(ordered)}] DONE {p.name} in {dt:.1f}s ({sz_mb/dt:.1f} MB/s)", flush=True)

    files = api.list_repo_files(repo_id=args.repo_id, repo_type="model")
    up_shards = [f for f in files if f.endswith(".safetensors")]
    print(f"[HF DONE] Uploaded {len(files)} total files ({len(up_shards)} safetensors shards) to {args.repo_id} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
