"""Generate the held-out reference logits for the TPU conversion check."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


@torch.inference_mode()
def reference(model_dir, data_dir, output, compare=None):
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16
    ).cuda().eval()
    if compare is None:
        held_out = np.memmap(data_dir / "val.bin", dtype="<u2", mode="r")
        ids = held_out[:64].astype("int32").reshape(2, 32)
    else:
        with np.load(compare) as reference_data:
            ids=reference_data["ids"]
            expected=reference_data["logits"]
    inputs = torch.tensor(ids, device="cuda", dtype=torch.long)
    logits = model(inputs, use_cache=False).logits[:, -1].float().cpu().numpy()
    if compare is None:
        np.savez(output,ids=ids,logits=logits)
        return
    rms=float(np.sqrt(np.mean((expected-logits)**2)))
    relative=rms/float(np.sqrt(np.mean(expected**2)))
    correlation=float(np.corrcoef(expected.ravel(),logits.ravel())[0,1])
    report=dict(tokens=ids.size,rmse=rms,relative_rmse=relative,correlation=correlation,
                argmax_agreement=int((expected.argmax(axis=-1)==logits.argmax(axis=-1)).sum()),
                sequences=len(ids),passed=relative<.04 and correlation>.995)
    output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    if not report["passed"]:
        raise ValueError("Transformers export and native TPU logits differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    src=parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--data",type=Path)
    src.add_argument("--compare",type=Path,help="Check the Transformers export against a saved native TPU probe.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reference(args.model,args.data,args.out,args.compare)
