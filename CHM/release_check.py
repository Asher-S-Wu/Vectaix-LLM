"""Open the final archive exactly as a user would and verify the exported training lineage."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from collect_training import verify_model
from evaluate import evaluation_lock
from run_curriculum import STAGES


@torch.inference_mode()
def check(model_path):
    verify_model(model_path)
    cpu=json.loads(Path("runs/cpu-stage/hf-step-000032/progress.json").read_text())
    if cpu["step"]!=32 or cpu["tokens"]!=8192:
        raise ValueError("Unexpected CPU parent checkpoint")
    parent=cpu["tokens"]
    stages=[]
    for name in ["tpu-main",*(stage[0] for stage in STAGES)]:
        directory=Path("runs")/name
        events=[json.loads(line) for line in (directory/"metrics.jsonl").read_bytes().splitlines()]
        setup=next(e for e in events if e["event"]=="initialize")
        final=next(e for e in reversed(events) if e["event"]=="checkpoint")
        if setup["parent_tokens"]!=parent or final["step"]!=setup["steps"] or final["tokens"]!=parent+final["step"]*setup["batch_tokens"]:
            raise ValueError(f"Broken training lineage: {name}")
        starts=[i for i,e in enumerate(events) if e["event"] in ("initialize","resume")]
        boundaries=[*starts[1:],len(events)]
        seconds=sum(max(e["time"] for e in events[i:end])-events[i]["time"] for i,end in zip(starts,boundaries))
        receipts=[{k:e[k] for k in ("artifact","storage","bytes","md5")} for e in events
                  if e["event"] in ("durable_checkpoint","durable_export") and e["step"]==final["step"]]
        if len({r["artifact"] for r in receipts})!=2:
            raise ValueError(f"Incomplete final native or Transformers receipts: {name}")
        stages.append(dict(stage=name,steps=final["step"],stage_tokens=final["tokens"]-parent,
                           lifetime_tokens=final["tokens"],trainer_seconds=seconds,final_receipts=receipts))
        parent=final["tokens"]
    if json.loads((model_path/"progress.json").read_text())["tokens"]!=parent:
        raise ValueError("Final export token count differs from training")
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model,info=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16,output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError(f"Incomplete model weights: {info}")
    model.cuda().eval()
    n=sum(p.numel() for p in model.parameters())
    if n!=1007514368 or model.config.max_position_embeddings!=2048 or len(tokenizer)!=16384:
        raise ValueError("Final model architecture differs from the experiment")
    if model.get_input_embeddings().weight.data_ptr()!=model.get_output_embeddings().weight.data_ptr():
        raise ValueError("Input and output embeddings are not tied")
    samples=[]
    for prompt in ("A catalyst changes the rate of a reaction by", "Two molecules are constitutional isomers when", "在化学中，催化剂的作用是"):
        inputs=tokenizer(prompt,return_tensors="pt").to("cuda")
        logits=model(**inputs,use_cache=False).logits
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite inference logits")
        generated=model.generate(**inputs,max_new_tokens=48,do_sample=False,pad_token_id=tokenizer.pad_token_id)
        continuation=generated[0,inputs["input_ids"].shape[1]:]
        samples.append(dict(prompt=prompt,new_tokens=len(continuation),continuation=tokenizer.decode(continuation,skip_special_tokens=True)))
    with (model_path/"model.safetensors").open("rb") as file:
        checksum=hashlib.file_digest(file,"sha256").hexdigest()
    return dict(model=model_path.name,parameters=n,vocabulary=len(tokenizer),context=2048,tied_embeddings=True,
        weights_sha256=checksum,verified_hf_manifest=True,loading_info=info,cpu_parent_tokens=cpu["tokens"],
        stages=stages,lifetime_tokens=parent,generation_samples=samples)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with evaluation_lock():
        result=check(a.model)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
