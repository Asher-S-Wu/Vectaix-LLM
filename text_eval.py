"""Score identical held-out chemistry passages across models using bits per UTF-8 byte."""
import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from evaluate import evaluation_lock, weight_digests
from baselines import tokenizer_path
from validation_passages import digest, passages


@torch.inference_mode()
def measure(path,out,common_with=None,later_corpora=False,primary_panel=None):
    if primary_panel:
        items = json.loads(primary_panel.read_bytes())
        audit = json.loads(Path("research/primary-text-overlap.json").read_bytes())
        if len(items) != audit["passages"] or digest(items) != audit["panel_sha256"]:
            raise ValueError("Primary evaluation passages differ from the frozen panel")
    else:
        items=passages(later_corpora)
    tok=AutoTokenizer.from_pretrained(tokenizer_path(path),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16).cuda().eval()
    prefix=tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    if common_with:
        excluded={tuple(x) for x in json.loads(common_with.read_text())["mismatches"]}
        items=[(g,k,t) for g,k,t in items if (g,k) not in excluded]
    result=[]
    for start in range(0,len(items),4):
        batch=items[start:start+4]
        enc=[tok.encode(text,add_special_tokens=False) for _,_,text in batch]
        for (_,_,text),ids in zip(batch,enc):
            if tok.decode(ids,clean_up_tokenization_spaces=False)!=text:
                raise ValueError("Tokenizer cannot reproduce the scored text")
        size=max(map(len,enc))
        ids=torch.full((len(batch),size),prefix,device="cuda",dtype=torch.long)
        labels=torch.full_like(ids,-100)
        for i,tokens in enumerate(enc):
            ids[i,:len(tokens)]=torch.tensor([prefix,*tokens[:-1]],device="cuda")
            labels[i,:len(tokens)]=torch.tensor(tokens,device="cuda")
        logits=model(ids,use_cache=False).logits
        nll=torch.nn.functional.cross_entropy(logits.flatten(0,1).float(),labels.flatten(),reduction="none").reshape_as(labels).sum(1).cpu().tolist()
        for (group,key,text),v,tokens in zip(batch,nll,enc):
            result.append(dict(family=group,id=key,bytes=len(text.encode()),tokens=len(tokens),nll=v))
    report={}
    for group in sorted({r["family"] for r in result}|{"all"}):
        rows=[r for r in result if group=="all" or r["family"]==group]
        n=sum(r["bytes"] for r in rows)
        report[group]=dict(passages=len(rows),bytes=n,bits_per_byte=sum(r["nll"] for r in rows)/(n*math.log(2)))
    out.mkdir(exist_ok=True,parents=True)
    prefix="later-corpora" if later_corpora else "text"
    if common_with:
        prefix="text-common"
    (out/(prefix+"-passages.jsonl")).write_text("".join(json.dumps(r)+"\n" for r in result),encoding="utf-8")
    scores=dict(weights=weight_digests(path),panel_sha256=digest(items),groups=report) if later_corpora or primary_panel else report
    (out/(prefix+"-scores.json")).write_text(json.dumps(scores,indent=2),encoding="utf-8")
    print(path.name,report["all"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    panel=p.add_mutually_exclusive_group()
    panel.add_argument("--common-with",type=Path,help="Score the byte-reversible intersection recorded in a tokenizer audit.")
    panel.add_argument("--later-corpora",action="store_true",help="Score the held-out extension, papers, domain, and curriculum sources.")
    panel.add_argument("--primary-panel",type=Path,help="Read the frozen primary passages directly on an evaluation worker.")
    a=p.parse_args()
    with evaluation_lock():
        measure(a.model,a.out,a.common_with,a.later_corpora,a.primary_panel)
