"""Estimate a training-budget knee from byte-normalized losses on a fixed validation panel."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def frontier_knee(tokens,loss):
    frontier=[]
    for i,value in enumerate(loss):
        if not frontier or value<loss[frontier[-1]]:
            frontier.append(i)
    if len(frontier)<3:
        return frontier,None,0.0
    first,last=frontier[0],frontier[-1]
    indices=np.array(frontier[1:-1])
    x=(tokens[indices]-tokens[first])/(tokens[last]-tokens[first])
    y=(loss[first]-loss[indices])/(loss[first]-loss[last])
    distance=y-x
    best=int(distance.argmax())
    return frontier,(int(indices[best]) if distance[best]>.05 else None),float(distance[best])


def read_model(model):
    if model=="Vectaix-tpu2048":
        path=Path("runs/tpu-main/hf-step-002048")
    elif model=="Vectaix-Chem-1B":
        path=Path("models")/model
    else:
        stage={"Vectaix-A":"tpu-main","Vectaix-B":"tpu-extension","Vectaix-C":"tpu-domain"}[model]
        folder=Path("runs")/stage
        metrics=[json.loads(s) for s in (folder/"metrics.jsonl").read_bytes().splitlines()]
        final=next(r for r in reversed(metrics) if r["event"]=="checkpoint")
        path=folder/f"hf-step-{final['step']:06}"
    tokens=json.loads((path/"progress.json").read_text())["tokens"]
    rows=[json.loads(s) for s in (Path("runs/eval")/model/"text-passages.jsonl").read_bytes().splitlines()]
    rows.sort(key=lambda r:(r["family"],r["id"]))
    keys=[(r["family"],r["id"],r["bytes"]) for r in rows]
    weights=next(line.split()[0] for line in (path/"SHA256SUMS").read_text().splitlines()
                 if line.split()[1]=="model.safetensors")
    evaluated=json.loads((Path("runs/eval")/model/"scores.json").read_text())["weights"]
    if evaluated!=[["model.safetensors",weights]]:
        raise ValueError(f"Evaluation and archived weights differ for {model}")
    return tokens,keys,np.array([r["nll"] for r in rows]),path.as_posix(),weights


def summarize(names,runs,tokens,keys,nll):
    sizes=np.array([k[2] for k in keys])
    bpb=nll.sum(1)/(np.log(2)*sizes.sum())
    frontier,knee,distance=frontier_knee(tokens,bpb)
    families=np.array([k[0] for k in keys])
    groups=[np.flatnonzero(families==f) for f in sorted(set(families))]
    rng=np.random.default_rng(41702)
    votes=Counter()
    for _ in range(2000):
        sample=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        losses=nll[:,sample].sum(1)/(np.log(2)*sizes[sample].sum())
        _,index,_=frontier_knee(tokens,losses)
        votes[names[index] if index is not None else "none"]+=1
    choice=names[knee] if knee is not None else None
    points=[dict(model=n,tokens=int(t),bits_per_byte=float(v),weights_directory=r[3],weights_sha256=r[4])
            for n,t,v,r in zip(names,tokens,bpb,runs)]
    return dict(protocol="v1-linear-tokens-vs-heldout-bits-per-byte",points=points,passages=len(keys),bytes=int(sizes.sum()),
        nondominated=[names[i] for i in frontier],geometric_knee=choice,normalized_gap=distance,
        bootstrap_selection={k:v/2000 for k,v in votes.items()},stable_knee=choice if choice and votes[choice]>=1500 else None)


def analyze(out):
    names=["Vectaix-tpu2048","Vectaix-A","Vectaix-B","Vectaix-C","Vectaix-Chem-1B"]
    runs=[read_model(n) for n in names]
    tokens=np.array([r[0] for r in runs])
    keys=runs[0][1]
    if not np.all(np.diff(tokens)>0) or any(r[1]!=keys for r in runs) or len(keys)!=531:
        raise ValueError("Checkpoints differ in token order or validation passages")
    nll=np.array([r[2] for r in runs])
    result=summarize(names,runs,tokens,keys,nll)
    audit=json.loads(Path("research/primary-text-overlap.json").read_bytes())
    excluded={(r["family"],r["id"]) for r in audit["matches"]}
    keep=[i for i,k in enumerate(keys) if k[:2] not in excluded]
    if len(keep)+len(excluded)!=len(keys) or sum(k[2] for k in keys)!=audit["bytes"]:
        raise ValueError("Training-overlap audit identifies a different validation panel")
    result["unmatched_text_sensitivity"]=summarize(names,runs,tokens,[keys[i] for i in keep],nll[:,keep])
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    analyze(p.parse_args().out)
