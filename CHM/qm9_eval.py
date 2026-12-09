"""Evaluate HOMO–LUMO gap ordering for unseen structures with identical molecular formulas."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import tarfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate import candidate_scores, evaluation_lock
from baselines import tokenizer_path

SNAPSHOT=Path("data/qm9-eval/pairs.jsonl")


def make_snapshot():
    with Path("data/stage1/documents.jsonl").open(encoding="utf-8") as stream:
        used={r["meta"]["structure"] for line in stream if (r:=json.loads(line))["family"]=="qm9"}
    excluded=Path(".cache/qm9/uncharacterized.txt").read_text().splitlines()
    bad={int(m[1]) for line in excluded if (m:=re.match(r"^\s*(\d+)\s+\S+",line))}
    assert len(bad)==3054
    groups=defaultdict(list)
    seen=set(used)
    with tarfile.open(".cache/qm9/molecules.tar.bz2",mode="r|bz2") as tar:
        for member in tar:
            if not member.name.endswith(".xyz"):
                continue
            lines=tar.extractfile(member).read().decode().splitlines()
            n=int(lines[0])
            fields=lines[1].split()
            index=int(fields[1])
            smiles=lines[n+3].split()[0]
            if index%3==0 or index in bad or smiles in seen:
                continue
            formula=tuple(sorted(Counter(s.split()[0] for s in lines[2:n+2]).items()))
            seen.add(smiles)
            groups[formula].append(dict(id=index,smiles=smiles,gap_hartree=float(fields[9])))
    rng=random.Random(472606)
    pairs=[]
    for formula,group in sorted(groups.items()):
        rng.shuffle(group)
        for a,b in zip(group[::2],group[1::2]):
            if abs(a["gap_hartree"]-b["gap_hartree"])>=.01:
                pairs.append((formula,a,b))
    rng.shuffle(pairs)
    assert len(pairs)>=512
    target_order=list(range(512))
    rng.shuffle(target_order)
    result=[]
    for i,(formula,a,b) in enumerate(pairs[:512]):
        if (a["gap_hartree"]>b["gap_hartree"])!=(target_order[i]<256):
            a,b=b,a
        result.append(dict(pair=i,formula="".join(k+(str(n) if n>1 else "") for k,n in formula),a=a,b=b))
    assert len({m["smiles"] for p in result for m in (p["a"],p["b"])})==1024
    SNAPSHOT.parent.mkdir(exist_ok=True,parents=True)
    SNAPSHOT.write_bytes(("".join(json.dumps(p)+"\n" for p in result)).encode())
    print("512 pairs, 1024 distinct held-out structures.",hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest())


def item(a,b):
    question=("At the B3LYP/6-31G(2df,p) level of theory, which of these two isomers "
              "has the larger HOMO–LUMO orbital energy gap? The structures are given as SMILES.")
    return ("QM9-gap", "",question,[a["smiles"],b["smiles"]],None)


def run(path,out,use_model_code):
    tok=AutoTokenizer.from_pretrained(tokenizer_path(path),local_files_only=True,trust_remote_code=use_model_code)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,trust_remote_code=use_model_code).cuda().eval()
    pairs=[json.loads(line) for line in SNAPSHOT.read_bytes().splitlines()]
    rows=[]
    for start in range(0,len(pairs),32):
        batch=pairs[start:start+32]
        prompts=[i for p in batch for i in (item(p["a"],p["b"]),item(p["b"],p["a"]))]
        ll=list(candidate_scores(model,tok,prompts,torch.device("cuda")))
        for i,p in enumerate(batch):
            ab,ba=ll[i*2:i*2+2]
            logodds=(ab[0]-ab[1])-(ba[0]-ba[1])
            gold=p["a"]["gap_hartree"]>p["b"]["gap_hartree"]
            score=.5 if logodds==0 else float((logodds>0)==gold)
            rows.append(dict(pair=p["pair"],gold_a_larger=gold,logodds_ab=ab[0]-ab[1],
                             logodds_ba=ba[0]-ba[1],score=score))
    scores=np.array([r["score"] for r in rows])
    assert len(scores)==512 and sum(r["gold_a_larger"] for r in rows)==256
    rng=np.random.default_rng(472606)
    lo,hi=np.quantile(rng.choice(scores,(10000,len(scores))).mean(1),[.025,.975])
    report=dict(protocol="qm9-isomer-gap-ranking-v1",model=path.name,pairs=len(rows),structures=2*len(rows),
        metric="swap-symmetrized accuracy, ties half credit",accuracy=float(scores.mean()),bootstrap95=[float(lo),float(hi)],
        exact_ties=int((scores==.5).sum()),random_reference=.5,snapshot_sha256=hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest())
    out.mkdir(parents=True,exist_ok=True)
    (out/"qm9-pairs.jsonl").write_bytes("".join(json.dumps(r)+"\n" for r in rows).encode())
    (out/"qm9-scores.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("prepare")
    score=sub.add_parser("score")
    score.add_argument("--model",type=Path,required=True)
    score.add_argument("--out",type=Path,required=True)
    score.add_argument("--use-model-code",action="store_true")
    a=p.parse_args()
    if a.action=="prepare":
        make_snapshot()
    else:
        with evaluation_lock():
            run(a.model,a.out,a.use_model_code)
