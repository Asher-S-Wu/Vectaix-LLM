"""Prepare, audit and score public C-Eval and CMMLU chemistry splits."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import unicodedata
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq
from sources import CACHE, download, hf


CEVAL = "617524a00b307ff6f9933702f724131fe12ca7ce"
CMMLU = "efcc940752ea4a1ea94d2727f11f83858d64fc8e"
SUBJECTS = ("middle_school_chemistry", "high_school_chemistry", "college_chemistry")
ROOT = CACHE/"eval-zh"
SPLITS = [(f"ceval-valid_{s}", ROOT/(s+"-val.parquet")) for s in SUBJECTS]
SPLITS.append(("cmmlu_high_school_chemistry", ROOT/"cmmlu-test.parquet"))


def prepare():
    for subject in SUBJECTS:
        for split in ("dev","val"):
            download((f"eval-zh/{subject}-{split}.parquet",
                      hf("ceval/ceval-exam",CEVAL,f"{subject}/{split}-00000-of-00001.parquet")))
    download(("eval-zh/cmmlu.zip",hf("haonan-li/cmmlu",CMMLU,"cmmlu_v1_0_1.zip")))
    with zipfile.ZipFile(ROOT/"cmmlu.zip") as source:
        for split in ("dev","test"):
            with source.open(f"{split}/high_school_chemistry.csv") as f:
                data=[{k:v for k,v in r.items() if k} for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))]
            pq.write_table(pa.Table.from_pylist(data),ROOT/f"cmmlu-{split}.parquet")


def normalized(text):
    return "".join(re.findall(r"[a-z0-9\u3400-\u9fff]+",unicodedata.normalize("NFKC",text).lower()))


def audit():
    import ahocorasick
    index=ahocorasick.Automaton()
    patterns=defaultdict(set)
    counts={}
    for task,file in SPLITS:
        rows=pq.read_table(file).to_pylist()
        counts[task]=len(rows)
        for i,r in enumerate(rows):
            stem=normalized(r.get("question",r.get("Question")))
            combined=stem+"".join(normalized(r[k]) for k in "ABCD")
            item=(task,i)
            if len(stem)>=24:
                patterns[stem].add(item)
            if len(combined)<32:
                patterns[combined].add(item)
            for offset in range(len(combined)-31):
                patterns[combined[offset:offset+32]].add(item)
    for pattern,items in patterns.items():
        index.add_word(pattern,tuple(items))
    index.make_automaton()
    hits=defaultdict(set)
    scanned={}
    cjk=re.compile(r"[\u3400-\u9fff]")
    for dataset in ("stage1","specialist","extension","papers","curriculum","domain"):
        n=0
        with Path("data",dataset,"documents.jsonl").open(encoding="utf-8") as f:
            for line in f:
                doc=json.loads(line)
                if doc["split"]!="train":
                    continue
                n+=1
                if not cjk.search(doc["text"]):
                    continue
                for _,items in index.iter(normalized(doc["text"])):
                    for task,i in items:
                        hits[task,i].add((dataset,doc["source"]))
        scanned[dataset]=n
    result=dict(ceval_revision=CEVAL,cmmlu_revision=CMMLU,split_sizes=counts,train_rows_scanned=scanned,
        rule="NFKC/case-normalized CJK and ASCII alphanumerics; full stems of 24+ characters or 32 consecutive stem/option characters; complete shorter items.",
        files_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(ROOT.glob("*.parquet"))},
        overlaps=[dict(task=t,doc_id=i,sources=sorted(s)) for (t,i),s in sorted(hits.items())])
    Path("research/chinese-chemistry-audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(counts,len(hits),"flagged test/validation items",flush=True)


def score(model,out):
    import lm_eval
    from harness_eval import definition,run
    from evaluate import evaluation_lock
    base=Path(lm_eval.__file__).parent/"tasks"
    configs=[]
    for name,test in SPLITS:
        ce=name.startswith("ceval")
        folder="ceval" if ce else "cmmlu"
        split="val" if ce else "test"
        dev=test.with_name(test.name.replace("-"+split+".","-dev."))
        config=definition(base/folder/(name+".yaml"))
        config.pop("dataset_name")
        config.update(dataset_path="parquet",dataset_kwargs={"data_files":{"dev":str(dev.resolve()),split:str(test.resolve())}},num_fewshot=0)
        configs.append(config)
    with evaluation_lock():
        run(model,out,task_definitions=configs,prefix="chinese-chemistry")
    verify_inputs(model,out)


def verify_inputs(model,out):
    from transformers import AutoTokenizer
    from baselines import tokenizer_path
    tok=AutoTokenizer.from_pretrained(tokenizer_path(model),local_files_only=True)
    total=unknown=changed=nfkc_changed=0
    for _,file in SPLITS:
        for row in pq.read_table(file).to_pylist():
            text="\n".join([row.get("question",row.get("Question")),*(row[c] for c in "ABCD")])
            ids=tok.encode(text,add_special_tokens=False)
            unknown+=tok.unk_token_id in ids
            decoded=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            changed+=decoded!=text
            nfkc_changed+=unicodedata.normalize("NFKC",decoded)!=unicodedata.normalize("NFKC",text)
            total+=1
    weights={}
    for path in sorted(model.glob("*.safetensors")):
        with path.open("rb") as f:
            weights[path.name]=hashlib.file_digest(f,"sha256").hexdigest()
    p=out/"chinese-chemistry-scores.json"
    report=json.loads(p.read_bytes())
    report.update(weights=weights,input_texts=total,inputs_with_unknown_tokens=unknown,inputs_with_changed_roundtrip=changed,
                  inputs_with_changed_nfkc_roundtrip=nfkc_changed)
    p.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("prepare")
    sub.add_parser("audit")
    s=sub.add_parser("score")
    s.add_argument("--model",type=Path,required=True)
    s.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.action=="prepare": prepare()
    elif args.action=="audit": audit()
    else: score(args.model,args.out)
