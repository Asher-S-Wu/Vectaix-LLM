"""Independently check dataset hashes, token bounds, benchmark overlap and split isolation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from corpus import fingerprint, holdout_patterns, norm, records


def audit(folders):
    guard=holdout_patterns()
    fingerprints, origins = {}, {}
    result={}
    tokenizer=None
    for folder in folders:
        manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
        sizes={}
        for name,expected in manifest["sha256"].items():
            with (folder/name).open("rb") as data:
                if hashlib.file_digest(data,"sha256").hexdigest()!=expected:
                    raise ValueError(f"Digest mismatch: {folder/name}")
        revision=manifest["sha256"]["tokenizer.json"]
        if tokenizer and tokenizer!=revision:
            raise ValueError("Tokenizers differ between snapshots")
        tokenizer=revision
        encoder=Tokenizer.from_file(str(folder/"tokenizer.json"))
        for split in ("train","val"):
            array=np.memmap(folder/f"{split}.bin",mode="r",dtype="<u2")
            n=sum(v for k,v in manifest["tokens"].items() if k.endswith("/"+split))
            if len(array)!=n or array.max()>=manifest["vocabulary"] or array[0]!=1 or array[-1]!=2:
                raise ValueError(f"Invalid packed tokens: {folder}/{split}")
            sizes[split]=n
        seen=set()
        counters=Counter()
        by_family=Counter()
        additions=Counter()
        repeated_tokens=Counter()
        for row in records(folder):
            normalized=norm(row["text"])
            key=fingerprint(normalized)
            split=row["split"]
            src=row["source"]
            if key in seen:
                counters["within_snapshot_duplicates"]+=1
            if next(guard.iter(" "+normalized+" "),None):
                counters["indexed_question_matches"]+=1
            if (key in fingerprints and fingerprints[key]!=split) or (src in origins and origins[src]!=split):
                counters["cross_split_conflicts"]+=1
            if key in fingerprints and key not in seen:
                counters["same_split_replay"]+=1
                repeated_tokens[split]+=len(encoder.encode(row["text"]).ids)+2
            if key not in fingerprints:
                additions[split]+=1
            seen.add(key)
            fingerprints[key]=split
            origins[src]=split
            by_family[row["family"]+"/"+split]+=1
        for k,n in by_family.items():
            if n!=manifest["documents"][k]:
                raise ValueError(f"Document count mismatch: {folder} {k}")
        for k in ("within_snapshot_duplicates","indexed_question_matches","cross_split_conflicts"):
            if counters[k]:
                raise ValueError(f"{folder}: {k}={counters[k]}")
        result[folder.name]=dict(documents=sum(by_family.values()),tokens=sizes,
            distinct_documents_added=dict(additions),distinct_tokens_added={k:n-repeated_tokens[k] for k,n in sizes.items()},
            same_split_replay=counters["same_split_replay"],within_snapshot_duplicates=0,
            indexed_question_matches=0,cross_split_conflicts=0,verified_sha256=manifest["sha256"])
        print(folder.name,result[folder.name]["documents"],sizes,flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folders",type=Path,nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    report=audit(a.folders)
    tmp=a.out.with_suffix(".part")
    tmp.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    tmp.replace(a.out)
