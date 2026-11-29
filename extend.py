"""Build a disjoint continuation snapshot using new English and Chinese article shards."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from corpus import EXCLUDE, articles, fingerprint, holdout_patterns, norm, pack, records, rows
from sources import CACHE, files

CHEM_ZH = re.compile("化学|化學|催化|热力学|熱力學|有机金属|有機金屬|配位化合物|反应动力学|反應動力學|原子轨道|原子軌域|分子轨道|分子軌域|立体异构|立體異構|光谱学|光譜學|量子力学|量子力學|结晶学|結晶學|聚合物")
OMIT_ZH = re.compile("炸药|炸藥|爆炸|武器|毒剂|毒劑|神经毒|神經毒|战争|戰爭|病原|病毒|毒素|基因工程|生物战|生物戰|枪械|槍械|入侵|恶意软件|惡意軟體")


def documents(first, end, zh_first, zh_end, domain_only):
    for family in ("cosmo","wiki"):
        for name,_ in list(files(family,end))[first:]:
            for src,text,meta in articles(CACHE/name,family):
                if not domain_only or meta["topic"]=="chemistry_and_molecular_sciences":
                    yield family,src,text,meta
    for name,_ in list(files("wiki-zh",zh_end))[zh_first:]:
        for row in rows(CACHE/name):
            text=row["text"][:24000]
            if CHEM_ZH.search(row["title"]+" "+text[:350]) and not OMIT_ZH.search(text):
                yield "wiki-zh",row["url"],text,{"title":row["title"],"language":"zh"}


def main(out, previous, first, end, zh_first, zh_end, domain_only):
    out.mkdir(parents=True,exist_ok=True)
    if (out/"manifest.json").exists():
        raise FileExistsError(out/"manifest.json")
    guard=holdout_patterns()
    seen,origins=set(),set()
    for directory in previous:
        for row in records(directory):
            seen.add(fingerprint(norm(row["text"])))
            origins.add((row["family"],row["source"]))
    counts=Counter()
    with (out/"documents.jsonl").open("w",encoding="utf-8") as stream:
        for family,source,text,meta in documents(first,end,zh_first,zh_end,domain_only):
            text="\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
            if (family,source) in origins or len(text)<100 or EXCLUDE.search(text):
                continue
            normalized=norm(text)
            digest=fingerprint(normalized)
            if digest in seen or next(guard.iter(" "+normalized+" "),None):
                continue
            seen.add(digest)
            origins.add((family,source))
            split="val" if int(fingerprint(source)[:8],16)%100==0 else "train"
            record=dict(source=source,family=family,split=split,text=text,meta=meta)
            stream.write(json.dumps(record,ensure_ascii=False)+"\n")
            counts[family+"/"+split]+=1
    pack(out,counts,Path("data/stage1/tokenizer.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("data/extension"))
    parser.add_argument("--previous",type=Path,nargs="+",default=[Path("data/stage1"),Path("data/specialist")])
    parser.add_argument("--first",type=int,default=3)
    parser.add_argument("--end",type=int,default=9)
    parser.add_argument("--zh-first",type=int,default=0)
    parser.add_argument("--zh-end",type=int,default=3)
    parser.add_argument("--domain-only",action="store_true")
    main(**vars(parser.parse_args()))
