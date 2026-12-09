"""Prepare chemistry concept questions, aqueous ionization measurements and scholarly abstracts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import random
import re

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from corpus import DOMAIN, EXCLUDE, fingerprint, holdout_patterns, norm, pack, records, rows, strip_markup
from sources import CACHE, download, hf

ROOT = CACHE / "curriculum"
PKA_REV = "a1e958d264edf35ddf548ed594684d60a73b8f08"
SCIQ_REV = "2c94ad3e1aafab77146f384e23536f97a4849815"
SEARCHES = {
    "bonding": 'TITLE_ABS:"chemical bonding" OR TITLE_ABS:"oxidation state"',
    "selectivity": 'TITLE_ABS:"enantioselectivity" OR TITLE_ABS:"asymmetric catalysis"',
    "spectroscopy": 'TITLE_ABS:"vibrational spectroscopy" OR TITLE_ABS:"rotational spectroscopy"',
    "photochemistry": 'TITLE_ABS:"excited state" AND (TITLE_ABS:"photochemistry" OR TITLE_ABS:"photophysics")',
    "organometallic": 'TITLE_ABS:"transition metal catalysis" OR TITLE_ABS:"organometallic chemistry"',
    "equilibrium": 'TITLE_ABS:"chemical equilibrium" OR TITLE_ABS:"adsorption thermodynamics"',
    "electrochemistry": 'TITLE_ABS:"redox chemistry" OR TITLE_ABS:"electrode kinetics"',
}
FOUNDATIONS = re.compile(r"\b(atom|mass|metal|density|carbon|energy|temperature|solubility|electron|ion|isotope|crystal|electric charge|acid|base|diffusion|motion|heat)\w*\b", re.I)


def search(topic):
    directory = ROOT / "abstracts" / topic
    directory.mkdir(parents=True, exist_ok=True)
    query = '('+SEARCHES[topic]+') AND OPEN_ACCESS:Y AND LICENSE:"cc by" AND HAS_ABSTRACT:Y AND FIRST_PDATE:[1900-01-01 TO 2026-11-29]'
    cursor = "*"
    with requests.Session() as http:
        http.mount("https://", HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,status_forcelist=[429,500,502,503,504])))
        for i in range(20):
            path = directory / f"{i:02}.json"
            if not path.exists():
                response = http.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                    params=dict(query=query,format="json",resultType="core",pageSize=100,cursorMark=cursor),timeout=65)
                response.raise_for_status()
                temp=path.with_suffix(".part")
                temp.write_bytes(response.content)
                temp.replace(path)
            page=json.loads(path.read_bytes())
            following=page.get("nextCursorMark")
            if not following or following==cursor or not page["resultList"]["result"]:
                break
            cursor=following


def prepare_sources():
    root=f"https://raw.githubusercontent.com/IUPAC/Dissociation-Constants/{PKA_REV}/"
    download(("curriculum/iupac_high-confidence_v2_4.csv",root+"iupac_high-confidence_v2_4.csv"))
    download(("curriculum/sciq-train.parquet",hf("allenai/sciq",SCIQ_REV,"data/train-00000-of-00001.parquet")))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(search,SEARCHES))


def concepts():
    for row in rows(ROOT/"sciq-train.parquet"):
        question=row["question"].strip()
        correct=row["correct_answer"].strip()
        context=row["support"].strip()
        options=[correct]+[row[f"distractor{i}"].strip() for i in range(1,4)]
        if len(set(map(norm,options)))!=4 or not (DOMAIN.search(question+" "+context) or FOUNDATIONS.search(question+" "+correct)):
            continue
        group=norm(context) if context else norm(question)
        source="sciq:train:"+fingerprint(norm(question))
        random.Random(source).shuffle(options)
        choices="\n".join(f"{chr(65+i)}. {o}" for i,o in enumerate(options))
        answer=chr(65+options.index(correct))
        text=f"Question: {question}\n{choices}\nAnswer: {answer}. {correct}."
        if context:
            text+="\n"+context
        yield "SciQ",source,group,text,dict(revision=SCIQ_REV,license="CC BY-NC 3.0")


def measurements():
    with (ROOT/"iupac_high-confidence_v2_4.csv").open(encoding="utf-8-sig",newline="") as stream:
        for i,r in enumerate(csv.DictReader(stream)):
            if r["assessment"] not in ("Reliable","Approximate") or r["cosolvent"] or not r["SMILES"]:
                continue
            if r["pka_type"] not in ("pKa1","pKa2","pKa3","pKaH1","pKaH2","pKb1") or not all(re.fullmatch(r"-?\d+(?:\.\d+)?",r[k]) for k in ("T","pka_value")):
                continue
            source=f"iupac:pka-v2.4a:row-{i+2}"
            name=r["original_IUPAC_names"].strip()
            if not name:
                continue
            text=(f"Aqueous ionization measurement for {name} (SMILES {r['SMILES']}). At {r['T']} °C, "
                  f"the IUPAC compilation records {r['pka_type']} = {r['pka_value']}. "
                  f"The source rates this determination as {r['assessment'].lower()}.")
            yield "IUPAC-pKa",source,r["SMILES"],text,dict(revision=PKA_REV,record=r["unique_ID"],reference=r["ref"],license="CC BY-NC 4.0")


def abstracts():
    for path in sorted((ROOT/"abstracts").glob("*/*.json")):
        for item in json.loads(path.read_bytes())["resultList"]["result"]:
            if item.get("license")!="cc by" or not item.get("doi") or not item.get("abstractText"):
                continue
            source="https://doi.org/"+item["doi"].lower()
            text=strip_markup(item["title"])+"\n"+strip_markup(item["abstractText"])
            yield "EuropePMC",source,source,text,dict(authors=item.get("authorString"),year=item.get("pubYear"),license="CC BY",query=path.parent.name)


def main():
    out=Path("data/curriculum")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"manifest.json").exists():
        raise FileExistsError(out)
    prepare_sources()
    guard=holdout_patterns()
    seen=set()
    sources=set()
    for r in records(Path("data/specialist")):
        if r["family"]=="EuropePMC":
            seen.add(fingerprint(norm(r["text"])))
            sources.add(r["source"])
    counts=Counter()
    with (out/"documents.jsonl").open("w",encoding="utf-8") as stream:
        for dataset in (concepts,measurements,abstracts):
            for family,source,group,text,meta in dataset():
                normalized=norm(text)
                key=fingerprint(normalized)
                if source in sources or key in seen or EXCLUDE.search(text) or next(guard.iter(" "+normalized+" "),None):
                    continue
                seen.add(key)
                sources.add(source)
                split="val" if int(fingerprint(group)[:8],16)%100==0 else "train"
                stream.write(json.dumps(dict(family=family,source=source,split=split,text=text,meta=meta),ensure_ascii=False)+"\n")
                counts[family+"/"+split]+=1
    pack(out,counts,Path("data/stage1/tokenizer.json"))


if __name__=="__main__":
    main()
