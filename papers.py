"""Collect openly licensed introductions and conclusions, keeping each DOI in its original split."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import threading
import time
import xml.etree.ElementTree as ET

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from corpus import EXCLUDE, fingerprint, holdout_patterns, norm, pack, records

API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
CACHE = Path(".cache/papers")
QUERIES = {
    "organic": '(TITLE_ABS:"organocatalysis" OR TITLE_ABS:"photoredox catalysis")',
    "quantum": '(TITLE_ABS:"quantum chemistry" OR TITLE_ABS:"electronic structure calculations")',
    "coordination": '(TITLE_ABS:"coordination chemistry" OR TITLE_ABS:"ligand field")',
    "kinetics": '(TITLE_ABS:"activation energy" AND TITLE_ABS:"transition state")',
}
SECTION = re.compile(r"^(?:\d+[.\s]*)?(introduction|background|theoretical background|conclusions?|concluding remarks|summary and conclusions)\s*[\.:]?$",re.I)
LOCK = threading.Lock()
THREAD = threading.local()
last_request = 0.0


def session():
    if not hasattr(THREAD,"session"):
        THREAD.session = requests.Session()
        policy = Retry(total=2,backoff_factor=1,status_forcelist=(429,500,502,503,504),raise_on_status=False)
        THREAD.session.mount("https://",HTTPAdapter(max_retries=policy))
    return THREAD.session


def candidates():
    pages=list(sorted(Path(".cache/europepmc").glob("*/*.json")))
    for name,expr in QUERIES.items():
        cursor="*"
        for page in range(10):
            path=CACHE/"search"/name/f"{page:03}.json"
            if not path.exists():
                query=expr+' AND OPEN_ACCESS:Y AND LICENSE:"cc by" AND HAS_FT:Y AND FIRST_PDATE:[1900-01-01 TO 2026-11-29]'
                r=session().get(API+"/search",params={"query":query,"resultType":"core","pageSize":100,"format":"json","cursorMark":cursor},timeout=60)
                r.raise_for_status()
                path.parent.mkdir(exist_ok=True,parents=True)
                tmp=path.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(path)
            result=json.loads(path.read_bytes())
            pages.append(path)
            nxt=result.get("nextCursorMark")
            if not nxt or nxt==cursor or not result["resultList"]["result"]:
                break
            cursor=nxt
    entries={}
    for p in pages:
        for item in json.loads(p.read_bytes())["resultList"]["result"]:
            pmc=item.get("pmcid")
            if not pmc or not re.fullmatch(r"PMC\d+",pmc) or not item.get("doi") or item.get("license")!="cc by":
                continue
            if EXCLUDE.search(item.get("abstractText","")):
                continue
            entries.setdefault(pmc,dict(pmcid=pmc,doi=item["doi"].lower(),title=item["title"],authors=item.get("authorString")))
    return [entries[k] for k in sorted(entries)]


def collect(item):
    global last_request
    pmc=item["pmcid"]
    path=CACHE/"articles"/(pmc+".json")
    if path.exists():
        return
    with LOCK:
        time.sleep(max(0.0,.34-(time.monotonic()-last_request)))
        last_request=time.monotonic()
    try:
        r=session().get(f"{API}/{pmc}/fullTextXML",timeout=50)
    except requests.RequestException as error:
        path.write_text(json.dumps(dict(item,status="transport_error",error=str(error))),encoding="utf-8")
        return
    item=dict(item,status=r.status_code)
    if r.status_code==200:
        try:
            root=ET.fromstring(r.content)
        except ET.ParseError as error:
            path.write_text(json.dumps(dict(item,status="xml_error",error=str(error))),encoding="utf-8")
            return
        licenses=root.findall("./front/article-meta/permissions/license")
        material=" ".join(ET.tostring(x,encoding="unicode") for x in licenses)
        match=re.search(r"https?://creativecommons\.org/licenses/by/[\d.]+/?",material,re.I)
        allowed=match and not re.search(r"creativecommons\.org/licenses/by-",material,re.I)
        if allowed:
            sections=[]
            for sec in root.findall("./body/sec"):
                title="".join(sec.find("title").itertext()) if sec.find("title") is not None else ""
                if not SECTION.match(title.strip()) and sec.get("sec-type") not in ("intro","conclusions"):
                    continue
                paragraphs=["".join(p.itertext()).strip() for p in sec.findall("./p")]
                if paragraphs:
                    sections.append(title+"\n"+"\n".join(paragraphs))
            text="\n".join(sections)[:20000]
            if len(text)>=200 and not EXCLUDE.search(text):
                item.update(text=text,license=match.group())
    temp=path.with_suffix(".part")
    temp.write_text(json.dumps(item,ensure_ascii=False),encoding="utf-8")
    temp.replace(path)


def main():
    out=Path("data/papers")
    out.mkdir(exist_ok=True,parents=True)
    if (out/"manifest.json").exists():
        raise FileExistsError(out)
    (CACHE/"articles").mkdir(exist_ok=True,parents=True)
    items=candidates()
    print("Candidate articles",len(items),flush=True)
    with ThreadPoolExecutor(16) as pool:
        for i,_ in enumerate(pool.map(collect,items),1):
            if i%250==0:
                print("Processed",i,flush=True)
    previous={r["source"]:r["split"] for r in records(Path("data/specialist")) if r["family"]=="EuropePMC"}
    guard=holdout_patterns()
    counts=Counter()
    seen=set()
    dois=set()
    with (out/"documents.jsonl").open("w",encoding="utf-8") as writer:
        for info in items:
            row=json.loads((CACHE/"articles"/(info["pmcid"]+".json")).read_text(encoding="utf-8"))
            if "text" not in row:
                continue
            source="https://doi.org/"+row["doi"]
            text=re.sub("<[^>]+>","",row["title"])+"\n"+"\n".join(" ".join(p.split()) for p in row.pop("text").splitlines() if p.strip())
            n=norm(text)
            k=fingerprint(n)
            if k in seen or source in dois or next(guard.iter(" "+n+" "),None):
                continue
            seen.add(k)
            dois.add(source)
            split="val" if int(fingerprint(source)[:8],16)%100==0 else "train"
            if source in previous and previous[source]!=split:
                raise ValueError("DOI split mismatch")
            writer.write(json.dumps(dict(family="paper_sections",source=source,split=split,text=text,meta=row),ensure_ascii=False)+"\n")
            counts["paper_sections/"+split]+=1
    pack(out,counts,Path("data/stage1/tokenizer.json"))


if __name__=="__main__":
    main()
