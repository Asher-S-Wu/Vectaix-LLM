"""Prepare a continuation mixture of catalysis literature, quantitative exercises and stage-one text."""
from collections import Counter
import html
import json
import math
from pathlib import Path
import random
import re

import requests
from corpus import EXCLUDE, fingerprint, holdout_patterns, norm, pack, records, strip_markup

BASE = Path("data/stage1")
OUT = Path("data/specialist")
TOPICS = {
    "catalysis": '(TITLE_ABS:"organometallic" OR TITLE_ABS:"homogeneous catalysis")',
    "mechanism": '(TITLE_ABS:"density functional theory" AND TITLE_ABS:"reaction mechanism")',
    "selectivity": '(TITLE_ABS:"stereoselectivity" OR TITLE_ABS:"regioselectivity")',
}


def literature():
    for topic, expression in TOPICS.items():
        cursor = "*"
        page = 0
        query = expression + ' AND OPEN_ACCESS:Y AND LICENSE:"cc by" AND HAS_ABSTRACT:Y AND FIRST_PDATE:[1900-01-01 TO 2026-11-29]'
        while True:
            path = Path(".cache/europepmc") / topic / f"{page:04}.json"
            if not path.exists():
                response = requests.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                                        params={"query":query,"resultType":"core","format":"json","pageSize":100,"cursorMark":cursor},timeout=90)
                response.raise_for_status()
                data = response.json()
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(".part")
                temp.write_bytes(response.content)
                temp.replace(path)
            else:
                data = json.loads(path.read_bytes())
            for item in data["resultList"]["result"]:
                if item.get("license") != "cc by" or not item.get("doi"):
                    continue
                text = html.unescape(strip_markup(item["title"]) + "\n\n" + strip_markup(item["abstractText"]))
                ident = "https://doi.org/" + item["doi"].lower()
                yield ident, text, {"authors":item.get("authorString"), "year":item.get("pubYear"), "license":"CC BY", "query":topic}
            cursor_next = data.get("nextCursorMark")
            if not data["resultList"]["result"] or not cursor_next or cursor_next == cursor:
                break
            cursor, page = cursor_next, page+1


def exercises():
    rng = random.Random(583420)
    for i in range(16000):
        a, b, t = rng.randint(2, 99), rng.randint(2, 99), rng.randint(240, 480)
        k = i % 8
        if k == 0:
            q = f"A process has ΔH° = {a} kJ/mol and ΔS° = {b} J/(mol K). At {t} K, what is ΔG° in kJ/mol?"
            v = a - t*b/1000
            reason = "Subtract TΔS° from ΔH° after converting entropy to kJ/(mol K)."
        elif k == 1:
            q = f"The two competing paths have a difference in activation free energy of {a/10:.1f} kJ/mol. At {t} K, what is the faster-to-slower rate ratio? Assume equal prefactors and R = 8.314 J/(mol K)."
            v = math.exp(100*a/(8.314*t))
            reason = "The ratio follows exp(ΔΔG‡/RT) with energies in joules per mole."
        elif k == 2:
            q = f"A catalyst forms {a} mmol of product from {b/100:.2f} mmol of catalyst over {t} minutes. What is the mean turnover frequency in inverse hours?"
            v = a/(b/100)*60/t
            reason = "Divide the product-to-catalyst mole ratio by elapsed time in hours."
        elif k == 3:
            q = f"Two enantiomers are present in a {a+b}:{b} ratio. What is the enantiomeric excess as a percentage?"
            v = 100*a/(a+2*b)
            reason = "Divide the difference between the populations by their sum and multiply by 100."
        elif k == 4:
            wave = 920+17*a+b
            q = f"An infrared band appears at {wave} inverse centimeters. What wavelength in micrometers corresponds to the band?"
            v = 10000/wave
            reason = "The reciprocal wavenumber gives centimeters. Multiply by 10000 for micrometers."
        elif k == 5:
            q = f"The HOMO energy is {-a/100:.2f} hartree and the LUMO energy is {b/100:.2f} hartree. Using 27.2114 eV per hartree, find the orbital gap in eV."
            v = (a+b)*27.2114/100
            reason = "Subtract the HOMO energy from the LUMO energy and convert the gap to electronvolts."
        elif k == 6:
            q = f"A first-order reaction has rate constant {a/1000:.3f} per minute. What is its half-life in seconds?"
            v = math.log(2)*60000/a
            reason = "Use ln(2)/k to obtain minutes and multiply by 60 for seconds."
        else:
            q = f"A solution has molar absorptivity {10*a} L/(mol cm) and concentration {b/1000:.3f} mol/L. At a path length of 0.10 cm, what is its absorbance?"
            v = a*b/1000
            reason = "Multiply molar absorptivity by concentration and path length."
        ident = "vectaix:exercise:" + fingerprint(q)
        key = f"{v:.3g}"
        options = list(dict.fromkeys(f"{x:.3g}" for x in [v, v+max(abs(v)*.2,.5), v-max(abs(v)*.35,.75), v+max(abs(v)*.8,1.5)]))
        if len(options) != 4:
            continue
        rng.shuffle(options)
        answers = "\n".join(f"{chr(65+j)}. {x}" for j,x in enumerate(options))
        label = chr(65+options.index(key))
        yield ident, f"Question: {q} Choose the closest value.\n{answers}\nAnswer: {label}. {reason} The result is approximately {key}.", {"family_index":k}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT / "manifest.json").exists():
        raise FileExistsError(OUT / "manifest.json")
    guard = holdout_patterns()
    counts, seen, origins = Counter(), set(), set()
    with (OUT / "documents.jsonl").open("w",encoding="utf-8") as writer:
        for row in records(BASE):
            seen.add(fingerprint(norm(row["text"])))
            if int(fingerprint(row["source"])[:8],16) % 7 == 0:
                writer.write(json.dumps(row,ensure_ascii=False)+"\n")
                counts[row["family"]+"/"+row["split"]] += 1
        for family, dataset in (("EuropePMC",literature()),("calculated",exercises())):
            for source,text,meta in dataset:
                normalized = norm(text)
                digest = fingerprint(normalized)
                if source in origins or digest in seen or EXCLUDE.search(text) or next(guard.iter(" "+normalized+" "),None):
                    continue
                origins.add(source)
                seen.add(digest)
                split = "val" if int(fingerprint(source)[:8],16)%100 == 0 else "train"
                writer.write(json.dumps(dict(source=source,family=family,split=split,text=text,meta=meta),ensure_ascii=False)+"\n")
                counts[family+"/"+split] += 1
    pack(OUT, counts, BASE/"tokenizer.json")


if __name__=="__main__":
    main()
