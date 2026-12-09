"""Build source-attributed documents and packed causal-LM arrays from pinned snapshots."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import tarfile
import unicodedata
import xml.etree.ElementTree as ET

import ahocorasick
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from sources import CACHE, SUBJECTS, SCHOOL, files
from textbooks import BOOKS

DOMAIN = re.compile(r"\b(chemi\w+|cataly\w+|molecul\w+|thermodynamic\w*|spectroscop\w*|enthalp\w*|orbital\w*|stoichiometr\w*|isomer\w*|polymers?|electrochem\w*|ligands?|crystall\w+|stereochem\w+|quantum|oxidation state)\b", re.I)
FOUNDATION = re.compile(r"\b(mathematics|algebra|calculus|physics|probability|statistics|geometry|electricity|astronomy|geology)\b", re.I)
EXCLUDE = re.compile(r"\b(weapon\w*|explosiv\w*|detonat\w*|propellant\w*|incendiar\w*|nerve agent|sarin|soman|mustard gas|phosgene|ricin|pathogen\w*|virus\w*|viral|toxin\w*|bioterror\w*|microbiolog\w*|plasmid\w*|nucleotid\w*|genetic engineering|aerosoliz\w*|malware|exploit code|ransomware|payload|fentanyl|methamphetamine|illicit drug|benchmark data should never)\b", re.I)


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def fingerprint(s):
    return hashlib.sha256(s.encode()).hexdigest()


def rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        yield from batch.to_pylist()


def holdout_patterns():
    index = ahocorasick.Automaton()
    paths = [CACHE / "eval" / f"cb_{s}.parquet" for s in SUBJECTS]
    paths += [CACHE / "eval" / f"arc_{split}.parquet" for split in ("train", "validation", "test")]
    paths += [CACHE / "eval" / f"mmlu_{s}_{split}.parquet" for s in SCHOOL for split in ("dev", "validation", "test")]
    for p in paths:
        for row in rows(p):
            prompts = [e["input"] for e in row["examples"]] if p.name.startswith("cb_") else [row["question"]]
            for prompt in prompts:
                words = norm(prompt).split()
                if len(words) < 5:
                    continue
                n = min(len(words), 13)
                for i in range(len(words) - n + 1):
                    index.add_word(" " + " ".join(words[i:i+n]) + " ", True)
    index.make_automaton()
    return index


def strip_markup(text):
    return html.unescape(re.sub("<[^>]+>", " ", text)).strip()


def articles(path, family):
    if family == "forum":
        site = path.name.split("_")[0]
        for row in rows(path):
            good = [a for a in row["answers"] if a["text"] and a["pm_score"] > 0]
            if not good:
                continue
            answer = max(good, key=lambda a: (a["selected"], a["pm_score"]))
            question = strip_markup(row["question"])
            if site == "physics" and not DOMAIN.search(question):
                continue
            text = question + "\n\n" + strip_markup(answer["text"])
            yield row["metadata"][0], text, {"site": site, "answer_id": answer["answer_id"], "answer_author": answer["author"], "question_author": row["metadata"][-1], "date": row["date"]}
    elif family in ("wiki", "cosmo"):
        for i, row in enumerate(rows(path)):
            text = row["text"]
            lead = (row.get("title", "") + " " + text[:800])
            if DOMAIN.search(lead):
                topic = "chemistry_and_molecular_sciences"
            elif FOUNDATION.search(lead) and i % 4 == 0:
                topic = "math_and_physical_sciences"
            else:
                continue
            source = row["url"] if family == "wiki" else f"{path.name}#{i}"
            yield source, text[:40000], {"topic": topic}
    elif family == "books":
        root = ET.parse(path).getroot()
        ns = {"c": "http://cnx.rice.edu/cnxml"}
        content = root.find("c:content", ns)
        if content is None:
            return
        body = [root.findtext("c:title", "", ns)] + [" ".join(p.itertext()) for p in content.findall(".//c:para", ns)]
        repo = path.relative_to(CACHE / "books").parts[0]
        url = f"https://github.com/openstax/{repo}/blob/{BOOKS[repo]}/modules/{path.parent.name}/index.cnxml"
        yield url, "\n".join(body), {"repo": repo}
    elif family == "qm9":
        bad = {int(m[1]) for line in (path.parent / "uncharacterized.txt").read_text().splitlines() if (m := re.match(r"^\s*(\d+)\s+\S+", line))}
        assert len(bad) == 3054
        with tarfile.open(path, mode="r|bz2") as archive:
            for entry in archive:
                if not entry.name.endswith(".xyz"):
                    continue
                lines = archive.extractfile(entry).read().decode().splitlines()
                fields = lines[1].split()
                ident = int(fields[1])
                if ident in bad or ident % 3 != 0:
                    continue
                n = int(lines[0])
                smiles = lines[n+3].split()[0]
                atoms = Counter(line.split()[0] for line in lines[2:n+2])
                formula = "".join(a + (str(atoms[a]) if atoms[a] != 1 else "") for a in ("C","H","F","N","O") if atoms[a])
                text = (f"QM9 molecular record {ident}. The molecule with SMILES {smiles} has formula {formula}. "
                        f"At the B3LYP/6-31G(2df,p) level its calculated dipole moment is {fields[5]} D. "
                        f"The HOMO and LUMO energies are {fields[7]} and {fields[8]} hartree. "
                        f"The orbital energy gap is {fields[9]} hartree.")
                yield f"gdb9:{ident}", text, {"structure": smiles}


def build_documents(out):
    seen = set()
    guard = holdout_patterns()
    counts = Counter()
    paths = [(family, p) for family in ["books", "forum", "qm9"]
             for p in sorted((CACHE / family).rglob({"books":"index.cnxml","qm9":"*.bz2"}.get(family, "*.parquet")))]
    expected = {"books":518,"forum":7,"qm9":1}
    if Counter(family for family,_ in paths) != expected:
        raise ValueError("Download the complete pinned book, forum and QM9 inputs first.")
    for family in ("cosmo","wiki"):
        paths.extend((family,CACHE/name) for name,_ in files(family,3))
    with (out / "documents.jsonl").open("w", encoding="utf-8") as stream:
        for family, path in paths:
            for source, text, meta in articles(path, family):
                text = "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
                if len(text) < 100 or EXCLUDE.search(text):
                    continue
                normalized = norm(text)
                key = fingerprint(normalized)
                if key in seen or next(guard.iter(" " + normalized + " "), None):
                    counts["excluded_duplicate_or_overlap"] += 1
                    continue
                seen.add(key)
                group = meta.get("structure", normalized)
                split = "val" if int(fingerprint(group)[:8], 16) % 100 == 0 else "train"
                stream.write(json.dumps(dict(source=source, family=family, split=split, text=text, meta=meta), ensure_ascii=False) + "\n")
                counts[f"{family}/{split}"] += 1
            if family != "books":
                print(path, dict(counts), flush=True)
    return dict(counts)


def records(out):
    with (out / "documents.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def train_tokenizer(out):
    def sample():
        for row in records(out):
            if row["split"] == "train" and int(fingerprint(row["source"])[:8], 16) % 4 == 0:
                yield row["text"][:12000]
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    specials = ["<pad>", "<s>", "</s>", "<unk>"]
    trainer = trainers.BpeTrainer(vocab_size=16384, min_frequency=2, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(sample(), trainer)
    tok.save(str(out / "tokenizer.json"))


def pack(out, counts, existing_tokenizer=None):
    if existing_tokenizer:
        shutil.copyfile(existing_tokenizer, out / "tokenizer.json")
    else:
        train_tokenizer(out)
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    tokens = Counter()
    bos, eos = tok.token_to_id("<s>"), tok.token_to_id("</s>")
    with (out / "train.bin").open("wb") as train, (out / "val.bin").open("wb") as val:
        batch = []
        def write_batch():
            for row, enc in zip(batch, tok.encode_batch([r["text"] for r in batch])):
                ids = np.array([bos, *enc.ids, eos], dtype="<u2")
                ids.tofile(train if row["split"] == "train" else val)
                tokens[row["family"] + "/" + row["split"]] += len(ids)
        for row in records(out):
            batch.append(row)
            if len(batch) == 128:
                write_batch()
                batch.clear()
        if batch:
            write_batch()
    digest = {}
    for name in ["train.bin", "val.bin", "tokenizer.json", "documents.jsonl"]:
        with (out / name).open("rb") as stream:
            digest[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = dict(documents=counts, tokens=tokens, sha256=digest, vocabulary=tok.get_vocab_size())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/pilot"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "manifest.json").exists():
        parser.error("Choose a new directory for a different snapshot.")
    pack(args.out, build_documents(args.out))
