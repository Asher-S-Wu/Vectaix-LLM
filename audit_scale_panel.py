"""Run on Colab to freeze the evaluation passages and audit the packed scale corpus."""
import hashlib
import json
from pathlib import Path
import subprocess

import ahocorasick
import numpy as np
from tokenizers import Tokenizer

from corpus import norm
from validation_passages import digest, passages


PROJECT = "gdrive:Vectaix-Chem-1B"
SOURCE = PROJECT + "/corpora/h100-scale-v1"
DEST = PROJECT + "/evaluation-inputs/scale-v1"


def copy_file(src, dest, *options):
    subprocess.run(["rclone", "copyto", str(src), str(dest), "--log-level", "ERROR", *options], check=True)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(name, values):
    path = Path(name)
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    copy_file(path, DEST + "/" + name, "--immutable")


def packed_documents(path, tokenizer, meta):
    if path.stat().st_size != 2 * meta["tokens"] or file_hash(path) != meta["sha256"]:
        raise ValueError(f"Invalid corpus shard: {path}")
    data = np.memmap(path, dtype="<u2", mode="r")
    bos, eos = tokenizer.token_to_id("<s>"), tokenizer.token_to_id("</s>")
    if data[0] != bos or data[-1] != eos:
        raise ValueError(f"Packed document boundary changed in {path}")
    ends = np.append(np.flatnonzero((data[:-1] == eos) & (data[1:] == bos)) + 1, len(data))
    start = 0
    for batch in range(0, len(ends), 48):
        docs = []
        for end in ends[batch:batch + 48]:
            docs.append(data[start + 1:end - 1].tolist())
            start = int(end)
        yield from tokenizer.decode_batch(docs, skip_special_tokens=False)


def scan_shard(path, tokenizer, index, meta):
    count, matches = 0, set()
    for doc in packed_documents(path, tokenizer, meta):
        matches.update(value for _, value in index.iter(" " + norm(doc) + " "))
        count += 1
    return count, matches


def audit():
    for name in ("stage1", "specialist"):
        path = Path("data", name, "documents.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        copy_file(f"{PROJECT}/corpora/{name}/documents.jsonl", path)
    panel = passages()
    previous = json.loads(Path("research/primary-text-overlap.json").read_bytes())
    if digest(panel) != previous["panel_sha256"] or len(panel) != previous["passages"]:
        raise ValueError("Validation panel differs from the parent model's evaluation")
    publish("primary-panel.json", panel)
    index = ahocorasick.Automaton()
    for _, _, text in panel:
        phrase = norm(text)
        if phrase:
            index.add_word(" " + phrase, phrase)
    index.make_automaton()
    copy_file(SOURCE + "/manifest.json", "scale-manifest.json")
    copy_file(SOURCE + "/tokenizer.json", "scale-tokenizer.json")
    manifest = json.loads(Path("scale-manifest.json").read_bytes())
    if file_hash(Path("scale-tokenizer.json")) != manifest["tokenizer_sha256"]:
        raise ValueError("Scale tokenizer differs from its manifest")
    tokenizer = Tokenizer.from_file("scale-tokenizer.json")
    new_matches = set()
    counts = {}
    for shard in sorted(manifest["shards"], key=lambda x: x["file"]):
        path = Path(shard["file"])
        copy_file(SOURCE + "/" + shard["file"], path)
        count, matches = scan_shard(path, tokenizer, index, shard)
        new_matches.update(matches)
        counts[path.name] = count
        path.unlink()
        print(path.name, count, "documents;", len(matches), "matched excerpts", flush=True)
    expect = sum(v for k, v in manifest["documents"].items() if k.endswith("/train"))
    if sum(counts.values()) != expect or sum(s["tokens"] for s in manifest["shards"]) != manifest["train_tokens"]:
        raise ValueError("Scanned corpus differs from its document or token totals")
    earlier = {(r["family"], r["id"]) for r in previous["matches"]}
    added = {(g, k) for g, k, text in panel if norm(text) in new_matches}
    report = dict(panel_sha256=digest(panel), corpus_manifest_sha256=file_hash(Path("scale-manifest.json")),
                  train_tokens=manifest["train_tokens"], train_documents=expect, documents_per_shard=counts,
                  previous_matches=sorted(earlier), scale_matches=sorted(added), exclude=sorted(earlier | added),
                  clean_passages=len(panel) - len(earlier | added))
    publish("primary-panel-scale-overlap.json", report)
    print("AUDITED", expect, "documents;", report["clean_passages"], "unmatched passages", flush=True)


if __name__ == "__main__":
    audit()
