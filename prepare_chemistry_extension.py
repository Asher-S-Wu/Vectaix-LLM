"""Build a separate chemistry-only pretraining pool on Colab from unused source shards."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import ahocorasick
from tokenizers import Tokenizer

from audit_scale_panel import PROJECT, SOURCE, copy_file, packed_documents
from build_scale_corpus import (
    CJK_RE, build_chinese_guard, build_english_guard, download_file, iter_shard_tasks,
    load_existing_fingerprints, select_document, zh_norm,
)
from corpus import EXCLUDE, fingerprint, norm, pack, rows
from sources import COSMO, WIKI


NAME = "chemistry-extension-v2"


def existing_documents(folder, scale, tokenizer):
    seen, origins = load_existing_fingerprints(PROJECT, folder/"previous")
    validation = {"file": "val.bin", "tokens": scale["val_tokens"], "sha256": scale["val_sha256"]}
    for shard in [*scale["shards"], validation]:
        path = folder/shard["file"]
        copy_file(SOURCE + "/" + path.name, path)
        for doc in packed_documents(path, tokenizer, shard):
            seen.add(hashlib.sha256(norm(doc).encode()).digest())
        path.unlink()
        print("Indexed prior texts from", path.name, flush=True)
    return seen, origins


def build():
    folder = Path("/content/chemistry-extension")
    out = folder/NAME
    out.mkdir(parents=True, exist_ok=True)
    copy_file(SOURCE + "/manifest.json", folder/"scale-manifest.json")
    copy_file(SOURCE + "/tokenizer.json", folder/"parent-tokenizer.json")
    scale = json.loads((folder/"scale-manifest.json").read_bytes())
    if hashlib.sha256((folder/"parent-tokenizer.json").read_bytes()).hexdigest() != scale["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the scale run")
    tokenizer = Tokenizer.from_file(str(folder/"parent-tokenizer.json"))
    seen, origins = existing_documents(folder, scale, tokenizer)
    prior = set(scale["completed_source_shards"])
    available = [t for t in iter_shard_tasks() if t[0] + ":" + t[2] not in prior]
    selected = [t for t in available if t[0] == "cosmo"][:16] + [t for t in available if t[0] == "wiki"][:6]
    en = build_english_guard(folder/"eval")
    zh_dir = folder/"eval-zh"
    subprocess.run(["rclone","copy",PROJECT + "/evaluation-inputs/chinese-chemistry",str(zh_dir),
                    "--log-level","ERROR"],check=True)
    if not all((zh_dir/file).is_file() for file in ("middle_school_chemistry-val.parquet",
               "high_school_chemistry-val.parquet","college_chemistry-val.parquet","cmmlu-test.parquet")):
        raise ValueError("Missing Chinese benchmark holdouts")
    zh = build_chinese_guard(zh_dir)
    copy_file(PROJECT + "/evaluation-inputs/scale-v1/primary-panel.json", folder/"primary-panel.json")
    excerpts = ahocorasick.Automaton()
    for _, _, text in json.loads((folder/"primary-panel.json").read_bytes()):
        excerpts.add_word(" " + norm(text), True)
    excerpts.make_automaton()
    counts, rejects = Counter(), Counter()
    with (out/"documents.jsonl").open("w", encoding="utf-8") as stream:
        for family, _, name, url in selected:
            path = download_file(url, folder/(family + "-" + name))
            for idx, row in enumerate(rows(path)):
                source = row["url"] if family == "wiki" else f"{name}#{idx}"
                candidate = select_document(family, source, row)
                if candidate is None or candidate[1] != "chemistry_and_molecular_sciences":
                    continue
                text = "\n".join(" ".join(line.split()) for line in candidate[0].splitlines() if line.strip())
                if len(text) < 100 or EXCLUDE.search(text):
                    continue
                normalized = norm(text)
                key = hashlib.sha256(normalized.encode()).digest()
                origin = hashlib.sha256((family + "\0" + source).encode()).digest()
                if key in seen or origin in origins:
                    rejects["duplicate"] += 1
                    continue
                bounded = " " + normalized + " "
                if (next(en.iter(bounded), None) or next(excerpts.iter(bounded), None)
                        or (CJK_RE.search(text) and next(zh.iter(zh_norm(text)), None))):
                    rejects["holdout_overlap"] += 1
                    continue
                seen.add(key)
                origins.add(origin)
                split = "val" if int(fingerprint(family + ":" + source)[:8], 16) % 100 == 0 else "train"
                meta = {"shard": name, "row": idx, "revision": COSMO if family == "cosmo" else WIKI,
                        "title": row.get("title"), "topic": candidate[1]}
                stream.write(json.dumps(dict(family=family, source=source, text=text, split=split, meta=meta),
                                        ensure_ascii=False) + "\n")
                counts[family + "/" + split] += 1
            path.unlink()
            print("Selected", family, name, dict(counts), flush=True)
    pack(out,counts,folder/"parent-tokenizer.json")
    path = out/"manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest.update(name=NAME, source_shards=[t[3] for t in selected], excluded=dict(rejects),
                    prior_scale=scale["name"], historical_pools=6, primary_panel_passages=531,
                    source_cards={"cosmo":"https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus",
                                  "wiki":"https://huggingface.co/datasets/wikimedia/wikipedia"})
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",encoding="utf-8")
    dest = PROJECT + "/corpora/" + NAME
    subprocess.run(["rclone","copy",str(out),dest,"--exclude","manifest.json","--immutable",
                    "--drive-chunk-size","64M","--log-level","ERROR"],check=True)
    copy_file(path,dest + "/manifest.json","--immutable")
    subprocess.run(["rclone","check",str(out),dest,"--one-way","--log-level","ERROR"],check=True)
    print("VERIFIED", dest, manifest["tokens"], flush=True)


if __name__ == "__main__":
    build()
