"""Build a deduplicated ~2B-token continuation corpus directly on Colab and persist shards to Google Drive via rclone."""
import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata

import ahocorasick
import numpy as np
import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

from corpus import DOMAIN, EXCLUDE, FOUNDATION, fingerprint, norm, rows
from sources import CHEM, COSMO, MMLU, SCHOOL, SUBJECTS, WIKI, hf

ARC_REV = "210d026faf9955653af8916fad021475a3f00453"
STEM_EXTRA = re.compile(
    r"\b(biochem\w*|computational|algorithm\w*|programming|thermodynamic\w*|spectroscop\w*|quantum|engineering|polymer\w*|material\w*)\b",
    re.I,
)
CJK_RE = re.compile(r"[\u3400-\u9fff]")


def rclone_copy(src, dst):
    subprocess.run(["rclone", "copy", str(src), str(dst), "--transfers", "8", "--checkers", "16", "--drive-chunk-size", "64M"], check=True)


def rclone_copyto(src, dst):
    subprocess.run(["rclone", "copyto", str(src), str(dst), "--drive-chunk-size", "64M"], check=True)


def rclone_exists(remote_file):
    res = subprocess.run(["rclone", "lsf", str(remote_file)], capture_output=True, text=True)
    return res.returncode == 0 and bool(res.stdout.strip())


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_file(url, dest):
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=(20, 180)) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as stream:
            for chunk in resp.iter_content(2**20):
                stream.write(chunk)
        if "Content-Length" in resp.headers and "Content-Encoding" not in resp.headers:
            assert tmp.stat().st_size == int(resp.headers["Content-Length"])
    os.replace(tmp, dest)
    return dest


def build_english_guard(eval_cache):
    items = []
    for split in ("train", "validation", "test"):
        items.append((eval_cache / f"arc_{split}.parquet", hf("allenai/ai2_arc", ARC_REV, f"ARC-Challenge/{split}-00000-of-00001.parquet")))
    for subject in SUBJECTS:
        items.append((eval_cache / f"cb_{subject}.parquet", hf("jablonkagroup/ChemBench", CHEM, f"{subject}/train-00000-of-00001.parquet")))
    for subject in SCHOOL:
        for split in ("dev", "validation", "test"):
            items.append((eval_cache / f"mmlu_{subject}_{split}.parquet", hf("cais/mmlu", MMLU, f"{subject}/{split}-00000-of-00001.parquet")))
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda pair: download_file(pair[1], pair[0]), items))

    index = ahocorasick.Automaton()
    for p, _ in items:
        for row in rows(p):
            prompts = [e["input"] for e in row["examples"]] if p.name.startswith("cb_") else [row["question"]]
            for prompt in prompts:
                words = norm(prompt).split()
                if len(words) < 5:
                    continue
                n = min(len(words), 13)
                for i in range(len(words) - n + 1):
                    index.add_word(" " + " ".join(words[i : i + n]) + " ", True)
    index.make_automaton()
    return index


def zh_norm(text):
    return "".join(re.findall(r"[a-z0-9\u3400-\u9fff]+", unicodedata.normalize("NFKC", text).lower()))


def build_chinese_guard(zh_dir):
    index = ahocorasick.Automaton()
    if not zh_dir.exists():
        index.make_automaton()
        return index
    files = list(zh_dir.glob("*-val.parquet")) + ([zh_dir / "cmmlu-test.parquet"] if (zh_dir / "cmmlu-test.parquet").exists() else [])
    for p in files:
        for r in pq.read_table(p).to_pylist():
            stem = zh_norm(r.get("question", r.get("Question", "")))
            combined = stem + "".join(zh_norm(r.get(k, "")) for k in "ABCD")
            if len(stem) >= 24:
                index.add_word(stem, True)
            if 0 < len(combined) < 32:
                index.add_word(combined, True)
            for offset in range(max(0, len(combined) - 31)):
                index.add_word(combined[offset : offset + 32], True)
    index.make_automaton()
    return index


def load_existing_fingerprints(rclone_remote, prev_docs_dir):
    seen = set()
    origins = set()
    stages = ("stage1", "specialist", "extension", "papers", "curriculum", "domain")
    for stage in stages:
        doc_file = prev_docs_dir / stage / "documents.jsonl"
        doc_file.parent.mkdir(parents=True, exist_ok=True)
        rclone_copyto(f"{rclone_remote}/corpora/{stage}/documents.jsonl", doc_file)
        count = 0
        with doc_file.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                seen.add(hashlib.sha256(norm(row["text"]).encode()).digest())
                origins.add(hashlib.sha256((row["family"] + "\0" + row["source"]).encode()).digest())
                count += 1
        doc_file.unlink()
        print(f"Loaded {count:,} existing fingerprints from {stage}", flush=True)
    shutil.rmtree(prev_docs_dir, ignore_errors=True)
    return seen, origins


def iter_shard_tasks():
    for i in range(18, 104):
        fname = f"train-{i:05d}-of-00104.parquet"
        yield ("cosmo", i, fname, hf("HuggingFaceTB/smollm-corpus", COSMO, "cosmopedia-v2/" + fname))
        if i < 41:
            wname = f"train-{i:05d}-of-00041.parquet"
            yield ("wiki", i, wname, hf("wikimedia/wikipedia", WIKI, "20231101.en/" + wname))


def select_document(family, source, row):
    text = row["text"]
    lead = row.get("title", "") + " " + text[:800]
    if DOMAIN.search(lead):
        topic = "chemistry_and_molecular_sciences"
    elif FOUNDATION.search(lead) or STEM_EXTRA.search(lead):
        topic = "stem_foundation"
    elif family == "cosmo" and len(text) >= 400 and (int(fingerprint(source)[:8], 16) % 2 == 0):
        topic = "general_educational"
    else:
        return None
    return text[:40000], topic


def main(args):
    remote = args.rclone_remote.rstrip("/")
    drive_out = f"{remote}/corpora/{args.name}"
    work_dir = args.work_dir
    tmp_dl = work_dir / "tmp_parquet"
    local_out = work_dir / "out"
    eval_zh_dir = work_dir / "eval_zh"
    local_out.mkdir(parents=True, exist_ok=True)
    tmp_dl.mkdir(parents=True, exist_ok=True)

    tok_local = local_out / "tokenizer.json"
    print("Pulling tokenizer and Chinese eval inputs from Drive via rclone...", flush=True)
    rclone_copyto(f"{remote}/corpora/stage1/tokenizer.json", tok_local)
    rclone_copy(f"{remote}/evaluation-inputs/chinese-chemistry", eval_zh_dir)

    tok = Tokenizer.from_file(str(tok_local))
    bos, eos = tok.token_to_id("<s>"), tok.token_to_id("</s>")

    print("Building holdout evaluation guards...", flush=True)
    en_guard = build_english_guard(work_dir / "eval_cache")
    zh_guard = build_chinese_guard(eval_zh_dir)

    print("Loading existing 6-stage document fingerprints from Drive...", flush=True)
    seen, origins = load_existing_fingerprints(remote, work_dir / "prev_docs")

    completed_inputs = set()
    train_tokens = 0
    val_tokens = 0
    shard_idx = 0
    shard_tokens = 0
    doc_counts = Counter()
    token_counts = Counter()
    shard_meta = []

    val_path = local_out / "val.bin"
    state_local = local_out / "build_state.json"

    if rclone_exists(f"{drive_out}/build_state.json"):
        rclone_copyto(f"{drive_out}/build_state.json", state_local)
        state = json.loads(state_local.read_text(encoding="utf-8"))
        completed_inputs = set(state["completed_inputs"])
        train_tokens = state["train_tokens"]
        val_tokens = state["val_tokens"]
        shard_idx = state["next_shard_idx"]
        doc_counts = Counter(state["doc_counts"])
        token_counts = Counter(state["token_counts"])
        shard_meta = state["shards"]
        if rclone_exists(f"{drive_out}/val.bin"):
            rclone_copyto(f"{drive_out}/val.bin", val_path)
        print(f"Resumed build state: {train_tokens:,} train tokens, {len(completed_inputs)} source shards done.", flush=True)
    else:
        rclone_copyto(tok_local, f"{drive_out}/tokenizer.json")

    val_stream = val_path.open("ab")
    current_shard_path = local_out / f"train-{shard_idx:03d}.bin"
    train_stream = current_shard_path.open("wb")
    upload_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    upload_future = None

    def upload_and_unlink(src_path, dst_remote, name, n_tokens, digest):
        rclone_copyto(src_path, dst_remote)
        src_path.unlink(missing_ok=True)
        shard_meta.append({"file": name, "tokens": n_tokens, "sha256": digest})
        print(f"Uploaded {name} ({n_tokens:,} tokens) to {drive_out}", flush=True)

    def wait_uploads():
        nonlocal upload_future
        if upload_future is not None:
            upload_future.result()
            upload_future = None

    def rotate_shard():
        nonlocal shard_idx, shard_tokens, train_stream, current_shard_path, upload_future
        train_stream.close()
        if shard_tokens == 0:
            current_shard_path.unlink(missing_ok=True)
            current_shard_path = local_out / f"train-{shard_idx:03d}.bin"
            train_stream = current_shard_path.open("wb")
            return
        name = current_shard_path.name
        n_tok = shard_tokens
        digest = sha256_file(current_shard_path)
        wait_uploads()
        upload_path = local_out / f"upload-{name}"
        os.replace(current_shard_path, upload_path)
        upload_future = upload_pool.submit(upload_and_unlink, upload_path, f"{drive_out}/{name}", name, n_tok, digest)
        shard_idx += 1
        shard_tokens = 0
        current_shard_path = local_out / f"train-{shard_idx:03d}.bin"
        train_stream = current_shard_path.open("wb")

    def save_state():
        wait_uploads()
        val_stream.flush()
        rclone_copyto(val_path, f"{drive_out}/val.bin")
        state = {
            "completed_inputs": sorted(completed_inputs),
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "next_shard_idx": shard_idx,
            "doc_counts": dict(doc_counts),
            "token_counts": dict(token_counts),
            "shards": shard_meta,
        }
        state_local.write_text(json.dumps(state, indent=2), encoding="utf-8")
        rclone_copyto(state_local, f"{drive_out}/build_state.json")

    tasks = [t for t in iter_shard_tasks() if f"{t[0]}:{t[2]}" not in completed_inputs]
    with concurrent.futures.ThreadPoolExecutor(1) as prefetch_pool:
        future = None
        if tasks:
            fam0, _, name0, url0 = tasks[0]
            future = prefetch_pool.submit(download_file, url0, tmp_dl / f"{fam0}_{name0}")

        for idx, (family, _, fname, _) in enumerate(tasks):
            if train_tokens >= args.target_tokens:
                break
            pq_path = future.result()
            if idx + 1 < len(tasks) and train_tokens < args.target_tokens:
                nfam, _, nname, nurl = tasks[idx + 1]
                future = prefetch_pool.submit(download_file, nurl, tmp_dl / f"{nfam}_{nname}")
            else:
                future = None

            print(f"Processing {family}/{fname} (total_train={train_tokens:,} / {args.target_tokens:,})...", flush=True)
            batch_texts = []
            batch_meta = []

            def flush_batch():
                nonlocal train_tokens, val_tokens, shard_tokens
                if not batch_texts:
                    return
                encs = tok.encode_batch(batch_texts)
                train_buf = []
                val_buf = []
                for (split, key_prefix), enc in zip(batch_meta, encs):
                    arr = np.array([bos, *enc.ids, eos], dtype="<u2")
                    n_tok = len(arr)
                    if split == "val" and val_tokens < args.max_val_tokens:
                        val_buf.append(arr)
                        val_tokens += n_tok
                        doc_counts[key_prefix + "/val"] += 1
                        token_counts[key_prefix + "/val"] += n_tok
                    else:
                        train_buf.append(arr)
                        train_tokens += n_tok
                        shard_tokens += n_tok
                        doc_counts[key_prefix + "/train"] += 1
                        token_counts[key_prefix + "/train"] += n_tok
                if train_buf:
                    np.concatenate(train_buf).tofile(train_stream)
                if val_buf:
                    np.concatenate(val_buf).tofile(val_stream)
                batch_texts.clear()
                batch_meta.clear()
                if shard_tokens >= args.shard_tokens:
                    rotate_shard()

            for row_idx, row in enumerate(rows(pq_path)):
                if train_tokens >= args.target_tokens:
                    break
                source = row["url"] if family == "wiki" else f"{fname}#{row_idx}"
                selected = select_document(family, source, row)
                if selected is None:
                    continue
                text, topic = selected
                text = "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
                if len(text) < 100 or EXCLUDE.search(text):
                    continue
                origin_key = hashlib.sha256((family + "\0" + source).encode()).digest()
                if origin_key in origins:
                    continue
                normalized = norm(text)
                text_key = hashlib.sha256(normalized.encode()).digest()
                if text_key in seen:
                    continue
                if next(en_guard.iter(" " + normalized + " "), None):
                    doc_counts["excluded_holdout_overlap"] += 1
                    continue
                if CJK_RE.search(text) and next(zh_guard.iter(zh_norm(text)), None):
                    doc_counts["excluded_holdout_overlap"] += 1
                    continue

                seen.add(text_key)
                origins.add(origin_key)
                split = "val" if int(fingerprint(source)[:8], 16) % 100 == 0 else "train"
                batch_texts.append(text)
                batch_meta.append((split, f"{family}:{topic}"))
                if len(batch_texts) >= 256:
                    flush_batch()

            flush_batch()
            rotate_shard()
            completed_inputs.add(f"{family}:{fname}")
            pq_path.unlink(missing_ok=True)
            save_state()

    wait_uploads()
    upload_pool.shutdown(wait=True)
    train_stream.close()
    current_shard_path.unlink(missing_ok=True)
    val_stream.close()
    rclone_copyto(val_path, f"{drive_out}/val.bin")

    manifest = {
        "name": args.name,
        "vocabulary": tok.get_vocab_size(),
        "tokenizer_sha256": sha256_file(tok_local),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "val_sha256": sha256_file(val_path),
        "shards": shard_meta,
        "documents": dict(doc_counts),
        "tokens": dict(token_counts),
        "completed_source_shards": sorted(completed_inputs),
    }
    manifest_local = local_out / "manifest.json"
    manifest_local.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rclone_copyto(manifest_local, f"{drive_out}/manifest.json")
    print(f"Completed corpus '{args.name}': train_tokens={train_tokens:,}, val_tokens={val_tokens:,}, shards={len(shard_meta)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rclone-remote", default="gdrive:Vectaix-Chem-1B")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/work_corpus"))
    parser.add_argument("--name", default="h100-scale-v1")
    parser.add_argument("--target-tokens", type=int, default=2_000_000_000)
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--max-val-tokens", type=int, default=2_000_000)
    main(parser.parse_args())
