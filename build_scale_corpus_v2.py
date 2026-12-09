"""Build a strictly disjoint +3.0B-token bilingual STEM & chemistry corpus (h100-scale-v2) on Colab CPU and persist to Drive."""
import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import unicodedata

import ahocorasick
import numpy as np
import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

from build_scale_corpus import (
    STEM_EXTRA,
    build_chinese_guard,
    build_english_guard,
    download_file,
    rclone_copy,
    rclone_copyto,
    rclone_exists,
    sha256_file,
    zh_norm,
)
from corpus import DOMAIN, EXCLUDE, FOUNDATION, fingerprint, norm, rows
from sources import COSMO, WIKI, hf

ZH_CHEM_RE = re.compile(
    r"(化学|分子|原子|离子|氧化|还原|催化|配位|配合物|有机|无机|酸碱|电解|热力学|动力学|晶体|能带|光谱|核磁|质谱|反应|平衡|焓|熵|溶液|沉淀|电极|电子|轨道|共轭|芳香|异构|合成|材料|金属|元素|方程|物理|生物|数学|算法|工程)"
)


def iter_v2_tasks():
    # 1. Chinese Wikipedia 20231101.zh (first 2 shards, capped at 750M tokens = 25% of 3.0B)
    for i in range(2):
        zname = f"train-{i:05d}-of-00006.parquet"
        yield ("wiki_zh", i, zname, hf("wikimedia/wikipedia", WIKI, "20231101.zh/" + zname))
    # 2. Disjoint Cosmopedia-v2 shards 32..103 (v1 stopped at 30; skip 31 for strict margin) + Wiki EN 30..40 (75% = 2.25B)
    for i in range(32, 104):
        fname = f"train-{i:05d}-of-00104.parquet"
        yield ("cosmo", i, fname, hf("HuggingFaceTB/smollm-corpus", COSMO, "cosmopedia-v2/" + fname))
        if 30 <= i - 2 <= 40:
            wi = i - 2
            wname = f"train-{wi:05d}-of-00041.parquet"
            yield ("wiki_en", wi, wname, hf("wikimedia/wikipedia", WIKI, "20231101.en/" + wname))


def select_v2_doc(family, source, row):
    text = row["text"]
    if len(text) < 250:
        return None
    lead = (row.get("title") or "") + " " + text[:900]
    if family == "wiki_zh":
        if ZH_CHEM_RE.search(lead):
            return text[:40000], "zh_science_wiki"
        if len(text) >= 600 and (int(fingerprint(source)[:8], 16) % 2 == 0):
            return text[:40000], "zh_general_wiki"
        return None
    if DOMAIN.search(lead):
        return text[:40000], "chemistry_and_molecular_sciences"
    if FOUNDATION.search(lead) or STEM_EXTRA.search(lead):
        return text[:40000], "stem_foundation"
    if family == "cosmo" and len(text) >= 400 and (int(fingerprint(source)[:8], 16) % 2 == 0):
        return text[:40000], "general_educational"
    return None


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
    print("[v2] Pulling tokenizer & Chinese eval guard inputs from Drive...", flush=True)
    rclone_copyto(f"{remote}/corpora/stage1/tokenizer.json", tok_local)
    rclone_copy(f"{remote}/evaluation-inputs/chinese-chemistry", eval_zh_dir)

    tok = Tokenizer.from_file(str(tok_local))
    bos, eos = tok.token_to_id("<s>"), tok.token_to_id("</s>")
    assert bos is not None and eos is not None

    print("[v2] Building EN + ZH holdout evaluation guards...", flush=True)
    en_guard = build_english_guard(work_dir / "eval_cache")
    zh_guard = build_chinese_guard(eval_zh_dir)

    completed_inputs = set()
    train_tokens = 0
    val_tokens = 0
    shard_idx = 0
    shard_tokens = 0
    doc_counts = Counter()
    token_counts = Counter()
    shard_meta = []
    excluded_overlap = 0
    excluded_dup = 0
    seen_hashes = set()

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
        excluded_overlap = state.get("excluded_holdout_overlap", 0)
        if rclone_exists(f"{drive_out}/val.bin"):
            rclone_copyto(f"{drive_out}/val.bin", val_path)
        print(f"[v2] Resumed: train_tokens={train_tokens:,}, completed_inputs={len(completed_inputs)}", flush=True)
    else:
        rclone_copyto(tok_local, f"{drive_out}/tokenizer.json")

    val_stream = val_path.open("ab")
    current_shard_path = local_out / f"train-{shard_idx:03d}.bin"
    train_stream = current_shard_path.open("wb")
    upload_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    upload_future = None

    def upload_and_unlink(src_path, dst_remote, name, n_tokens, digest):
        for attempt in range(5):
            try:
                subprocess.run(
                    ["rclone", "copyto", str(src_path), dst_remote,
                     "--drive-chunk-size", "128M", "--tpslimit", "1", "--retries", "3", "--log-level", "ERROR"],
                    check=True,
                )
                break
            except Exception as e:
                print(f"[v2-upload-retry] {name} attempt {attempt+1}: {e}", flush=True)
                import time as _t
                _t.sleep(30 * (attempt + 1))
        src_path.unlink(missing_ok=True)
        shard_meta.append({"file": name, "tokens": n_tokens, "sha256": digest})
        print(f"[v2-uploaded] {name} ({n_tokens:,} tokens) -> total_train={train_tokens:,}", flush=True)

    def wait_uploads():
        nonlocal upload_future
        if upload_future is not None:
            upload_future.result()
            upload_future = None

    def save_state():
        st = {
            "completed_inputs": sorted(completed_inputs),
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "next_shard_idx": shard_idx,
            "doc_counts": dict(doc_counts),
            "token_counts": dict(token_counts),
            "shards": shard_meta,
            "excluded_holdout_overlap": excluded_overlap,
        }
        state_local.write_text(json.dumps(st, indent=2), encoding="utf-8")
        try:
            subprocess.run(
                ["rclone", "copyto", str(state_local), f"{drive_out}/build_state.json",
                 "--tpslimit", "1", "--log-level", "ERROR"],
                check=True,
            )
        except Exception as e:
            print(f"[v2-state-warn] {e}", flush=True)

    def rotate_shard():
        nonlocal shard_idx, shard_tokens, train_stream, current_shard_path, upload_future
        train_stream.close()
        if shard_tokens == 0:
            current_shard_path.unlink(missing_ok=True)
            current_shard_path = local_out / f"train-{shard_idx:03d}.bin"
            train_stream = current_shard_path.open("wb")
            return
        name = current_shard_path.name
        digest = sha256_file(current_shard_path)
        n_tok = shard_tokens
        finished_path = current_shard_path
        wait_uploads()
        upload_future = upload_pool.submit(upload_and_unlink, finished_path, f"{drive_out}/{name}", name, n_tok, digest)
        shard_idx += 1
        shard_tokens = 0
        current_shard_path = local_out / f"train-{shard_idx:03d}.bin"
        train_stream = current_shard_path.open("wb")

    batch_texts = []
    batch_meta = []

    zh_token_cap = int(args.target_tokens * 0.25)
    zh_val_cap = int(args.target_val_tokens * 0.25)

    def flush_batch():
        nonlocal train_tokens, val_tokens, shard_tokens
        if not batch_texts:
            return
        encs = tok.encode_batch(batch_texts)
        for enc, (topic, is_val) in zip(encs, batch_meta):
            ids = enc.ids
            if len(ids) < 32:
                continue
            arr = np.empty(len(ids) + 2, dtype="<u2")
            arr[0] = bos
            arr[1:-1] = ids
            arr[-1] = eos
            n = len(arr)
            is_zh = topic.startswith("zh_")
            if is_val and val_tokens < args.target_val_tokens and (not is_zh or val_tokens < zh_val_cap):
                val_stream.write(arr.tobytes())
                val_tokens += n
            else:
                train_stream.write(arr.tobytes())
                train_tokens += n
                shard_tokens += n
                doc_counts[topic] += 1
                token_counts[topic] += n
                if shard_tokens >= args.shard_tokens:
                    rotate_shard()
        batch_texts.clear()
        batch_meta.clear()

    tasks = list(iter_v2_tasks())
    for family, idx, fname, url in tasks:
        if train_tokens >= args.target_tokens:
            break
        zh_so_far = token_counts.get("zh_science_wiki", 0) + token_counts.get("zh_general_wiki", 0)
        if family == "wiki_zh" and zh_so_far >= zh_token_cap:
            print(f"[v2] Reached 25% ZH cap ({zh_so_far:,} >= {zh_token_cap:,}); moving to EN STEM/Cosmopedia-v2.", flush=True)
            continue
        key = f"{family}:{fname}"
        if key in completed_inputs:
            continue
        pfile = tmp_dl / f"{family}_{fname}"
        print(f"[v2-dl] fetching {key} (train={train_tokens:,}/{args.target_tokens:,})...", flush=True)
        try:
            download_file(url, pfile)
        except Exception as e:
            print(f"[v2-dl-warn] skip {key}: {e}", flush=True)
            continue

        for row_idx, row in enumerate(rows(pfile)):
            if train_tokens >= args.target_tokens:
                break
            if family == "wiki_zh" and (token_counts.get("zh_science_wiki", 0) + token_counts.get("zh_general_wiki", 0)) >= zh_token_cap:
                break
            src_id = f"{key}:{row_idx}"
            sel = select_v2_doc(family, src_id, row)
            if sel is None:
                continue
            text, topic = sel
            if EXCLUDE.search(text):
                continue
            h = hashlib.sha256(norm(text).encode("utf-8")).digest()
            if h in seen_hashes:
                excluded_dup += 1
                continue
            # Contamination checks
            if family == "wiki_zh":
                zn = zh_norm(text)
                if len(zn) >= 24 and any(zh_guard.iter(zn)):
                    excluded_overlap += 1
                    continue
            else:
                padded = " " + norm(text) + " "
                if any(en_guard.iter(padded)):
                    excluded_overlap += 1
                    continue
            seen_hashes.add(h)
            is_val = (int.from_bytes(h[:2], "little") % 500 == 0)
            batch_texts.append(text)
            batch_meta.append((topic, is_val))
            if len(batch_texts) >= 256:
                flush_batch()

        flush_batch()
        pfile.unlink(missing_ok=True)
        completed_inputs.add(key)
        if shard_tokens >= args.shard_tokens // 2:
            rotate_shard()
        wait_uploads()
        save_state()

    flush_batch()
    rotate_shard()
    wait_uploads()
    val_stream.close()
    train_stream.close()
    current_shard_path.unlink(missing_ok=True)

    rclone_copyto(val_path, f"{drive_out}/val.bin")
    manifest = {
        "name": args.name,
        "vocabulary": 16384,
        "tokenizer_sha256": sha256_file(tok_local),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "val_sha256": sha256_file(val_path),
        "shards": shard_meta,
        "doc_counts": dict(doc_counts),
        "token_counts": dict(token_counts),
        "excluded_duplicate": excluded_dup,
        "excluded_holdout_overlap": excluded_overlap,
        "completed_inputs": sorted(completed_inputs),
    }
    man_path = local_out / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rclone_copyto(man_path, f"{drive_out}/manifest.json")
    print(f"[v2-DONE] built {args.name}: train_tokens={train_tokens:,}, val_tokens={val_tokens:,}, shards={len(shard_meta)}, overlap_filtered={excluded_overlap}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="h100-scale-v2")
    p.add_argument("--rclone-remote", default="gdrive:Vectaix-Chem-1B")
    p.add_argument("--work-dir", type=Path, default=Path("/content/scale_v2_work"))
    p.add_argument("--target-tokens", type=int, default=3_000_000_000)
    p.add_argument("--target-val-tokens", type=int, default=3_000_000)
    p.add_argument("--shard-tokens", type=int, default=100_000_000)
    main(p.parse_args())
