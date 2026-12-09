"""Repack existing verified Vectaix chemistry and bilingual STEM corpora into uint32 (<u4) Qwen3.5 tokens."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
from transformers import AutoTokenizer

# Reuse audited EN+ZH contamination guards from existing repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_scale_corpus import build_chinese_guard, build_english_guard, zh_norm
from corpus import norm


def en_overlap(text: str, en_guard) -> bool:
    return any(True for _ in en_guard.iter(" " + norm(text) + " "))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_16k_bin_to_docs(bin_path: Path, old_tok, max_tokens: int | None = None):
    """Losslessly decode byte-reversible 16k BPE <u2 .bin back into document strings."""
    arr = np.memmap(bin_path, mode="r", dtype="<u2")
    eos_id = old_tok.eos_token_id
    n = len(arr) if max_tokens is None else min(len(arr), max_tokens)
    chunk_size = 2_000_000
    buf = []
    for start in range(0, n, chunk_size):
        seg = arr[start : min(n, start + chunk_size)]
        eos_pos = np.nonzero(seg == eos_id)[0]
        prev = 0
        for pos in eos_pos:
            pos = int(pos)
            piece = seg[prev:pos].tolist()
            if buf:
                buf.extend(piece)
                doc_ids = buf
                buf = []
            else:
                doc_ids = piece
            if doc_ids:
                yield old_tok.decode(doc_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            prev = pos + 1
        if prev < len(seg):
            buf.extend(seg[prev:].tolist())
    if buf:
        yield old_tok.decode(buf, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def write_u4_stream(docs_iter, qwen_tok, out_path: Path, max_qwen_tokens: int | None = None):
    eos_id = qwen_tok.eos_token_id  # <|endoftext|> = 248044
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    total_docs = 0
    batch_texts = []
    BATCH = 512

    with out_path.open("wb") as f:
        def flush_batch():
            nonlocal total_tokens, total_docs
            if not batch_texts:
                return False
            enc = qwen_tok(batch_texts, add_special_tokens=False)["input_ids"]
            flat = []
            stop = False
            for ids in enc:
                if not ids:
                    continue
                flat.extend(ids)
                flat.append(eos_id)
                total_docs += 1
                if max_qwen_tokens is not None and total_tokens + len(flat) >= max_qwen_tokens:
                    keep = max_qwen_tokens - total_tokens
                    flat = flat[:keep]
                    stop = True
                    break
            if flat:
                arr = np.asarray(flat, dtype="<u4")
                f.write(arr.tobytes())
                total_tokens += len(flat)
            batch_texts.clear()
            return stop

        for doc in docs_iter:
            if doc and doc.strip():
                batch_texts.append(doc)
                if len(batch_texts) >= BATCH:
                    if flush_batch():
                        break
        else:
            flush_batch()

    return total_docs, total_tokens


def repack_textbooks_jsonl(jsonl_path: Path, qwen_tok, eval_cache: Path, eval_zh_dir: Path, out_dir: Path):
    en_guard = build_english_guard(eval_cache)
    zh_guard = build_chinese_guard(eval_zh_dir) if eval_zh_dir.is_dir() else None
    seen = set()
    kept = []
    stats = {"total": 0, "dup": 0, "en_overlap": 0, "zh_overlap": 0, "kept": 0}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["total"] += 1
            rec = json.loads(line)
            txt = (rec.get("text") or "").strip()
            if len(txt) < 200:
                continue
            h = hashlib.sha256(norm(txt).encode("utf-8")).hexdigest()
            if h in seen:
                stats["dup"] += 1
                continue
            seen.add(h)
            if en_overlap(txt, en_guard):
                stats["en_overlap"] += 1
                continue
            if zh_guard is not None and any(True for _ in zh_guard.iter(zh_norm(txt))):
                stats["zh_overlap"] += 1
                continue
            kept.append(txt)
            stats["kept"] += 1

    rng = random.Random(20261204)
    rng.shuffle(kept)
    n_val = max(64, int(len(kept) * 0.02))
    val_docs = kept[:n_val]
    train_docs = kept[n_val:]

    td, tt = write_u4_stream(iter(train_docs), qwen_tok, out_dir / "train.bin")
    vd, vt = write_u4_stream(iter(val_docs), qwen_tok, out_dir / "val.bin")
    return {
        "stats": stats,
        "train_docs": td,
        "train_tokens": tt,
        "val_docs": vd,
        "val_tokens": vt,
        "train_sha256": sha256_file(out_dir / "train.bin"),
        "val_sha256": sha256_file(out_dir / "val.bin"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-tokenizer-dir", type=Path, required=True)
    p.add_argument("--qwen-repo", type=str, default="Qwen/Qwen3.5-0.8B-Base")
    p.add_argument("--old-data-root", type=Path, required=True)
    p.add_argument("--textbooks-jsonl", type=Path, required=True)
    p.add_argument("--eval-cache", type=Path, required=True)
    p.add_argument("--eval-zh-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--replay-max-tokens", type=int, default=120_000_000)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    old_tok = AutoTokenizer.from_pretrained(args.old_tokenizer_dir, local_files_only=True)
    qwen_tok = AutoTokenizer.from_pretrained(args.qwen_repo)
    print(f"[repack] old_vocab={len(old_tok)} -> qwen3.5_vocab={len(qwen_tok)} eos={qwen_tok.eos_token_id}", flush=True)

    manifest = {
        "format": "uint32_le (<u4)",
        "tokenizer_repo": args.qwen_repo,
        "eos_token_id": int(qwen_tok.eos_token_id),
        "pools": {},
    }

    # 1. Repack all 7,881 bilingual chemistry textbook chapters with fresh EN+ZH contamination audit
    print("[repack] Packing bilingual_textbooks (7,881 docs)...", flush=True)
    manifest["pools"]["bilingual_textbooks"] = repack_textbooks_jsonl(
        args.textbooks_jsonl, qwen_tok, args.eval_cache, args.eval_zh_dir, args.out_dir / "bilingual_textbooks"
    )
    print("[repack] bilingual_textbooks:", json.dumps(manifest["pools"]["bilingual_textbooks"]), flush=True)

    # 2. Losslessly re-tokenize every chemistry domain pool from 16k BPE -> Qwen3.5 248k BPE
    chem_pools = [
        "chemistry-extension-v2",
        "arxiv-computational-chemistry-v1",
        "specialist",
        "domain",
        "papers",
        "curriculum",
        "tmqmg-property-reading-v1",
    ]
    for name in chem_pools:
        src = args.old_data_root / name
        dst = args.out_dir / name
        print(f"[repack] Re-tokenizing {name}...", flush=True)
        td, tt = write_u4_stream(decode_16k_bin_to_docs(src / "train.bin", old_tok), qwen_tok, dst / "train.bin")
        vd, vt = write_u4_stream(decode_16k_bin_to_docs(src / "val.bin", old_tok), qwen_tok, dst / "val.bin")
        manifest["pools"][name] = {
            "train_docs": td,
            "train_tokens": tt,
            "val_docs": vd,
            "val_tokens": vt,
            "train_sha256": sha256_file(dst / "train.bin"),
            "val_sha256": sha256_file(dst / "val.bin"),
        }
        print(f"[repack] {name}: train_tok={tt:,} val_tok={vt:,}", flush=True)

    # 3. Sample balanced bilingual EN+ZH general STEM anti-forgetting replay from h100-scale-v2
    v2_dir = args.old_data_root / "h100-scale-v2"
    replay_dst = args.out_dir / "bilingual_replay"
    # Take evenly spaced shards spanning both ZH (shards 0-7) and EN Cosmopedia/Wiki (shards 8-34)
    all_v2 = sorted(v2_dir.glob("train-*.bin"))
    selected_v2 = [all_v2[i] for i in (0, 2, 5, 10, 16, 22, 28, 33) if i < len(all_v2)]
    print(f"[repack] Sampling bilingual anti-forgetting replay ({args.replay_max_tokens:,} Qwen3.5 tokens) from {len(selected_v2)} h100-scale-v2 shards...", flush=True)

    def replay_docs():
        per_shard_old_toks = int((args.replay_max_tokens * 2.2) / max(1, len(selected_v2)))
        for p_bin in selected_v2:
            yield from decode_16k_bin_to_docs(p_bin, old_tok, max_tokens=per_shard_old_toks)

    td, tt = write_u4_stream(replay_docs(), qwen_tok, replay_dst / "train.bin", max_qwen_tokens=args.replay_max_tokens)
    vd, vt = write_u4_stream(decode_16k_bin_to_docs(v2_dir / "val.bin", old_tok), qwen_tok, replay_dst / "val.bin")
    manifest["pools"]["bilingual_replay"] = {
        "source_shards": [p.name for p in selected_v2],
        "train_docs": td,
        "train_tokens": tt,
        "val_docs": vd,
        "val_tokens": vt,
        "train_sha256": sha256_file(replay_dst / "train.bin"),
        "val_sha256": sha256_file(replay_dst / "val.bin"),
    }
    print(f"[repack] bilingual_replay: train_tok={tt:,} val_tok={vt:,}", flush=True)

    total_train = sum(v["train_tokens"] for v in manifest["pools"].values())
    total_val = sum(v["val_tokens"] for v in manifest["pools"].values())
    manifest["total_train_tokens"] = total_train
    manifest["total_val_tokens"] = total_val
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[repack] COMPLETE! total_train_tokens={total_train:,} total_val_tokens={total_val:,}", flush=True)


if __name__ == "__main__":
    main()
