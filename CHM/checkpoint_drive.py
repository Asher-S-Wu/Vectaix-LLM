"""Persist Colab checkpoints using single-file Google Drive resumable sessions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import configparser
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

import requests


def issue(remote, destination, output):
    files = json.loads(subprocess.check_output(["rclone", "lsjson", remote + ":Vectaix-Chem-1B", "--dirs-only"], text=True))
    folder = next(f["ID"] for f in files if f["Name"] == destination)
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string(subprocess.check_output(["rclone", "config", "show", remote], text=True))
    token = json.loads(cfg[remote]["token"])["access_token"]
    from run_curriculum import STAGES
    schedule = [("tpu-main", "stage1", "specialist", 1, 512, 8)] + [s[:6] for s in STAGES]
    names = []
    for stage, corpus, specialist, repeats, length, batch in schedule:
        blocks = [(Path("data", d, "train.bin").stat().st_size // 2 - 1) // length for d in (corpus, specialist)]
        final = (blocks[0] + repeats * blocks[1]) // batch
        for step in sorted({2048, *range(4096, final, 4096), final}):
            if step <= final:
                names.append(f"{stage}-{step:06}-native.pkl")
        names.append(f"{stage}-{final:06}-hf.tar")
    def create(name):
        response = requests.post("https://www.googleapis.com/upload/drive/v3/files",
            params={"uploadType": "resumable", "fields": "id,name,size,md5Checksum"},
            headers={"Authorization": "Bearer " + token, "X-Upload-Content-Type": "application/octet-stream"},
            json={"name": name, "parents": [folder]}, timeout=60)
        response.raise_for_status()
        return name, response.headers["Location"]
    with ThreadPoolExecutor(6) as pool:
        grants = dict(pool.map(create, names))
    with output.open("x", encoding="utf-8") as file:
        json.dump(grants, file)
    os.chmod(output, 0o600)
    print(f"Prepared {len(grants)} file-scoped upload sessions.", flush=True)


def put(path, grant, mirror=None):
    size = path.stat().st_size
    with path.open("rb") as f:
        md5 = hashlib.file_digest(f, "md5").hexdigest()
    if mirror:
        name, pending, receipt_file, final = mirror
        notice = {"artifact": name, "file": str(path), "bytes": size, "md5": md5, "stage_final": final}
        pending.with_suffix(".partial").write_text(json.dumps(notice))
        pending.with_suffix(".partial").replace(pending)
    offset = 0
    query = False
    failures = 0
    with requests.Session() as http, path.open("rb") as f:
        while failures < 16:
            if mirror and receipt_file.exists():
                receipt = json.loads(receipt_file.read_text())
                if all(receipt.get(key) == notice[key] for key in ("artifact", "bytes", "md5")):
                    return {"storage": "workstation", "bytes": size, "md5": md5}
            start = offset
            if query:
                body = b""
                content_range = f"bytes */{size}"
            else:
                f.seek(offset)
                body = f.read(128 * 1024**2)
                content_range = f"bytes {offset}-{offset + len(body) - 1}/{size}"
            try:
                response = http.put(grant, data=body, allow_redirects=False, timeout=(20, 300),
                    headers={"Content-Type": "application/octet-stream", "Content-Range": content_range})
            except requests.RequestException:
                response = None
            if response is not None and response.status_code in (200, 201):
                meta = response.json()
                if meta["md5Checksum"] != md5 or int(meta["size"]) != size:
                    raise ValueError("Drive size or digest mismatch")
                return {"storage": "private_drive", "id": meta["id"], "bytes": size, "md5": md5}
            if response is not None and response.status_code == 308:
                offset = int(response.headers.get("Range", "bytes=0--1").split("0-", 1)[-1]) + 1
                failures = 0 if offset > start else failures + 1
                query = offset == size
                continue
            quota = False
            if response is not None:
                if response.status_code == 403:
                    reasons = response.json().get("error", {}).get("errors", [])
                    quota = any(r.get("reason") in ("rateLimitExceeded", "userRateLimitExceeded") for r in reasons)
                if not quota and response.status_code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"Drive rejected checkpoint with HTTP {response.status_code}")
            failures += 1
            query = True
            time.sleep(max(65 if quota else 0, min(2 ** failures, 75)))
    raise RuntimeError("Drive checkpoint transfer exhausted retries")


def persist(grant_file, folder, step, final, native_snapshot, log):
    grants = json.loads(Path(grant_file).read_text())
    base = f"{folder.name}-{step:06}"
    recorded = {r.get("artifact") for r in (json.loads(line) for line in (folder/"metrics.jsonl").read_bytes().splitlines())
                if r.get("step") == step and r["event"] in ("durable_checkpoint", "durable_export")}
    def store(name, file, event):
        pending = folder.parent / "archive-pending.json"
        ack = folder.parent / ("archive-receipt-" + name + ".json")
        receipt = put(file, grants[name], (name, pending, ack, step == final))
        log(event, step=step, artifact=name, **receipt)
        pending.unlink()
    name = base + "-native.pkl"
    if name in grants:
        if name not in recorded:
            store(name, native_snapshot, "durable_checkpoint")
        native_snapshot.unlink()
    if step == final and base + "-hf.tar" not in recorded:
        name = base + "-hf.tar"
        model = folder / f"hf-step-{step:06}"
        with (model / "SHA256SUMS").open("w") as manifest:
            for p in sorted(p for p in model.iterdir() if p.name != "SHA256SUMS"):
                with p.open("rb") as f:
                    manifest.write(hashlib.file_digest(f, "sha256").hexdigest() + "  " + p.name + "\n")
        archive = folder / name
        with tarfile.open(archive, "w") as tar:
            tar.add(model, arcname=model.name)
            for p in ("metrics.jsonl", "export-parity.npz"):
                tar.add(folder / p, arcname=p)
        store(name, archive, "durable_export")
        archive.unlink()


class CheckpointWriter:
    def __init__(self, grant_file):
        self.grant_file = grant_file
        self.names = set(json.loads(Path(grant_file).read_text()))
        self.worker = ThreadPoolExecutor(1)
        self.previous = None

    def checkpoint(self, folder, step, final, log):
        name = f"{folder.name}-{step:06}-native.pkl"
        if name not in self.names:
            return
        if self.previous:
            self.previous.result()
        snapshot = folder / name
        latest = folder / "latest.pkl"
        if not snapshot.exists():
            os.link(latest, snapshot)
        elif not snapshot.samefile(latest):
            raise ValueError("Existing snapshot points to a different native checkpoint")
        self.previous = self.worker.submit(persist, self.grant_file, folder, step, final, snapshot, log)
        if step == final:
            self.previous.result()
            self.worker.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote", default="gdrive")
    parser.add_argument("--destination", default="recovery-checkpoints")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    issue(args.remote, args.destination, args.output)
