"""Mirror immutable Colab checkpoint notices over authenticated HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import threading
import time

import requests
from colab_cli.common import State
from colab_cli.contents import ContentsClient


def fetch(session, remote, dst, size, expected):
    url = session.url.rstrip("/") + "/files/content/vectaix/" + remote
    params = {"authuser": "0", "colab-runtime-proxy-token": session.token}
    tmp = dst.with_name(dst.name + ".partial")
    with tmp.open("wb") as f:
        f.truncate(size)
    chunk = 8 * 1024**2
    thread = threading.local()
    def part(start):
        end = min(start + chunk, size) - 1
        if not hasattr(thread, "http"):
            thread.http = requests.Session()
        for attempt in range(6):
            try:
                with thread.http.get(url, params=params, headers={"Range": f"bytes={start}-{end}"},
                                     stream=True, timeout=(15, 100)) as response:
                    partial = response.status_code == 206 and response.headers.get("Content-Range") == f"bytes {start}-{end}/{size}"
                    whole = (start == 0 and end == size - 1 and response.status_code == 200
                             and response.headers.get("Content-Length") == str(size))
                    if not (partial or whole):
                        raise ValueError("Runtime file range changed")
                    with tmp.open("r+b") as out:
                        out.seek(start)
                        for data in response.iter_content(256 * 1024):
                            out.write(data)
                        if out.tell() != end + 1:
                            raise OSError("Short response")
                return
            except (requests.RequestException, OSError, ValueError):
                if attempt == 5:
                    raise OSError(f"Range starting at {start} did not verify") from None
                time.sleep(min(2 ** attempt, 12))
    with ThreadPoolExecutor(12) as workers:
        list(workers.map(part, range(0, size, chunk)))
    with tmp.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != expected:
            raise ValueError("Local mirror digest differs from the runtime notice")
    os.replace(tmp, dst)


def archive(file, dest, digest):
    for attempt in range(4):
        put = subprocess.run(["rclone", "copyto", str(file), dest, "--immutable", "--drive-chunk-size", "64M"],
                             capture_output=True)
        if put.returncode == 0:
            result = subprocess.run(["rclone", "md5sum", dest], capture_output=True, text=True)
            if result.returncode == 0 and result.stdout.split()[0] == digest:
                print("Drive verified", file.name, flush=True)
                return
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"Private Drive verification failed for {file.name}")


def training_finished(client, path):
    try:
        client.download("/content/vectaix/tpu-final/metrics.jsonl", str(path))
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    except (FileNotFoundError, requests.RequestException, ValueError):
        return False
    target = next((row["steps"] for row in rows if row["event"] == "initialize"), None)
    return target is not None and any(row["event"] == "checkpoint" and row["step"] == target for row in rows)


def watch(name, output, drive):
    output.mkdir(parents=True, exist_ok=True)
    state = State()
    acknowledged = set()
    first_seen = {}
    transfers = []
    next_completion_check = 0
    with ThreadPoolExecutor(2) as uploads:
        while True:
            session = state.get_session(name, ignore_missing_session=True)
            if session is None:
                time.sleep(15)
                continue
            client = ContentsClient(session)
            try:
                client.download("/content/vectaix/archive-pending.json", str(output / "notice.json"))
                notice = json.loads((output / "notice.json").read_text())
            except (FileNotFoundError, requests.RequestException, ValueError):
                if time.monotonic() >= next_completion_check:
                    if training_finished(client, output / "final-training-metrics.jsonl"):
                        break
                    next_completion_check = time.monotonic() + 60
                time.sleep(12)
                continue
            artifact = notice["artifact"]
            if artifact in acknowledged:
                time.sleep(8)
                continue
            if time.monotonic() - first_seen.setdefault(artifact, time.monotonic()) < 95:
                time.sleep(10)
                continue
            if not re.fullmatch(r"tpu-(main|extension|domain|final)-[0-9]{6}-(native\.pkl|hf\.tar)", artifact):
                raise ValueError("Unexpected artifact name")
            remote = PurePosixPath(notice["file"])
            stage = artifact.rsplit("-", 2)[0]
            if remote.parts not in ((stage, "latest.pkl"), (stage, artifact)):
                raise ValueError("Unexpected runtime path")
            local = output / artifact
            print("Mirroring", artifact, flush=True)
            try:
                if not local.exists():
                    fetch(session, str(remote), local, notice["bytes"], notice["md5"])
                else:
                    with local.open("rb") as f:
                        if hashlib.file_digest(f, "md5").hexdigest() != notice["md5"]:
                            raise ValueError("Existing archive differs")
                receipt = output / (artifact + ".json")
                receipt.write_text(json.dumps(notice))
                client.upload(str(receipt), "/content/vectaix/archive-receipt-" + artifact + ".json")
            except (OSError, ValueError, requests.RequestException) as exc:
                try:
                    client._request("GET", "/content/vectaix/" + str(remote), params={"content": "0"})
                except FileNotFoundError:
                    local.with_name(local.name + ".partial").unlink(missing_ok=True)
                    print("Runtime released the archived snapshot", artifact, flush=True)
                    continue
                except requests.RequestException:
                    pass
                print("Retrying runtime notice", artifact, type(exc).__name__, flush=True)
                time.sleep(10)
                continue
            print("Local digest verified", artifact, notice["md5"], flush=True)
            acknowledged.add(artifact)
            if notice.get("stage_final") and stage in ("tpu-extension", "tpu-domain") and artifact.endswith("-native.pkl"):
                transfers.append(uploads.submit(archive, local, drive + "/" + artifact, notice["md5"]))
            if stage == "tpu-final" and artifact.endswith("-hf.tar"):
                break
        for transfer in transfers:
            transfer.result()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--out", type=Path, default=Path("runs/recovery-mirror"))
    p.add_argument("--drive", required=True)
    a = p.parse_args()
    watch(a.session, a.out, a.drive.rstrip("/"))
