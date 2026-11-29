"""Stream training inputs and individual checkpoint files through the authenticated Colab CLI."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
from filelock import FileLock


def shell(session, command):
    return ["colab", "ssh", "-s", session, "--", command]


def push(session, data):
    cmd = "mkdir -p /content/vectaix && tar -xf - -C /content/vectaix"
    with subprocess.Popen(shell(session, cmd), stdin=subprocess.PIPE) as proc:
        with tarfile.open(mode="w|", fileobj=proc.stdin, bufsize=1024*1024) as tar:
            for name in ("train.bin", "val.bin", "manifest.json", "tokenizer.json"):
                tar.add(data / name, arcname="data/" + name)
            tar.add("train.py", arcname="train.py")
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Colab input transfer failed")


def push_corpus(session, data):
    name = data.name
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
        raise ValueError("Invalid corpus directory name")
    subdir = "/content/vectaix/" + name
    command = f"set -e; test ! -e {subdir}; mkdir -p {subdir}.partial; tar -xf - -C {subdir}.partial; mv -T {subdir}.partial {subdir}"
    with subprocess.Popen(shell(session, command), stdin=subprocess.PIPE) as proc:
        with tarfile.open(mode="w|", fileobj=proc.stdin, bufsize=2**20) as archive:
            for member in ("train.bin","val.bin","tokenizer.json","manifest.json"):
                archive.add(data / member, arcname=member)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Transfer of {name} failed")


def pull(session, remote, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    quoted = shlex.quote(remote)
    digest = subprocess.check_output(shell(session, "sha256sum -- " + quoted), text=True).split()[0]
    if len(digest) != 64:
        raise ValueError("Unexpected digest from runtime")
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("wb") as out:
        subprocess.run(shell(session, "cat -- " + quoted), stdout=out, check=True)
    with temp.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Checkpoint digest mismatch")
    os.replace(temp, path)
    print(digest, path, flush=True)


def fetch_model(session, remote, path):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.mkdir(exist_ok=True)
    directory = shlex.quote(remote)
    checksum_command = (f"cd {directory} && find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 "
                        "| sort -z | xargs -0 -r sha256sum --")
    checksums = subprocess.check_output(shell(session, checksum_command), text=True)
    expected = {line.split(None, 1)[1].removeprefix("./"):line[:64] for line in checksums.splitlines()}
    if any(Path(name).name != name or not re.fullmatch(r"[A-Za-z0-9_.-]+",name) for name in expected):
        raise ValueError("Unexpected filename in a Transformers export")
    if "model.safetensors" not in expected or "tokenizer.json" not in expected:
        raise ValueError("Incomplete remote model")
    got = set()
    members=shlex.join(expected)
    with subprocess.Popen(shell(session, f"cd {directory} && tar -cf - -- {members}"), stdout=subprocess.PIPE) as proc:
        with tarfile.open(mode="r|", fileobj=proc.stdout, bufsize=1024*1024) as archive:
            for member in archive:
                name = member.name
                if name not in expected or Path(name).name != name or not member.isfile():
                    raise ValueError("Unexpected archive member")
                with (temp / name).open("wb") as stream:
                    shutil.copyfileobj(archive.extractfile(member), stream, length=2**20)
                with (temp / name).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected[name]:
                        raise ValueError(f"Digest mismatch: {name}")
                got.add(name)
        proc.stdout.read()
        if proc.wait() or got != set(expected):
            raise RuntimeError("Incomplete model transfer")
    manifest="".join(f"{digest}  {name}\n" for name,digest in expected.items())
    (temp / "SHA256SUMS").write_text(manifest, encoding="utf-8")
    temp.rename(path)
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    actions = parser.add_subparsers(dest="action", required=True)
    up = actions.add_parser("push")
    up.add_argument("data", type=Path)
    corpus = actions.add_parser("corpus")
    corpus.add_argument("data",type=Path)
    down = actions.add_parser("pull")
    down.add_argument("remote")
    down.add_argument("local", type=Path)
    model = actions.add_parser("model")
    model.add_argument("remote")
    model.add_argument("local", type=Path)
    args = parser.parse_args()
    lock_dir=Path(".cache/colab-transfers")
    lock_dir.mkdir(parents=True,exist_ok=True)
    lock_name=hashlib.sha256(args.session.encode()).hexdigest()
    with FileLock(lock_dir/(lock_name+".lock")):
        if args.action == "push":
            push(args.session, args.data)
        elif args.action == "corpus":
            push_corpus(args.session,args.data)
        elif args.action == "pull":
            pull(args.session, args.remote, args.local)
        else:
            fetch_model(args.session, args.remote, args.local)
