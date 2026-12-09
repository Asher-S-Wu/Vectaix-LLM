"""Read the scale trainer's Drive logs and verify HF exports using Drive hashes."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import math
import re
import statistics
import subprocess
import time


CST = timezone(timedelta(hours=8))
HF_FILES = {
    "model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
    "special_tokens_map.json", "tokenizer_config.json", "progress.json",
}
drive_roots = {}


def command(*args):
    return subprocess.check_output(args, timeout=300).decode("utf-8").strip()


def drive_path(value):
    for folder, root in drive_roots.items():
        if value == folder or value.startswith(folder + "/"):
            return root + value[len(folder):].lstrip("/")
    return value


def drive(*args):
    return command("rclone", *map(drive_path, args), "--log-level", "ERROR")


def write_report(remote, content):
    subprocess.run(["rclone", "rcat", drive_path(remote), "--log-level", "ERROR"],
                   input=content.encode("utf-8"), check=True, timeout=300)


def stamp(ts):
    return datetime.fromtimestamp(ts, CST).strftime("%Y-%m-%d %H:%M:%S")


def runtime_metrics(session, stage):
    from colab_cli.common import State
    from colab_cli.contents import ContentsClient

    client = ContentsClient(State().get_session(session))
    try:
        data = client._request("GET", f"content/runs/{stage}/metrics.jsonl", params={"content": "1"})
    except Exception as error:
        # Transport errors may include the runtime credential in their request URL.
        raise RuntimeError(f"Could not read Colab metrics ({type(error).__name__})") from None
    raw = base64.b64decode(data["content"]).decode() if data["format"] == "base64" else data["content"]
    return [json.loads(line) for line in raw.splitlines()]


def verify_export(remote, entry, setup, checkpoint):
    folder = remote + "/" + entry["Name"]
    listing = json.loads(drive("lsjson", folder, "--files-only", "--hash", "--hash-type", "SHA-256"))
    files = {file["Name"]: file for file in listing}
    if not (HF_FILES | {"SHA256SUMS"}).issubset(files):
        return None  # The trainer uploads the directory one file at a time.
    if len(listing) != len(HF_FILES) + 1:
        raise ValueError(f"Unexpected or duplicate files in {folder}")
    with ThreadPoolExecutor(2) as pool:
        sums, progress_text = pool.map(lambda name: drive("cat", folder + "/" + name),
                                       ["SHA256SUMS", "progress.json"])
    entries = [line.split(None, 1) for line in sums.splitlines()]
    if len(entries) != len(HF_FILES) or {name for _, name in entries} != HF_FILES:
        raise ValueError(f"Incomplete manifest in {folder}")
    for digest, name in entries:
        if not re.fullmatch("[0-9a-f]{64}", digest) or digest != files[name]["Hashes"]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {folder}/{name}")
    progress = json.loads(progress_text)
    for key in ("step", "tokens"):
        if progress[key] != checkpoint[key]:
            raise ValueError(f"{key} differs between metrics and {folder}")
    if progress["stage"] != setup["stage"] or entry["Name"] != f"hf-step-{progress['step']:06d}":
        raise ValueError(f"Training identity differs in {folder}")
    return {"remote": folder, "verified_at": stamp(time.time()), "progress": progress,
            "files": {name: {"size": files[name]["Size"], "sha256": digest} for digest, name in entries}}


def inspect(args, reports, receipts):
    with ThreadPoolExecutor(3) as pool:
        metrics = pool.submit(drive, "cat", args.remote + "/metrics.jsonl")
        roots = pool.submit(drive, "lsjson", args.remote, "--hash", "--hash-type", "SHA-256")
        status = pool.submit(command, "colab", "status", "-s", args.session)
        raw, root, session = metrics.result(), json.loads(roots.result()), status.result()
    rows = [json.loads(line) for line in raw.splitlines()]
    setup = rows[0]
    if setup["event"] != "initialize" or setup["stage"] != args.remote.rsplit("/", 1)[-1]:
        raise ValueError("Unexpected training log")
    drive_tail = rows[-1]
    source = "Drive"
    if args.read_runtime and "Status: BUSY" in session and time.time() - drive_tail["time"] > 600:
        live = runtime_metrics(args.session, setup["stage"])
        if not live or live[0] != setup:
            raise ValueError("Colab and Drive logs have different initialization records")
        if live[-1]["time"] > drive_tail["time"]:
            source, rows = "Colab", live
    # A recovery can append to a log that was already ahead of the persisted checkpoint.
    active = []
    for row in rows:
        step = row["step"]
        if row["event"] == "resume":
            active = [r for r in active if r["step"] <= step]
        if "tokens" in row and row["tokens"] != setup["parent_tokens"] + step * setup["batch_tokens"]:
            raise ValueError(f"Token count differs at step {step}")
        active.append(row)
    train = [r for r in active if r["event"] == "train"]
    latest = train[-1]
    for r in train:
        if not all(math.isfinite(r[k]) for k in ("loss", "grad_norm", "tokens_per_s")):
            raise ValueError(f"Nonfinite training metric at step {r['step']}")
    checks = {r["step"]: r for r in active if r["event"] == "checkpoint"}
    validation = [r for r in active if r["event"] == "validation"]
    for r in validation:
        if not all(math.isfinite(r[k]) for k in ("scale_val", "specialist_val", "domain_val")):
            raise ValueError(f"Nonfinite validation metric at step {r['step']}")
    verified = []
    native = None
    for item in root:
        name = item["Name"]
        if name == "latest.pt":
            native = {"bytes": item["Size"], "sha256": item["Hashes"]["sha256"],
                      "mtime": item["ModTime"]}
        if item["IsDir"] and re.fullmatch(r"hf-step-\d{6}", name):
            step = int(name.split("-")[-1])
            if step not in checks:
                continue
            if name not in receipts or step == setup["steps"]:
                proof = verify_export(args.remote, item, setup, checks[step])
                if proof is None:
                    continue
                write_report(reports + "/" + name + ".json", json.dumps(proof, ensure_ascii=False, indent=2) + "\n")
                receipts.add(name)
            verified.append(step)
    rate = statistics.median(r["tokens_per_s"] for r in train[-10:])
    estimate = latest["time"] + (setup["steps"] - latest["step"]) * setup["batch_tokens"] / rate
    val = validation[-1]
    snapshot = {"checked_at": stamp(time.time()), "session": session.splitlines()[0],
                "target_steps": setup["steps"], "training": latest, "validation": val,
                "metrics_source": source, "drive_log_step": drive_tail["step"],
                "drive_log_time": stamp(drive_tail["time"]),
                "verified_hf_steps": sorted(verified), "native_on_drive": native,
                "estimated_finish_excluding_overhead": stamp(estimate)}
    summary = [
        f"# {setup['stage']} 续训进度", "",
        f"核对时间为北京时间 {snapshot['checked_at']}。", "",
        f"- {source} 训练日志时间为 {stamp(latest['time'])}，已完成 {latest['step']:,} / {setup['steps']:,} 步。",
        f"- Drive 日志已同步到第 {drive_tail['step']:,} 步，时间为 {stamp(drive_tail['time'])}。",
        f"- 本轮已处理 {latest['tokens'] - setup['parent_tokens']:,} tokens，累计 {latest['tokens']:,} tokens。",
        f"- 最近训练损失 {latest['loss']:.4f}，梯度范数 {latest['grad_norm']:.4f}，最近十条日志的吞吐中位数为 {rate:,.0f} tokens/s。",
        f"- 按训练步吞吐估算终点为 {stamp(estimate)}，验证、存盘和实例切换耗时另计。",
        "", "| 验证步 | 扩展语料损失 | 专题语料损失 | 领域语料损失 |", "|---:|---:|---:|---:|",
    ]
    summary.extend(f"| {r['step']} | {r['scale_val']:.5f} | {r['specialist_val']:.5f} | {r['domain_val']:.5f} |"
                   for r in validation)
    summary += ["", f"云端会话：`{snapshot['session']}`", ""]
    if verified:
        name = f"hf-step-{max(verified):06d}"
        summary.append(f"最近已核对七项 SHA-256 的导出为 `{name}`，校验记录见同目录的 `{name}.json`。")
    else:
        summary.append("首个完成校验的权重导出待上传。")
    if native:
        summary += ["", f"Drive 当前的 `latest.pt` 为 {native['bytes']:,} 字节，SHA-256 为 `{native['sha256']}`。"]
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(write_report, reports + "/status.json", json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"),
                pool.submit(write_report, reports + "/STATUS.md", "\n".join(summary) + "\n")]
        for job in jobs:
            job.result()
    print(json.dumps(snapshot, ensure_ascii=True), flush=True)
    if setup["steps"] in verified and native and latest["step"] == setup["steps"]:
        return True
    if "Status: BUSY" not in session or time.time() - rows[-1]["time"] > 1800:
        raise RuntimeError(f"Check the Colab allocation and the age of the {source} training log.")
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote", default="gdrive:Vectaix-Chem-1B/runs/a100-scale-v1")
    parser.add_argument("--run-folder-id", help="Google Drive folder ID for the run")
    parser.add_argument("--reports-folder-id", help="Google Drive folder ID for its monitor subfolder")
    parser.add_argument("--session", default="vectaix-train")
    parser.add_argument("--read-runtime", action="store_true",
                        help="Read the Colab VM log when Drive is delayed (requires the Colab CLI Python environment)")
    parser.add_argument("--interval", type=int, help="Poll every N seconds until the final export verifies")
    args = parser.parse_args()
    reports = args.remote.rstrip("/") + "/monitor"
    for folder, folder_id in ((reports, args.reports_folder_id), (args.remote, args.run_folder_id)):
        if folder_id:
            if not re.fullmatch(r"[\w-]+", folder_id):
                parser.error("Invalid Drive folder ID")
            drive_roots[folder] = args.remote.split(":", 1)[0] + ",root_folder_id=" + folder_id + ":"
    if not args.reports_folder_id:
        drive("mkdir", reports)
    receipts = set()
    while True:
        try:
            finished = inspect(args, reports, receipts)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            if not args.interval:
                raise
            print(f"{stamp(time.time())} monitor command failed: {exc}. Retrying in {args.interval}s.", flush=True)
        else:
            if finished or not args.interval:
                break
        time.sleep(args.interval)
