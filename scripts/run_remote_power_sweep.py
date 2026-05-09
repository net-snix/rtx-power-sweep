#!/usr/bin/env python3
"""Run one vLLM power-limit sweep on a remote Linux/NVIDIA host over SSH."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import shlex
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]


REMOTE_CODE = r'''
import csv
import json
import os
import subprocess
import sys
import time
import urllib.request

CONFIG = json.loads(CONFIG_JSON)


def run(cmd, check=True):
    return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=check)


def shell(cmd, check=True):
    return subprocess.run(
        cmd,
        shell=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
        executable="/bin/bash",
    )


def stop_existing():
    shell("pkill -TERM -f 'sglang.launch_server|vllm serve|llama-server|trtllm-serve' || true", check=False)
    time.sleep(6)
    shell("pkill -KILL -f 'sglang.launch_server|vllm serve|llama-server|trtllm-serve' || true", check=False)


def set_power(limit):
    run(["sudo", "-n", "nvidia-smi", "-i", CONFIG["gpu_index"], "-pl", str(limit)])


def gpu_query(fields):
    out = run([
        "nvidia-smi",
        "-i",
        CONFIG["gpu_index"],
        f"--query-gpu={fields}",
        "--format=csv,noheader,nounits",
    ]).stdout.strip()
    return [part.strip() for part in out.split(",")]


def launch_vllm():
    os.makedirs(CONFIG["out_dir"], exist_ok=True)
    log_path = os.path.join(CONFIG["out_dir"], "vllm.log")
    cmd = [
        "vllm",
        "serve",
        CONFIG["model_path"],
        "--host",
        "127.0.0.1",
        "--port",
        str(CONFIG["port"]),
        "--served-model-name",
        CONFIG["model_name"],
        "--max-model-len",
        str(CONFIG["max_model_len"]),
        "--gpu-memory-utilization",
        str(CONFIG["gpu_memory_utilization"]),
    ]
    if CONFIG["trust_remote_code"]:
        cmd.append("--trust-remote-code")
    cmd.extend(CONFIG["extra_vllm_args"])

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = CONFIG["gpu_index"]
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if CONFIG.get("hf_home"):
        env["HF_HOME"] = CONFIG["hf_home"]

    handle = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL)
    return proc, handle, log_path


def wait_ready(proc):
    deadline = time.time() + CONFIG["ready_timeout_sec"]
    url = f"http://127.0.0.1:{CONFIG['port']}/v1/models"
    last = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited before ready with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status < 500:
                    return
        except Exception as exc:
            last = str(exc)
        time.sleep(2)
    raise RuntimeError(f"server not ready: {last}")


def request_once(max_tokens):
    payload = {
        "model": CONFIG["model_name"],
        "messages": [{"role": "user", "content": CONFIG["prompt"]}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{CONFIG['port']}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=CONFIG["request_timeout_sec"]) as response:
        raw = response.read()
    elapsed = time.perf_counter() - started
    data = json.loads(raw)
    usage = data.get("usage") or {}
    completion_tokens = usage.get("completion_tokens") or max_tokens
    return {
        "elapsed_sec": elapsed,
        "completion_tokens": completion_tokens,
        "tok_s": completion_tokens / elapsed if elapsed > 0 else 0,
    }


def sample_power(stop_file, out_csv):
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["t", "power_w", "gpu_util_pct", "memory_used_mib", "temperature_c"],
        )
        writer.writeheader()
        while not os.path.exists(stop_file):
            try:
                power, util, mem, temp = gpu_query("power.draw,utilization.gpu,memory.used,temperature.gpu")
                writer.writerow({
                    "t": time.time(),
                    "power_w": float(power),
                    "gpu_util_pct": float(util),
                    "memory_used_mib": float(mem),
                    "temperature_c": float(temp),
                })
                handle.flush()
            except Exception:
                pass
            time.sleep(CONFIG["sample_interval_sec"])


def read_powers(path):
    values = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                value = float(row["power_w"])
            except Exception:
                continue
            if value >= 50:
                values.append(value)
    return values


def bench_step(limit):
    set_power(limit)
    time.sleep(CONFIG["settle_sec"])
    request_once(CONFIG["warmup_tokens"])

    stop_file = os.path.join(CONFIG["out_dir"], f"stop_{limit}")
    sample_csv = os.path.join(CONFIG["out_dir"], f"samples_{limit}.csv")
    try:
        os.unlink(stop_file)
    except FileNotFoundError:
        pass

    sampler = subprocess.Popen([sys.executable, __file__, "sample", stop_file, sample_csv])
    results = []
    try:
        for _ in range(CONFIG["repetitions"]):
            results.append(request_once(CONFIG["max_tokens"]))
    finally:
        open(stop_file, "w").close()
        try:
            sampler.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sampler.terminate()
            sampler.wait(timeout=10)

    powers = read_powers(sample_csv)
    avg_tok_s = sum(item["tok_s"] for item in results) / len(results)
    avg_completion_tokens = sum(item["completion_tokens"] for item in results) / len(results)
    avg_elapsed = sum(item["elapsed_sec"] for item in results) / len(results)
    avg_power = sum(powers) / len(powers) if powers else 0
    peak_power = max(powers) if powers else 0
    return {
        "power_limit_w": limit,
        "avg_power_w": round(avg_power, 3),
        "peak_power_w": round(peak_power, 3),
        "tok_s": round(avg_tok_s, 3),
        "tok_per_w": round(avg_tok_s / avg_power, 5) if avg_power else 0,
        "avg_completion_tokens": round(avg_completion_tokens, 2),
        "avg_elapsed_sec": round(avg_elapsed, 4),
        "repetitions": len(results),
        "sample_count": len(powers),
    }


def write_results(rows, log_path):
    payload = {
        "model": CONFIG["model_path"],
        "model_name": CONFIG["model_name"],
        "rows": rows,
        "vllm_log": log_path,
    }
    with open(os.path.join(CONFIG["out_dir"], "results.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    if rows:
        with open(os.path.join(CONFIG["out_dir"], "results.csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return payload


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "sample":
        sample_power(sys.argv[2], sys.argv[3])
        return 0

    os.makedirs(CONFIG["out_dir"], exist_ok=True)
    if CONFIG["stop_existing"]:
        stop_existing()

    set_power(CONFIG["restore_power"])
    proc, log_handle, log_path = launch_vllm()
    rows = []
    try:
        wait_ready(proc)
        for step in CONFIG["power_steps"]:
            print(f"STEP {step}", flush=True)
            rows.append(bench_step(step))
            write_results(rows, log_path)
    finally:
        set_power(CONFIG["restore_power"])
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_handle.close()

    print(json.dumps(write_results(rows, log_path), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def parse_steps(value: str) -> list[int]:
    steps = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not steps:
        raise argparse.ArgumentTypeError("at least one power step is required")
    return steps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-host", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--results-dir", type=pathlib.Path, required=True)
    parser.add_argument("--remote-script", default=None)
    parser.add_argument("--remote-out-dir", default=None)
    parser.add_argument("--gpu-index", default="0")
    parser.add_argument("--restore-power", type=int, required=True)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--steps", type=parse_steps, required=True)
    parser.add_argument("--gpu-memory-utilization", default="0.90")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--warmup-tokens", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--settle-sec", type=float, default=5.0)
    parser.add_argument("--sample-interval-sec", type=float, default=0.1)
    parser.add_argument("--ready-timeout-sec", type=int, default=900)
    parser.add_argument("--request-timeout-sec", type=int, default=300)
    parser.add_argument("--hf-home", default="/LINUX/Models/hf")
    parser.add_argument("--prompt", default=(
        "You are running a GPU benchmark. Write a compact but detailed explanation "
        "of why network engineers care about deterministic latency, queueing, and "
        "throughput. Keep going until the token budget is used."
    ))
    parser.add_argument("--extra-vllm-arg", action="append", default=[])
    parser.add_argument("--stop-existing", action="store_true")
    parser.add_argument("--no-trust-remote-code", action="store_true")
    parser.add_argument("--run-name", default="latest-remote")
    return parser


def run(cmd: list[str], *, input_text: str | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        input=input_text,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in args.model_name)
    remote_script = args.remote_script or f"/tmp/{safe_name}_power_sweep.py"
    remote_out_dir = args.remote_out_dir or f"/tmp/{safe_name}_power_sweep"

    config = {
        "model_path": args.model_path,
        "model_name": args.model_name,
        "out_dir": remote_out_dir,
        "power_steps": args.steps,
        "gpu_index": str(args.gpu_index),
        "restore_power": args.restore_power,
        "stop_existing": args.stop_existing,
        "port": args.port,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "warmup_tokens": args.warmup_tokens,
        "max_tokens": args.max_tokens,
        "repetitions": args.repetitions,
        "settle_sec": args.settle_sec,
        "sample_interval_sec": args.sample_interval_sec,
        "ready_timeout_sec": args.ready_timeout_sec,
        "request_timeout_sec": args.request_timeout_sec,
        "hf_home": args.hf_home,
        "prompt": args.prompt,
        "extra_vllm_args": args.extra_vllm_arg,
        "trust_remote_code": not args.no_trust_remote_code,
    }
    remote_code = REMOTE_CODE.replace("CONFIG_JSON", repr(json.dumps(config)))

    run(["ssh", args.ssh_host, f"cat > {shlex.quote(remote_script)}"], input_text=remote_code)

    log_path = args.results_dir / f"{safe_name}-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    remote = subprocess.Popen(
        ["ssh", args.ssh_host, f"python3 {shlex.quote(remote_script)}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert remote.stdout is not None
    with log_path.open("w", encoding="utf-8") as log:
        for line in remote.stdout:
            print(line, end="")
            log.write(line)
            log.flush()

    rc = remote.wait()
    if rc != 0:
        return rc

    fetch_dir = args.results_dir / args.run_name
    fetch_dir.mkdir(parents=True, exist_ok=True)
    run(["scp", f"{args.ssh_host}:{remote_out_dir}/results.json", str(fetch_dir / "results.json")])
    run(["scp", f"{args.ssh_host}:{remote_out_dir}/results.csv", str(fetch_dir / "results.csv")])
    print(fetch_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

