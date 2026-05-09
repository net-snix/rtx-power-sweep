#!/usr/bin/env python3
"""Run a multi-model power sweep suite from a JSON config."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import subprocess
import sys
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[1]
SWEEP_SCRIPT = ROOT / "scripts" / "run_remote_power_sweep.py"
GRAPH_SCRIPT = ROOT / "scripts" / "make_power_graph.py"


def run(cmd: list[str]) -> int:
    proc = subprocess.Popen(cmd, cwd=ROOT)
    return proc.wait()


def load_config(path: pathlib.Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    required = ["suite_name", "ssh_host", "gpu_index", "restore_power", "steps", "models"]
    missing = [key for key in required if key not in config]
    if missing:
        raise SystemExit(f"missing config keys: {', '.join(missing)}")
    return config


def step_string(config: dict[str, Any]) -> str:
    return ",".join(str(int(step)) for step in config["steps"])


def model_results_dir(results_root: pathlib.Path, model: dict[str, Any]) -> pathlib.Path:
    return results_root / model["slug"]


def graph_model(results_root: pathlib.Path, model: dict[str, Any], *, no_png: bool) -> None:
    model_dir = model_results_dir(results_root, model)
    csv_path = model_dir / "latest-remote" / "results.csv"
    if not csv_path.exists():
        return
    cmd = [
        sys.executable,
        str(GRAPH_SCRIPT),
        "--csv",
        str(csv_path),
        "--output-dir",
        str(model_dir),
        "--output-stem",
        f"{model['slug']}-simple-output-vs-power",
        "--title",
        f"{model['display']} output vs power",
    ]
    if no_png:
        cmd.append("--no-png")
    rc = run(cmd)
    if rc != 0:
        raise SystemExit(rc)


def summarize(results_root: pathlib.Path, config: dict[str, Any], *, no_png: bool) -> None:
    results_root.mkdir(parents=True, exist_ok=True)
    model_summaries = []
    by_power: dict[float, list[dict[str, float]]] = {}

    for model in config["models"]:
        csv_path = model_results_dir(results_root, model) / "latest-remote" / "results.csv"
        if not csv_path.exists():
            model_summaries.append({**model, "status": "missing_results"})
            continue

        rows = []
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                parsed = {key: float(value) for key, value in row.items()}
                rows.append(parsed)
                by_power.setdefault(parsed["power_limit_w"], []).append(parsed)

        best_eff = max(rows, key=lambda row: row["tok_per_w"])
        fastest = max(rows, key=lambda row: row["tok_s"])
        model_summaries.append({
            **model,
            "status": "ok",
            "points": len(rows),
            "best_eff_power_w": best_eff["power_limit_w"],
            "best_eff_tok_s": best_eff["tok_s"],
            "best_eff_tok_per_w": best_eff["tok_per_w"],
            "fastest_power_w": fastest["power_limit_w"],
            "fastest_tok_s": fastest["tok_s"],
        })

    avg_rows = []
    for power in sorted(by_power):
        rows = by_power[power]
        avg_rows.append({
            "power_limit_w": power,
            "avg_power_w": sum(row["avg_power_w"] for row in rows) / len(rows),
            "tok_s": sum(row["tok_s"] for row in rows) / len(rows),
            "tok_per_w": sum(row["tok_per_w"] for row in rows) / len(rows),
            "models": len(rows),
        })

    (results_root / "summary.json").write_text(json.dumps({
        "suite_name": config["suite_name"],
        "gpu_index": config["gpu_index"],
        "power_steps_w": config["steps"],
        "models": model_summaries,
        "average_rows": avg_rows,
    }, indent=2), encoding="utf-8")

    avg_csv = results_root / "average-results.csv"
    with avg_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["power_limit_w", "avg_power_w", "tok_s", "tok_per_w", "models"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(avg_rows)

    if avg_rows:
        cmd = [
            sys.executable,
            str(GRAPH_SCRIPT),
            "--csv",
            str(avg_csv),
            "--output-dir",
            str(results_root),
            "--output-stem",
            f"{config['suite_name']}-average-simple-output-vs-power",
            "--title",
            f"{config['suite_name']} average output vs power",
        ]
        if no_png:
            cmd.append("--no-png")
        rc = run(cmd)
        if rc != 0:
            raise SystemExit(rc)


def sweep_args(config: dict[str, Any], model: dict[str, Any], results_root: pathlib.Path) -> list[str]:
    model_name = f"{config['suite_name']}-{model['slug']}"
    args = [
        sys.executable,
        str(SWEEP_SCRIPT),
        "--ssh-host",
        config["ssh_host"],
        "--model-path",
        model["path"],
        "--model-name",
        model_name,
        "--results-dir",
        str(model_results_dir(results_root, model)),
        "--remote-script",
        f"/tmp/{model_name}.py",
        "--remote-out-dir",
        f"/tmp/{model_name}",
        "--gpu-index",
        str(config["gpu_index"]),
        "--restore-power",
        str(config["restore_power"]),
        "--port",
        str(config.get("port", 8010)),
        "--steps",
        step_string(config),
        "--gpu-memory-utilization",
        str(model.get("gpu_memory_utilization", config.get("gpu_memory_utilization", "0.90"))),
        "--max-model-len",
        str(model.get("max_model_len", config.get("max_model_len", 4096))),
        "--warmup-tokens",
        str(config.get("warmup_tokens", 64)),
        "--max-tokens",
        str(config.get("max_tokens", 256)),
        "--repetitions",
        str(config.get("repetitions", 3)),
        "--settle-sec",
        str(config.get("settle_sec", 5)),
        "--sample-interval-sec",
        str(config.get("sample_interval_sec", 0.1)),
        "--ready-timeout-sec",
        str(config.get("ready_timeout_sec", 900)),
        "--request-timeout-sec",
        str(config.get("request_timeout_sec", 300)),
        "--run-name",
        "latest-remote",
    ]
    if config.get("hf_home"):
        args.extend(["--hf-home", config["hf_home"]])
    if config.get("stop_existing", False):
        args.append("--stop-existing")
    if model.get("trust_remote_code") is False or config.get("trust_remote_code") is False:
        args.append("--no-trust-remote-code")
    for extra_arg in model.get("extra_vllm_args", []):
        args.extend(["--extra-vllm-arg", str(extra_arg)])
    return args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--results-root", type=pathlib.Path, default=None)
    parser.add_argument("--force", action="store_true", help="rerun models even when results.csv exists")
    parser.add_argument("--no-png", action="store_true", help="write SVG only")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    results_root = args.results_root or (ROOT / "results" / config["suite_name"])
    results_root.mkdir(parents=True, exist_ok=True)

    for model in config["models"]:
        csv_path = model_results_dir(results_root, model) / "latest-remote" / "results.csv"
        if csv_path.exists() and not args.force:
            print(f"SKIP existing {model['slug']}", flush=True)
            graph_model(results_root, model, no_png=args.no_png)
            continue

        print(f"RUN {model['display']}", flush=True)
        rc = run(sweep_args(config, model, results_root))
        if rc != 0:
            print(f"FAILED {model['slug']} rc={rc}", file=sys.stderr, flush=True)
            continue
        graph_model(results_root, model, no_png=args.no_png)

    summarize(results_root, config, no_png=args.no_png)
    print(results_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

