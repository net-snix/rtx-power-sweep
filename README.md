# RTX Power Sweep

Small SSH-based benchmark harness for testing local LLM throughput and efficiency across NVIDIA GPU power limits.

> [!WARNING]
> This repo touches GPU power limits, starts model servers, and assumes a specific remote Linux/NVIDIA/vLLM shape. It is highly recommended to hand this repo to your coding agent and ask it to optimize, adapt, and verify it for your exact hardware and setup before running full sweeps.

It was built for RTX 3090 / RTX Pro 6000 experiments, but the scripts are generic enough for a Linux host with:

- SSH access
- `nvidia-smi`
- passwordless `sudo nvidia-smi -pl ...`
- `vllm serve`
- downloaded local model folders

The basic idea is simple:

1. Your local machine uploads a temporary Python benchmark script to the remote GPU box over SSH.
2. The remote script starts `vllm serve` for one local model.
3. For each power limit, it runs warmup + repeated generation requests.
4. While the generation is running, it samples GPU power with `nvidia-smi`.
5. It writes CSV/JSON results on the remote host.
6. The local script copies those results back and generates graphs.

The harness records:

- power limit
- measured average watts
- peak watts
- output tokens/sec
- tokens/sec/watt
- sample count

It also generates simple white-background SVG/PNG-style graphs:

- red = output speed, tok/s
- blue = efficiency, tok/s/W
- dashed vertical line = max efficiency point

## Requirements

### Local machine

The local machine is where you run this repo.

Required:

- Python 3.10+
- `ssh`
- `scp`

Optional for PNG graph export:

- macOS `sips`, or
- `rsvg-convert`, or
- `cairosvg`

If none of those are installed, SVG graphs still work.

### Remote GPU host

The remote host is the Linux machine with the NVIDIA GPU.

Required:

- NVIDIA driver
- `nvidia-smi`
- `vllm` on `PATH`
- local model folders already downloaded
- SSH login from your local machine
- passwordless permission for changing GPU power limit:

```bash
sudo -n nvidia-smi -i 0 -pl 250
```

That command must work without prompting for a password.

This tool does **not** download models. Download models first, then put their remote paths in the config.

## Files

- `scripts/run_remote_power_sweep.py` - run one model power sweep over SSH.
- `scripts/run_model_suite.py` - run several model sweeps from a JSON config.
- `scripts/make_power_graph.py` - generate the simple output-vs-power graph.
- `configs/rtx3090-popular-models.example.json` - example suite from the 3090 test.

## Quick Start

Clone the repo, then copy the example config:

```bash
cp configs/rtx3090-popular-models.example.json configs/my-suite.json
```

Edit `configs/my-suite.json`:

```bash
nano configs/my-suite.json
```

Change at least these fields:

- `ssh_host`
- `gpu_index`
- `restore_power`
- each model `path`

Then run the suite:

```bash
python3 scripts/run_model_suite.py --config configs/my-suite.json
```

Results go to:

```text
results/<suite-name>/
```

Each model gets:

```text
results/<suite-name>/<model-slug>/latest-remote/results.csv
results/<suite-name>/<model-slug>/latest-remote/results.json
results/<suite-name>/<model-slug>/<model-slug>-simple-output-vs-power.svg
results/<suite-name>/<model-slug>/<model-slug>-simple-output-vs-power.png
```

The suite also writes:

```text
results/<suite-name>/summary.json
results/<suite-name>/average-results.csv
results/<suite-name>/<suite-name>-average-simple-output-vs-power.svg
results/<suite-name>/<suite-name>-average-simple-output-vs-power.png
```

## Config Explained

Top-level config:

```json
{
  "suite_name": "rtx3090-power-suite",
  "ssh_host": "my-gpu-box",
  "gpu_index": "0",
  "restore_power": 420,
  "port": 8010,
  "stop_existing": false,
  "steps": [100, 125, 150, 175, 200, 225, 250],
  "models": []
}
```

Fields:

- `suite_name`: folder name under `results/`.
- `ssh_host`: SSH host alias or hostname.
- `gpu_index`: GPU index passed to `nvidia-smi -i` and `CUDA_VISIBLE_DEVICES`.
- `restore_power`: power limit restored after each model run.
- `port`: remote localhost port used by `vllm serve`.
- `stop_existing`: if true, kills common existing model servers before each run.
- `steps`: power limits to test, in watts.
- `models`: list of model definitions.

Model config:

```json
{
  "slug": "qwen3-8b-awq",
  "display": "Qwen3 8B AWQ",
  "kind": "dense INT4",
  "path": "/models/qwen3-8b-awq",
  "extra_vllm_args": ["--enforce-eager"],
  "gpu_memory_utilization": "0.92",
  "max_model_len": 4096
}
```

Fields:

- `slug`: filesystem-safe model id for results.
- `display`: human-readable graph title.
- `kind`: metadata written to `summary.json`.
- `path`: remote path to the downloaded model folder.
- `extra_vllm_args`: optional list of extra args passed to `vllm serve`.
- `gpu_memory_utilization`: optional per-model override.
- `max_model_len`: optional per-model override.

The `repo` field in the example config is only metadata. The scripts do not download from Hugging Face.

## One Model

```bash
python3 scripts/run_remote_power_sweep.py \
  --ssh-host my-gpu-box \
  --model-path /models/example-model \
  --model-name example-model \
  --gpu-index 0 \
  --restore-power 420 \
  --steps 100,125,150,175,200,225,250,275,300,325,350,375,400,425,450 \
  --results-dir results/example-model
```

Use this when you want to test only one model without making a suite config.

## How a Run Works

For each model, `run_model_suite.py` calls `run_remote_power_sweep.py`.

For each power step, the remote benchmark does:

1. Set GPU power limit with `sudo -n nvidia-smi -pl`.
2. Wait a few seconds for the limit to settle.
3. Send one warmup request.
4. Start a background sampler that polls `nvidia-smi` every 0.1s.
5. Send 3 chat completion requests with `max_tokens=256`.
6. Stop the sampler.
7. Compute average tok/s, measured watts, and tok/s/W.

The script restores the configured power limit in a `finally` block and terminates the `vllm` process it started.

## Output Files

Per model:

```text
results/<suite>/<model>/latest-remote/results.csv
results/<suite>/<model>/latest-remote/results.json
results/<suite>/<model>/<model>-simple-output-vs-power.svg
results/<suite>/<model>/<model>-simple-output-vs-power.png
```

Suite average:

```text
results/<suite>/summary.json
results/<suite>/average-results.csv
results/<suite>/<suite>-average-simple-output-vs-power.svg
results/<suite>/<suite>-average-simple-output-vs-power.png
```

`results.csv` columns are documented in `docs/results-format.md`.

## Safety Notes

This script changes GPU power limits. Do not run it on a shared machine unless you know what else is using the GPU.

Before running:

```bash
ssh my-gpu-box 'nvidia-smi'
```

Make sure the target GPU is the one you expect.

If a run fails, the script should restore `restore_power`, but you can manually restore it:

```bash
ssh my-gpu-box 'sudo -n nvidia-smi -i 0 -pl 420'
```

If a model server is left running:

```bash
ssh my-gpu-box 'pgrep -af "vllm serve|sglang.launch_server|llama-server|trtllm-serve"'
```

Then stop only the process you intend to stop.

## Troubleshooting

### `sudo: a password is required`

The remote user cannot change power limits non-interactively. Configure sudoers for `nvidia-smi`, or run with a user that can execute:

```bash
sudo -n nvidia-smi -i 0 -pl 250
```

### `server exited before ready`

`vllm serve` crashed during startup. Check the copied log:

```text
results/<suite>/<model>/<model>-YYYYmmdd-HHMMSS.log
```

Common causes:

- model does not fit in VRAM
- bad model path
- missing vLLM support for the architecture
- extra vLLM args needed for that model

### `No available memory for the cache blocks`

The model weights loaded, but there was not enough VRAM left for KV cache.

Try:

- smaller `max_model_len`
- higher `gpu_memory_utilization`
- `--enforce-eager`
- a smaller quantized model

### PNG was skipped

Install one of:

```bash
brew install librsvg
pipx install cairosvg
```

SVG output still works without PNG conversion.

## Notes

The scripts intentionally do not download models. Download models however you prefer, then point the config at local model paths on the remote Linux host.

The remote script always restores the configured power limit and terminates the vLLM process it started. If `stop_existing` is true, it will also stop existing common model servers before launching.
