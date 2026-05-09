# How RTX Power Sweep Works

RTX Power Sweep is split into three scripts:

- `run_model_suite.py`
- `run_remote_power_sweep.py`
- `make_power_graph.py`

The suite script is the normal entrypoint. It reads a JSON config, loops through the models, runs a remote benchmark for each one, and generates model + average graphs.

## Control Flow

```text
local machine
  |
  | python3 scripts/run_model_suite.py --config configs/my-suite.json
  v
run_model_suite.py
  |
  | for each model
  v
run_remote_power_sweep.py
  |
  | uploads temporary benchmark script over SSH
  v
remote Linux GPU host
  |
  | starts vllm serve
  | sets GPU power limits
  | samples nvidia-smi power draw
  | sends OpenAI-compatible chat completion requests
  | writes results.csv/results.json
  v
local machine
  |
  | copies results back with scp
  | generates SVG/PNG graphs
  v
results/<suite-name>/
```

## What Happens For One Model

For one model, the remote script does this:

1. Optionally stop existing model servers if `stop_existing` is true.
2. Set the GPU to `restore_power` before launch.
3. Start `vllm serve` on `127.0.0.1:<port>`.
4. Wait for `GET /v1/models` to respond.
5. Loop over the configured power steps.
6. For each power step:
   - set the power limit with `sudo -n nvidia-smi -pl`
   - wait `settle_sec`
   - send one warmup request
   - start the power sampler
   - send `repetitions` generation requests
   - stop the sampler
   - calculate tokens/sec and tokens/sec/watt
7. Restore the configured power limit.
8. Terminate the `vllm` process it started.
9. Write `results.csv` and `results.json`.

The local script copies `results.csv` and `results.json` back from the remote host.

## Measurement Method

Throughput is measured from the OpenAI-compatible chat completions endpoint.

Each request records:

- elapsed wall time
- completion tokens from the response `usage` object
- `completion_tokens / elapsed_seconds`

Power is measured by repeatedly polling:

```bash
nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader,nounits
```

The sampler runs only while generation requests are running. Idle launch time and model-loading time are not included in the per-step power averages.

## Why It Uses SSH

The benchmark is designed for a common setup:

- laptop or desktop for controlling the run
- separate Linux GPU box for inference

The local machine does not need CUDA, vLLM, or NVIDIA drivers. Only the remote host does.

## Why It Starts vLLM Itself

The benchmark needs a clean model process per model so the result is tied to known launch args:

- model path
- max context length
- GPU memory utilization
- extra vLLM args
- GPU index

It also lets the script cleanly terminate the process and restore the power limit after the run.

## What To Change For Your Own Machine

In the config, change:

- `ssh_host`: your Linux GPU host
- `gpu_index`: target GPU index from `nvidia-smi`
- `restore_power`: normal power limit to restore after each model
- `steps`: power limits you want to test
- model `path`: remote model folder path

If a model needs special vLLM flags, add:

```json
"extra_vllm_args": ["--enforce-eager"]
```

or:

```json
"extra_vllm_args": ["--max-num-batched-tokens", "4096"]
```

## What The Graph Shows

Each graph has two y-axes:

- left/red: output speed in tokens/sec
- right/blue: efficiency in tokens/sec/watt

The dashed vertical line marks the best efficiency power limit.

This makes it easy to see where the model stops gaining much speed from extra watts.

