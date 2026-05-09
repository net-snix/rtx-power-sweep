# RTX Power Sweep

Small SSH-based benchmark harness for testing local LLM throughput and efficiency across NVIDIA GPU power limits.

It was built for RTX 3090 / RTX Pro 6000 experiments, but the scripts are generic enough for any Linux host with:

- SSH access
- `nvidia-smi`
- passwordless `sudo nvidia-smi -pl ...`
- `vllm serve`
- downloaded local model folders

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

## Files

- `scripts/run_remote_power_sweep.py` - run one model power sweep over SSH.
- `scripts/run_model_suite.py` - run several model sweeps from a JSON config.
- `scripts/make_power_graph.py` - generate the simple output-vs-power graph.
- `configs/rtx3090-popular-models.example.json` - example suite from the 3090 test.

## Quick Start

Edit the config first:

```bash
cp configs/rtx3090-popular-models.example.json configs/my-suite.json
code configs/my-suite.json
```

Then run:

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

## One Model

```bash
python3 scripts/run_remote_power_sweep.py \
  --ssh-host espenpro6000 \
  --model-path /LINUX/Models/example-model \
  --model-name example-model \
  --gpu-index 0 \
  --restore-power 420 \
  --steps 100,125,150,175,200,225,250,275,300,325,350,375,400,425,450 \
  --results-dir results/example-model
```

## Notes

The scripts intentionally do not download models. Download models however you prefer, then point the config at local model paths on the remote Linux host.

The remote script always restores the configured power limit and terminates the vLLM process it started. If `stop_existing` is true, it will also stop existing common model servers before launching.

