# Results Format

Every model sweep writes `results.csv` with these columns:

| Column | Meaning |
|---|---|
| `power_limit_w` | NVIDIA power limit requested with `nvidia-smi -pl`. |
| `avg_power_w` | Average sampled power draw while generation requests were running. |
| `peak_power_w` | Highest sampled power draw during that step. |
| `tok_s` | Average output tokens/sec across repetitions. |
| `tok_per_w` | `tok_s / avg_power_w`. |
| `avg_completion_tokens` | Average completion tokens from the backend usage field. |
| `avg_elapsed_sec` | Average request wall time. |
| `repetitions` | Number of generation requests at this power step. |
| `sample_count` | Number of power samples collected at this power step. |

`summary.json` contains per-model best-efficiency and fastest points plus averaged rows across all successful models.

