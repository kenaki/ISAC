# latcom: LatCom rebuild (weekend cut)

Rebuild of LatCom (arXiv 2609.37017v1): frozen sender and receiver, a trained compressor, plus a
content control the paper lacks (right vs wrong-question slots). Built on an unmodified LatentMAS
clone; every departure from the paper is a row in `DEPARTURES.md`.

## Setup (once, inside the container)

```bash
docker exec -w /work/ISAC interlat bash latcom/setup.sh
```

Clones LatentMAS at `9a9e4d3` into `external/LatentMAS` (not in git) and downloads
`Qwen3-0.6B-Base`, `Qwen3-4B-Base` and GSM8K. `latcom/lmas.py` is the only place that imports it.

## Run order

Every script runs as `docker exec -w /work/ISAC interlat python -m latcom.<module> ...` and takes
`--config`, `--model` and `--subset`, so the whole chain runs on `Qwen/Qwen3-0.6B-Base` in minutes.

| Step | Module | Output |
|---|---|---|
| 0 | `speed` (measurements), `pytest latcom/tests` | `logs/speed_4b.txt` |
| 1 | `run_baselines` | `runs/baselines_4b/<method>.jsonl` |
| 2 | `data_qa`, `filter_qa` | `data/qa/{train,eval}.jsonl` |
| 3 | `check_raw_z`, `cache_traj` | `data/traj/<model>/<split>.npy` |
| 4 | `compressor`, `losses` (library) | |
| 5 | `train` | `runs/<name>/` |
| 6 | `eval_pivot`, `summarize` | `results/latcom/pivot-table.md` |

`data/`, `runs/`, `logs/` and `cache/` stay out of git.

## Shim defaults (`lmas.py`)

Greedy decoding, `<|im_end|>` added as a stop token, left padding with the attention mask carried
through the latent loop (`pad_fix=True`). `pad_fix=False, stop_ids=()` gives the as-published
behaviour (right padding, sampling aside). See `DEPARTURES.md` for why.
