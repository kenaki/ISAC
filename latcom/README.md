# latcom: LatCom replication

Replication of LatCom (arXiv 2609.37017v1): frozen sender and receiver, a trained compressor that turns the
sender's latent steps into 64 slots for the receiver. The authors released no code; the paper is the spec and an
unmodified LatentMAS clone supplies what the paper takes from LatentMAS.

| Read | For |
|---|---|
| `PAPER_AUDIT.md` | The paper against this code: what was wrong before 2026-11-28, what the paper leaves unstated |
| `configs/paper.yaml` | The one config of the replication; every key is marked `[paper]`, `[open]` or `[ours]` |
| `RUNPOD.md` | How to run it on RunPod, step by step, with sizes and costs |
| `DEPARTURES.md` | Dated log of every choice the paper does not settle |

## Run order

`bash latcom/run_paper.sh <step>` from the repo root; each step resumes where it stopped.

| Step | Module | Paper | Output |
|---|---|---|---|
| `candidates` | `data_qa` | HotpotQA + MuSiQue-Ans, yes/no kept (Sec. 4.1, App. B.1) | `data/paper/candidates/` |
| `filter` | `filter_qa` | Drop single-model-solvable and pre-compression-unanswerable examples | `data/paper/filter/`, `kept/` |
| `rationales` | `rationales` | Model-written `Reasoning: ... Answer: ...` targets (Eq. 19) | `data/paper/qa/{train_s1,train_s2,dev}.jsonl` |
| `traj` | `cache_traj`, `sender` | 40 aligned latent steps per sender (Eq. 1-2) | `data/paper/traj/<model>/` |
| `stage1` | `train`, `compressor`, `losses`, `receiver` | Stage 1, Table 6 | `runs/stage1_paper/` |
| `check` | `eval_pivot` | Ours: right slots against another question's slots on held-out rows | `runs/pivot_stage1_paper/` |
| `smoke` | all of the above on Qwen3-0.6B-Base, then `pytest latcom/tests` | | `data/smoke/`, `runs/smoke/` |

Not built yet: Stage 2 (multi-sender training) and the evaluation on the paper's seven benchmarks.
`run_baselines` runs single agent, TextMAS and LatentMAS on GSM8K through the LatentMAS code.

On the Spark the commands run inside the container:
`PY="docker exec -w /work/ISAC interlat python" bash latcom/run_paper.sh smoke`.

## Layout

- `data/`, `runs/`, `logs/` stay out of git. `runs/INDEX.md` lists the runs; runs from before 2026-11-28 are in
  `runs/_archive/` and their configs in `configs/archive_2026-11-28/`. None of them replicates the paper.
- `lmas.py` is the only place that imports LatentMAS (`external/LatentMAS`, pinned at `9a9e4d3`, cloned by
  `setup.sh`). Its shim decodes greedily, as the paper states, and fixes batch padding in the latent rollout.
- Options that are not the paper's stay in the code, off by default: `readout: realign | mix | linear`,
  `relay: prompt+latent`, `lora: {...}`.
