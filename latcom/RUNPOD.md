# Running the LatCom replication on RunPod

Everything runs from the repo root with one script, `latcom/run_paper.sh`, and one config,
`latcom/configs/paper.yaml`. RunPod facts below were checked against docs.runpod.io and runpod.io/pricing on
2026-11-28; prices change, so trust the console.

## 1. What to rent

| Choice | Pick | Why |
|---|---|---|
| Cloud | Secure Cloud | Network volumes exist only there |
| Storage | A **network volume**, 250 GB, attached when the pod is created | It is mounted at `/workspace` and survives stopping and terminating the pod. A plain pod volume is deleted on terminate. A network volume cannot be attached later and is tied to one data center, so create it in a data center that has the GPU |
| Template | "Runpod PyTorch" (official) | Brings torch and CUDA; `latcom/requirements.txt` adds the rest |
| GPU for Stage 1 | H200 SXM, 141 GB ($5.29/h) | Measured on the Spark with this config: 83 GB allocated at the peak, at micro-batch 16. That rules out 80 GB cards. 94 and 96 GB cards (H100 NVL $3.19/h, RTX PRO 6000 $2.69/h) may fit but leave almost no room, and are untested |
| Or, for Stage 1 | 2 x A100 SXM 80 GB ($2.19/h each) | One A100 is 3 GB short. With `TRAIN_SET="receiver_device=cuda:1"` the compressor sits on the first card (about 67 GB) and the frozen receiver on the second (under 20 GB); the split is by arithmetic from the measured 83 GB and has not run on two real GPUs yet. The cards take turns, so two are no faster than one |
| GPU for the data steps | The same pod, or any 48 GB+ card | Filter, rationales and rollouts need under 40 GB per card. With `GPUS=N` each of them runs one copy per card on its share of the rows, so N cards are about N times faster for these steps |
| More than 2 cards | Only for the data steps | Training uses one card's compute (the second card of the split only holds the receiver). Training on all cards at once is not built |

Before the first run:
- Add your SSH public key in the RunPod console (Credentials page, SSH Public Keys tab). Connect with the "SSH
  over exposed TCP" command; the basic proxied SSH cannot do scp or rsync.
- Load enough credit or turn on auto-pay. At a zero balance a pod is stopped; a pod without a network volume
  is terminated and its data is gone.
- The pod clones the code from GitHub, so the `latcom` branch has to be committed and pushed first.

## 2. Set up the pod (once)

```bash
cd /workspace && git clone -b latcom git@github.com:kenaki/ISAC.git && cd ISAC
```

The repo is private. Adding `-A` to the SSH command forwards your own GitHub key to the pod for this clone, so
no secret is stored there. Then:

```bash
INSTALL=1 bash latcom/setup.sh
```

```bash
bash latcom/run_paper.sh smoke
```

`setup.sh` installs the packages, clones LatentMAS and downloads the models and datasets (about 45 GB) into
`/workspace/hf`. `smoke` runs the whole chain on the 0.6B model and then the 53 unit tests; it took 10 minutes
on the Spark. Do not start a long step until it ends with `done: smoke`. It leaves about 12 GB in
`latcom/runs/smoke/`, which can be deleted.

## 3. The run

Start long steps so they survive a dropped connection, and let the pod stop itself when the step ends:

```bash
mkdir -p latcom/logs && STOP_POD=1 nohup bash latcom/run_paper.sh data > latcom/logs/data.out 2>&1 &
```

On a pod with several cards put `GPUS=<number of cards>` in front, for example `GPUS=4 STOP_POD=1 nohup ...`.

| Step | What it does | Output under `latcom/data/paper/` | Spark speed, measured | Spark, full size | H200, guess |
|---|---|---|--:|--:|--:|
| `candidates` | Both corpora, yes/no kept: 110,385 training and 9,822 held-out questions | `candidates/` | | minutes (CPU) | minutes |
| `filter` | The receiver answers each question alone, then with the evidence; keeps wrong-then-right | `filter/`, `kept/` | 1.58 rows/s | 20 h | 2 to 4 h |
| `rationales` | The writer model writes `Reasoning: ...` for every kept row; splits the rows between the stages | `rationales/`, `qa/` | 0.75 rows/s | 23 h | 3 to 4 h |
| `traj` | The sender's 40 latent steps for the Stage 1 rows and 1,000 held-out rows | `traj/` | 3.7 rows/s | 2.4 h | under 1 h |
| `stage1` | Stage 1 training, 3 epochs, about 1,430 updates | `latcom/runs/stage1_paper/` | 58 s per update | 23 h | 3 to 4 h |
| `check` | Our held-out check of the newest checkpoint: right slots against another question's slots | `latcom/runs/pivot_stage1_paper/` | | under 1 h | minutes |

- `data` = the first four steps, `all` = everything. Every step resumes: after a crash or a stop, run the same
  command again.
- On a pod with two 80 GB cards, start Stage 1 as
  `TRAIN_SET="receiver_device=cuda:1" bash latcom/run_paper.sh stage1`.

With A100 SXM cards ($2.19/h each), guessing one A100 at 4 times the Spark:

| Pod | Data steps | Training | Total | Cost |
|---|--:|--:|--:|--:|
| 2 cards, `GPUS=2` | 5.7 h | 5.8 h | 11.5 h | about $50 |
| 4 cards, `GPUS=4` | 2.9 h | 5.8 h | 8.7 h | about $75 |
| 4 cards for the data steps, then a 2-card pod for training | 2.9 h | 5.8 h | 8.7 h | about $50 |

Extra cards only shorten the data steps. Splitting them was checked on the Spark with two shares: the sender
trajectories match a single run (cosine 0.999), and the filter keeps the same share of questions (56% against
55%), with 8 of 320 individual decisions different because a greedy bf16 answer depends slightly on its batch.
- The Spark speeds come from a mini run of this exact config on 2026-11-28 (`configs/spark_mini.yaml`: 320
  questions, 2 updates, GPU not shared). All of Stage 1 is about 68 GPU-hours on the Spark.
- The H200 column is a guess from spec sheets (6 to 10 times the Spark). Each step prints rows per second and
  an ETA in its first minute; use that number. At $5.29/h the guesses add up to roughly $50 to $70.
- Row counts assume what the mini run saw: 55% of the questions pass the filter (HotpotQA 58%, MuSiQue 43%),
  so about 61,000 kept rows, half of them for Stage 1 (`stage1_frac`).

## 3b. Check the data before training

The `data` step writes a quality report per step under `latcom/data/paper/quality/`. Read it before starting `stage1`:

| File | What to look at |
|---|---|
| `filter_<split>.json` | Share solved alone, share unanswerable even with the evidence, share passed; overall, per corpus and for yes/no. The mini run passed 55% (HotpotQA 58%, MuSiQue 43%) |
| `rationales_<split>.json` | Accepted share; drops by reason (`unsupported`, `empty`, `cut_off`); how many rows the writer called NOT SUPPORTED, how many the whole gold documents rescued, per corpus; length; answer stated; accepted rows that name something absent from the evidence |
| `review_rationales_<split>.md` | Rows to read by hand: 30 accepted, 30 dropped, 30 rescued, 30 with names not in the evidence. Read about 20 of each before training |

## 4. While it runs

```bash
tail -f latcom/logs/paper/stage1.log
```

| In the Stage 1 log | Meaning |
|---|---|
| `task` | The receiver's loss on the target with the right slots. It should fall |
| `anchor`, `slot_norm` (in `eval` lines) | With the paper's raw hand-off the slots start at norm about 135 and the anchor near 13,000, which is almost the whole loss. In the 0.6B toy both fell within 100 updates and `task` got worse before it got better (PAPER_AUDIT.md section 4). If neither has moved after a few hundred updates, stop and decide before spending more hours |
| `gap` in `eval` lines | Held-out loss with another question's slots minus loss with the right slots. Above zero means the slots carry content. This check is ours |
| `lam_con`, `lam_align` | The dynamic loss weights actually used |

TensorBoard: run `python -m latcom.tb_sync --watch 30 &` and
`tensorboard --logdir latcom/logs/tb --bind_all --port 6006`, and expose port 6006 on the pod.

## 5. Afterwards

- Small results (`train.jsonl`, `eval.jsonl`, `config.yaml`, the `pivot_*` folder) are a few MB: copy them back
  with `rsync` over the exposed-TCP SSH, or with `runpodctl send <path>` on the pod and `runpodctl receive <code>`
  at home.
- Checkpoints stay on the volume: 16 GB each, plus 32 GB of optimizer state for the newest one. Stage 1 writes
  about 100 GB (`step0000`, 500, 1000 and the last one).
- A stopped pod still pays for storage: $0.07 per GB per month for a network volume, so about $18 per month for
  250 GB. Terminating the pod keeps the network volume.

## 6. Not built yet

Stage 2 (multi-sender training) and the evaluation on the seven benchmarks with the paper's baselines are not
written yet. Stage 1 and its data are what this runbook covers. The open choices the paper leaves us are the
`[open]` lines of `latcom/configs/paper.yaml`; change them there before starting, not in the code.
