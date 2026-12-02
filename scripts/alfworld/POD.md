# Running the ALFWorld actors on a RunPod pod (Qwen3-4B)

Two actors per setup: the latent actor (the sender's vectors in the slot) and the text actor (the plan's words in the slot). The recipe is the BIRD one (`scripts/bird/README.md`, "Training recipe"), which follows the paper; only the lengths differ. Training runs on the pod; the rollouts run on the Spark afterwards.

`scripts/alfworld/pod.sh` is a thin wrapper: it sets the ALFWorld values and calls the BIRD pod scripts, which were run end to end on 2026-11-30.

## 0. Choose the setup

Every command except `setup` needs `GOAL`:

| `GOAL` | Actor's first turn | Run names |
|---|---|---|
| `visible` | instructions, room, `Your task is to: ...`, slot. The paper's setup | `alfworld-4b-<arm>-s1` |
| `hidden` | instructions, room, slot. The task line is removed, so the message is the only source of the goal | `alfworld-4b-nogoal-<arm>-s1` |

Both read the same message file; only the conversation file differs (`data.json` or `data_nogoal.json`). One setup is two actors. Running both setups doubles the cost.

## 1. What to rent

| Item | Choice | Why |
|---|---|---|
| Volume | network volume at `/workspace`, 200 GB for one setup or 300 GB for both, in a datacenter that shows 4 × A100 SXM | data 16 GB, its cache 16 GB, model 8 GB, environment 5 GB; an actor keeps up to 4 checkpoints of 8.3 GB (33 GB) and needs about 63 GB free while it trains. One setup peaks near 140 GB, both near 205 GB. A run that finds less free space than it needs stops before it starts |
| Pod A (setup) | 1 × A40 or any cheap single GPU, 48+ GB RAM, newest "Runpod PyTorch" template | upload and setup; building the message cache peaks at 40 GiB of RAM (measured on the Spark: 24 GiB of its own, 16 GiB of file cache) |
| Pod B (the run) | 4 × A100 SXM 80 GB with 180+ GB RAM, same template, same volume | 4 training processes. At launch each holds the message set while it is converted (24 GiB) and the model before it moves to the card (8 GiB): about 150 GiB together for a minute, then about 15 GiB each |

`setup` prints the RAM the pod may really use (its own limit, not the machine's).

## 2. Upload (pod A)

From the Spark, in `~/ISAC`:

```bash
P=<port>; H=root@<ip>
rsync -avP -R -e "ssh -p $P" \
  scripts/bird scripts/alfworld interlat/core_training interlat/ds_config.json \
  interlat/data/alfworld/train/full \
  $H:/workspace/ISAC/
```

`interlat/data/alfworld/train/full` is 16 GB: 3,119 games, one plan each (plan 0), 1.67 M state rows. About 17 minutes at the 16 MB/s the BIRD upload had.

## 3. Setup (pod A)

```bash
cd /workspace/ISAC && bash scripts/alfworld/pod.sh setup 2>&1 | tee /workspace/setup.log
```

Builds `/workspace/venv`, downloads Qwen3-4B-Base, prints GPUs, RAM and disk, and builds the message set's cache (a minute on the Spark's disk). Then stop pod A.

## 4. The check (pod B), before any long run

```bash
cd /workspace/ISAC && GOAL=<visible|hidden> PRICE=8.76 bash scripts/alfworld/pod.sh check
```

Three short runs on all 4 cards, then one table. About 15 minutes.

| Run | What | What it answers |
|---|---|---|
| `check-worst` | 3 steps of the latent actor on the 64 longest games only | does the longest batch a run can meet fit on a card |
| `check-latent`, `check-text` | 10 steps of each actor as the run does them | seconds per step, hours and cost for 3,000 steps (validation and saves included), free RAM |

It ends with `RESULT: PASS` or `NOT PASSED`. If `check-worst` does not run, the other two are skipped and the table says why.

**Why a worst case.** Memory grows with a batch's length and with its number of supervised tokens (the expert's turns), because the loss holds scores over the whole vocabulary for both. Ten ordinary steps do not show the top:

| | Tokens (conversation) | Supervised tokens |
|---|---|---|
| Median game | 1,048 | 344 |
| The 64 longest games | 2,400–2,880 | 1,150–1,500 |

`check-worst` fills every batch with these games, so its memory is the run's ceiling. It passes when the largest memory a process had allocated stays under 92% of the card. How often a 3,000-step run really meets such batches:

| Games per card | Batches with two of the 64 | With three |
|---|---|---|
| 2 (the default) | about 10 per run | |
| 4 | about 30 per run | one run in three meets one |

**What to expect (estimate, the check measures it).** The batch's share was measured on the Spark with a 2-layer stand-in model, which has the same vocabulary and lengths; 22 GiB for the full model and its optimizer come from the BIRD pod run, and 2–4 GiB for the full model's layers are computed. A card has 79 GiB.

| Latent actor, games per card | Typical batch | One long game | Two | Three | Four |
|---|---|---|---|---|---|
| 2 (the default) | 35 GiB | 47 | 55 (`check-worst`) | | |
| 4 (`BS=4`) | 48 GiB | 61 | 68 | 76 | 83 (`check-worst`) |

The text actor holds one set of scores and no extra loss terms: about 56 GiB at 4 games per card in its longest batch, about half of that at 2.

**So the wrapper runs 2 games per card.** At 4 the worst-case run would not pass, and a run started anyway would meet the two-game batches about 30 times and, one time in three, a three-game batch within a few GiB of the card; a crash there starts the actor again at step 0.

What 2 per card means on 4 cards: 2 accumulation steps, so the batch is still 16 and an optimizer step still sees 16 games. The one difference from having all 16 in one pass: a game's mismatched message is drawn from the 7 other games of its pass instead of 15. It is one random other game either way.

What the paper says (Section 5): "a global batch size of 16" and "Negative samples for L_sep are constructed using latents from different tasks within the same batch", trained with DeepSpeed in bfloat16. It does not give the number of cards, the batch per card, or whether gradients were accumulated. The released code forces 2 per card and its launch script sets no accumulation, so with that code a batch of 16 is 8 cards × 2 in one pass. That layout is our reading of the code, not a statement in the paper.

- All 16 in one pass, no accumulation (what the released code does on 8 cards): rent 8 cards. Same commands, nothing to set: the scripts put 2 games on each. About the same total cost (twice the price per hour, half the hours). The 8 processes need about 300 GiB of RAM for a minute at launch. Not tested on 8 cards; the check is its first run.
- 4 per card anyway: put `BS=4` in front of the check and of the run in step 5. Use the same `BS` for both.
- If the check does not pass at 2: `BS=1` in front of both (4 accumulation steps).

The hours in the table come from a few steps whose batches differ in length: read them as ±25%. From the BIRD run's speed and the ALFWorld lengths, expect about 5 to 6 seconds per step for the latent actor and about 4 for the text actor: roughly 8 hours and $75 for one setup.

## 5. The run

```bash
cd /workspace/ISAC && GOAL=<visible|hidden> STOP_POD=1 setsid nohup bash scripts/alfworld/pod.sh all > /workspace/pod_all.log 2>&1 &
head -3 /workspace/pod_all.log
```

Latent actor, then text actor, 3,000 steps each (about 16 passes over the 2,964 training games; 155 games are the validation split). Validation every 250 steps, a checkpoint every 250. Rerunning skips finished stages.

`STOP_POD=1` stops the pod at the end and when a stage fails. The first line of `pod_all.log` says whether the stop is armed (`STOP_POD: pod <id> is stopped when this script ends`) or not (`WARNING: ... THIS POD WILL NOT STOP BY ITSELF`). Read it before you leave.

There is nothing to resume from: the checkpoints hold the weights only. A stage that fails starts again at step 0 on the next launch; the failed attempt's folder is moved to `interlat/runs/<run>.old-<time>` and its log to `train_<run>.log.failed-<time>`. Delete them when they are not needed; they count against the volume.

Which checkpoints stay: the one with the lowest validation loss, plus steps 1,000, 2,000 and 3,000 (`KEEP_STEPS`). The validation loss is the loss on expert games; whether a checkpoint plays well is decided by rollouts, and at 0.5B the best-playing checkpoint was an early one. Keeping four lets the rollouts choose.

## 6. Watching it

```bash
tail -f /workspace/pod_all.log
grep -E "\[loss terms\]|'eval_loss'" interlat/logs/alfworld/train_alfworld-4b*-latent-s1.log | tail
source /workspace/venv/bin/activate && tensorboard --logdir interlat/runs --port 6006
```

The separation term starts near 0.69. In the paper it stays there until about step 2,200 and then drops; in our 0.5B runs it never moved.

## 7. Getting the checkpoints to the Spark

On the Spark, in `~/ISAC`, while the pod trains:

```bash
GOAL=<visible|hidden> setsid nohup bash scripts/alfworld/pod.sh fetch <ip> <port> <pod_id> > interlat/logs/alfworld/pod_fetch.log 2>&1 &
```

It pulls each actor when it has finished, up to 33 GB per actor, 20 to 35 minutes each at the speeds the BIRD run had. With `STOP_POD=1` on the pod, the pod stops the moment the text actor is done, so the latent actor arrives during the run and the text actor does not: the fetch gives up after about 25 minutes without an answer and says what is missing. Nothing is lost, it is on the volume. Start pod A on the volume again and run the same command with its ip, port and id (add `STOP=1` to stop pod A at the end).

The other way is no `STOP_POD` on the pod and `STOP=1` on the fetch: the fetch stops the pod after the last download. It keeps the 4 cards rented for that download, about $4.

## 8. Rollouts

Built on 2026-12-02: `scripts/alfworld/README.md`, section "Rollouts: games won", has the commands for the Spark and for a rented pod (`pod_rollout.sh`).

## What differs from the BIRD run

| Item | BIRD | ALFWorld | Why |
|---|---|---|---|
| Slot (`--prepended_length`) | 512 | 1,024 | the longest plan 0 is 857 tokens |
| Conversation length (`--model_max_length`) | 448 | 2,880 | our earlier ALFWorld runs' value; 11 of 3,119 games are longer and lose their last turns |
| Padding | every example padded to the length | each batch cut to its longest game (`TRIM=1`, `ISAC_TRIM_PAD` in `core_training/data_processor.py`) | the median game is 1,048 tokens. On the Spark test the losses agree to 4 digits and a step takes 43% less time. `TRIM=0` turns it off |
| Games per card on 4 cards | 4, no accumulation | 2, with 2 accumulation steps (`BS`) | the latent actor's longest batches do not fit a card at 4 (step 4) |
| Print of every parameter's statistics every 50 steps | on (the released code) | off (`NO_DUMP=1`, `ISAC_NO_PARAM_DUMP` in `core_training/callbacks.py`) | with Qwen3-4B each print stops training for about a minute. In the BIRD run the 60 prints were 38% of the latent actor's 2.4 hours and 54% of the text actor's. It only prints; `NO_DUMP=` brings it back |
| Check | 10 steps of each actor | the same, after 3 steps on the 64 longest games | BIRD pads every example to one length, so any batch is the longest; ALFWorld batches differ |
| Checkpoints | every 500, best by validation only | every 250, best by validation plus 1,000 / 2,000 / 3,000 | see step 5 |
| Scoring | on the Spark, built | on the Spark or a pod, built 2026-12-02 | step 8 |
