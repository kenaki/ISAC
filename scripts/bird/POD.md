# Running the BIRD actors on a RunPod pod

Three actors (latent, text seed 1, text seed 2) with the recipe in `README.md`. Only training runs on the pod; scoring on BIRD dev is done on the Spark afterwards (section 7). Everything below was dry-run on the Spark on 2026-11-30 except the parts marked **not yet tested**.

## 1. What to rent

| Item | Choice | Why |
|---|---|---|
| Cloud | RunPod Secure Cloud | network volumes need it |
| Volume | 350 GB network volume, mounted at `/workspace` | upload 11 GB, its cache 12 GB, model 8 GB, three actors at about 70 GB each after pruning (107 GB while one trains) |
| Pod A (setup) | any single cheap GPU, "Runpod PyTorch" template | upload and setup at a few cents an hour |
| Pod B (the run) | **8 × A40 48 GB** (or 8 × RTX A6000), at least 384 GB RAM, same template, same volume | the trainer forces 2 examples per GPU, so 8 GPUs give the paper's global batch of 16 with no accumulation |

One process on one GPU needs 91 GiB (measured on the Spark), so a single 48 GB card cannot train. With 8 processes the optimizer state is split 8 ways; the estimate is about 30 GB per GPU. **Not yet tested**: step 4 measures it.

## 2. Upload (pod A)

From the Spark, in `~/ISAC`, with the host and port from RunPod's "SSH over exposed TCP" line:

```bash
P=<port>; H=root@<ip>
rsync -avP -R -e "ssh -p $P" \
  scripts/bird interlat/core_training interlat/ds_config.json \
  interlat/data/bird/train/full \
  $H:/workspace/ISAC/
```

| Piece | Size | Used for |
|---|---|---|
| `data/bird/train/full` | 11 GB | training (8,790 questions, one note each) |
| code | 2 MB | |

To score on the pod as well (`SCORE=1`), also upload the collection's `questions.jsonl`, `gold.jsonl`, `config.json`, `notes/`, state shards 0–11 (8.1 GB) and `interlat/data/bird/raw/dev_20240627/dev_databases` (1.4 GB).

## 3. Setup (pod A)

```bash
cd /workspace/ISAC && bash scripts/bird/pod_setup.sh
```

It builds `/workspace/venv`, downloads Qwen3-4B-Base to `/workspace/hf`, prints GPUs, RAM and disk, and builds the message set's cache. Then stop pod A.

## 4. Five-step check (pod B), before any long run

```bash
cd /workspace/ISAC && STEPS=5 RUN=check-latent bash scripts/bird/pod_train.sh latent
tail -3 interlat/logs/bird/train_check-latent_mem.log        # MiB per GPU, RAM
grep -oE "[0-9]+/5 \[[^]]*\]" interlat/logs/bird/train_check-latent.log | tail -1
```

This is the first run on more than one GPU. It checks three things the Spark could not:

| Check | Pass | If it fails |
|---|---|---|
| GPU memory per card | under about 44 GB of 48 | rent 80 GB cards, or ask for a ZeRO-3 config |
| RAM | does not run out while the 8 processes load the messages | a pod with more RAM |
| Seconds per step | 3,000 × that fits the budget (the guess is 4–5 s) | fewer steps or faster cards |

Also look for `[loss terms]` and `[mix ratios]` lines and no Traceback. Delete `interlat/runs/check-latent` afterwards.

## 5. The run

```bash
cd /workspace/ISAC && STOP_POD=1 setsid nohup bash scripts/bird/pod_all.sh > /workspace/pod_all.log 2>&1 &
```

| Stage | Output | Estimate |
|---|---|---|
| `pod_train.sh latent 1` | `interlat/runs/bird-4b-latent-s1` | 3.5 h |
| `pod_train.sh text 1`, `text 2` | `bird-4b-text-s1`, `-s2` | 2.8 h each |
| names each run's best checkpoint | end of `/workspace/pod_all.log` | — |

Estimates assume one A40 is as fast per example as the Spark's GPU (25.4 s per 16 examples for the latent actor, 19 s for text); step 4 replaces them with a measurement. At $3.50–4.70 per hour for 8 × A40 the three actors are about 9 hours, $32–45. `STOP_POD=1` stops the pod at the end and when a stage fails. Rerunning `pod_all.sh` skips finished stages.

Each actor trains 3,000 steps, is validated every 250 on a 5% split and saved every 500; the best checkpoint is the saved one with the lowest validation loss.

## 6. Watching it

```bash
tail -f /workspace/pod_all.log
grep -E "\[loss terms\]|'eval_loss'" interlat/logs/bird/train_bird-4b-latent-s1.log | tail
tensorboard --logdir interlat/runs --port 6006        # open through the pod's HTTP port or ssh -L
```

What a healthy latent run looks like, from the Spark's first 50 steps: loss 2.70 → 0.99, cross-entropy 1.81 → 0.66, alignment 0.40 → 0.06, separation near 0.69. In the paper's run the separation loss stays near 0.69 until about step 2,200 and then drops; if it never moves, the actor is not using the vectors. The test for that is in the scores: `latent` must beat `wrong` (another question's vectors).

## 7. Scoring on the Spark

Pod B stopped itself. Start pod A again on the volume (cheap) and pull each run's best checkpoint, 9 GB each, plus the small logs. From the Spark, in `~/ISAC`:

```bash
P=<port>; H=root@<ip>
for r in bird-4b-latent-s1:<step> bird-4b-text-s1:<step> bird-4b-text-s2:<step>; do
  rsync -avP -e "ssh -p $P" --mkpath $H:/workspace/ISAC/interlat/runs/${r%%:*}/checkpoint-${r##*:}/ \
    interlat/runs/${r%%:*}/checkpoint-${r##*:}/
done
rsync -avP -e "ssh -p $P" $H:/workspace/ISAC/interlat/logs/bird/ interlat/logs/bird/
rsync -avP -e "ssh -p $P" $H:/workspace/pod_all.log interlat/logs/bird/
```

Then score, one actor after the other (the Spark has one GPU):

```bash
docker exec interlat bash -c "cd /work/ISAC && bash scripts/bird/pod_score.sh bird-4b-latent-s1 <step> latent,wrong,text,none"
docker exec interlat bash -c "cd /work/ISAC && bash scripts/bird/pod_score.sh bird-4b-text-s1 <step> text,none"
docker exec interlat bash -c "cd /work/ISAC && bash scripts/bird/pod_score.sh bird-4b-text-s2 <step> text,none"
```

That is 35,282 generations (1,534 dev questions × 4 notes × the arms; `none` once per question). At the 1.2 generations per second measured on the Spark it is about 8 hours in total; rerunning a command resumes. Results: `interlat/results_bird/<run>-<step>/rows.jsonl` and `summary.json`.

Delete the volume when nothing on it is needed: it bills by the month.

## Things the smoke test taught us (already in the scripts)

- Weights-only checkpoints (`--save_only_model True`): a full DeepSpeed checkpoint also dumps about 50 GB of optimizer state.
- `--model_max_length 448`: every example is padded to this; the longest training example is 370 tokens.
- A checkpoint is loaded with `tie_word_embeddings=False`: training unties the input word table from the output head, and loading the default way would overwrite one with the other.
- Generation stops at the closing ``` of the SQL block; a short-trained actor does not reliably emit the end-of-turn token.
