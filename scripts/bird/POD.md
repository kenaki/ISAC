# Running the BIRD actors on a RunPod pod

Two actors, the latent actor and the text actor, with the recipe in `README.md`. Only training runs on the pod; scoring on BIRD dev is done on the Spark afterwards (section 7). Everything below was dry-run on the Spark on 2026-11-30 except the parts marked **not yet tested**.

## 1. What to rent

| Item | Choice | Why |
|---|---|---|
| Cloud | RunPod Secure Cloud | network volumes need it |
| Volume | 120 GB network volume, mounted at `/workspace`, **created in a datacenter that shows 4 × A100 SXM available** | a volume is tied to its datacenter, and both pods must be deployed there. Space: data 11 GB, its cache 12 GB, model 8 GB, environment 5 GB; a run keeps only its best checkpoint (9 GB) and needs about 45 GB while it trains |
| Pod A (setup) | 1 × A40 (or any single GPU with 40+ GB RAM), newest "Runpod PyTorch" template, the volume attached | upload and setup at about $0.60 an hour; setup needs 30 GiB of RAM once |
| Pod B (the run) | **4 × A100 SXM 80 GB**, same template, same volume | 4 cards × 4 examples = the paper's global batch of 16 in one pass, so each example draws its mismatched message from the 15 others; fast links between the cards; 468 GB RAM |

Memory per card, calculated from the Spark's measured single-GPU peak (91.3 GiB = 82.9 GiB of model and optimizer state + 8.4 GiB of working memory at 2 examples): with 4 processes the state is 27–33 GiB per card, and at 4 examples the working memory about doubles, so the text actor needs about 44–50 GiB and the latent actor at most 56–63 GiB of the card's 80. **Not yet tested**: step 4 measures it.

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

It builds `/workspace/venv`, downloads Qwen3-4B-Base to `/workspace/hf`, prints GPUs, RAM and disk, and builds the message set's cache (about 10 minutes). Then stop pod A.

## 4. The check (pod B), before any long run

```bash
cd /workspace/ISAC && PRICE=8.76 bash scripts/bird/pod_check.sh
```

It trains each actor for 10 real steps on all 4 cards (about 10 minutes, $1.50), then prints one table: whether each ran, the peak memory of every card, the lowest free RAM, seconds per step, and what 3,000 steps will take and cost. It ends with `RESULT: PASS` or `NOT PASSED`, and removes its two test runs.

This is the first run on more than one GPU. What it settles, which the Spark could not:

| Check | Pass | If it fails |
|---|---|---|
| GPU memory per card | every card's peak under 92% of its memory | `BS=2 PRICE=8.76 bash scripts/bird/pod_check.sh`: 2 examples per card with 2 accumulation steps (same global batch of 16, 7 mismatched candidates per example, not 15). If that passes, put `BS=2` in front of the command in step 5 |
| RAM | more than 8 GB free at the lowest point | a pod with more RAM |
| Seconds per step | the projected hours and cost are acceptable | stop here; nothing but the check has been spent |

## 5. The run

```bash
cd /workspace/ISAC && STOP_POD=1 setsid nohup bash scripts/bird/pod_all.sh > /workspace/pod_all.log 2>&1 &
```

| Stage | Output | Estimate |
|---|---|---|
| `pod_train.sh latent 1` | `interlat/runs/bird-4b-latent-s1` | 2.4–3.4 h |
| `pod_train.sh text 1` | `interlat/runs/bird-4b-text-s1` | 2.0–2.8 h |
| names each run's best checkpoint | end of `/workspace/pod_all.log` | — |

Estimates: each A100 handles 4 examples per step, which took the Spark's GPU 6.0 s (latent) or 4.6 s (text); an A100 is taken as 2–3 times that speed, plus up to half a second per step for the cards to exchange gradients and half an hour per actor for start-up, validation and saves. Step 4 replaces all of this with a measurement. At $8.76 per hour for 4 × A100 SXM (2026-11-30) the two actors are 4.5–6 hours, about $39–54. `STOP_POD=1` stops the pod at the end and when a stage fails. Rerunning `pod_all.sh` skips finished stages.

Each actor trains 3,000 steps, is validated every 250 on a 5% split and saved every 500. While it trains, `prune_ckpts.py` keeps only the saved checkpoint with the lowest validation loss so far, in one 9 GB copy (`KEEP_ALL=1` keeps everything, 18 GB per checkpoint). A second text seed, the control for how much two actors differ by seed alone, was dropped to save cost; `bash scripts/bird/pod_train.sh text 2` adds it later.

## 6. Watching it

```bash
tail -f /workspace/pod_all.log
grep -E "\[loss terms\]|'eval_loss'" interlat/logs/bird/train_bird-4b-latent-s1.log | tail
tensorboard --logdir interlat/runs --port 6006        # open through the pod's HTTP port or ssh -L
```

What a healthy latent run looks like, from the Spark's first 50 steps: loss 2.70 → 0.99, cross-entropy 1.81 → 0.66, alignment 0.40 → 0.06, separation near 0.69. In the paper's run the separation loss stays near 0.69 until about step 2,200 and then drops; if it never moves, the actor is not using the vectors. The test for that is in the scores: `latent` must beat `wrong` (another question's vectors).

## 7. Scoring on the Spark

Pod B stopped itself. Start pod A again on the volume (cheap) and pull each run's one remaining checkpoint, 9 GB each, plus the small logs. The step number is at the end of `/workspace/pod_all.log`. From the Spark, in `~/ISAC`:

```bash
P=<port>; H=root@<ip>
for r in bird-4b-latent-s1:<step> bird-4b-text-s1:<step>; do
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
```

That is 27,612 generations (1,534 dev questions × 4 notes × the arms; `none` once per question). At the 1.2 generations per second measured on the Spark it is about 6.5 hours in total; rerunning a command resumes. Results: `interlat/results_bird/<run>-<step>/rows.jsonl` and `summary.json`.

Delete the volume when nothing on it is needed: it bills by the month.

## Things the smoke test taught us (already in the scripts)

- Weights-only checkpoints (`--save_only_model True`): a full DeepSpeed checkpoint also dumps about 50 GB of optimizer state.
- `--model_max_length 448`: every example is padded to this; the longest training example is 370 tokens.
- A checkpoint is loaded with `tie_word_embeddings=False`: training unties the input word table from the output head, and loading the default way would overwrite one with the other.
- Generation stops at the closing ``` of the SQL block; a short-trained actor does not reliably emit the end-of-turn token.
