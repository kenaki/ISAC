# BIRD sender collection (switch gate, Qwen3-4B)

The sender (Qwen3-4B, frozen, thinking off) sees the schema, the evidence hint and the question, and writes a short note for an actor that sees only the question. For every note we keep the text, the generated token ids and the sender's hidden states over the note. The text actor trains on the words, the latent actor on the states, and both on the same gold SQL.

## Files

| File | What |
|---|---|
| `common.py` | schema text, sender prompts (v1 pilot, v2 current), SQL execution, note flags, the state pass (`prompt_cache`, `question_states`) |
| `prep.py` | stage 1: `questions.jsonl` (one row per question, with its prompt) and `config.json` |
| `notes_vllm.py` | stage 2: k notes per question with vLLM, resampling notes that contain SQL, start thinking or hit the cap |
| `states_hf.py` | stage 3, after all notes: hidden states by teacher forcing in HF, sharded |
| `gold_check.py` | runs every gold query once (CPU), alongside stage 2 |
| `run_collect.sh` | runs the stages in order; rerunning resumes |
| `export_train.py` | stage 4: the trainer's inputs (`data.json`, `hidden/data.parquet`) from a finished collection |
| `eval_actor.py` | scores a trained actor on BIRD: one row per question × note × arm (`latent`, `wrong`, `text`, `none`); these rows are the gate's labels |
| `smoke_train.sh`, `log_to_tb.py`, `bin_to_hf.py` | short training test on the Spark; trainer log → TensorBoard; rebuild a checkpoint whose save was cut short |
| `pod_setup.sh`, `pod_check.sh`, `pod_train.sh`, `pod_all.sh`, `pod_score.sh`, `POD.md` | the multi-GPU run on a rented pod: setup, the check before the long run, one actor, the whole sequence, scoring; runbook in `POD.md` |
| `gate_features.py` | the switch gate's inputs, one row per question × note (scalars to `results/bird-4b-gate/features_<set>.csv`, vectors to `interlat/data/bird/gate/features_<set>.npz`) |
| `decode_notes.py` | the decode check: each latent message turned back into tokens with the sender's output head; the `decoded` arm of `eval_actor.py` reads them as words |
| `note_labels.py`, `label_breakdown.py` | content labels per question (from the gold SQL) and per note (from the note text) → `results/bird-4b-gate/note_labels_val.csv`; latent vs text by label and leave-one-database-out label gates (2026-12-03) |
| `pod_fetch.sh` | Spark side of a pod run: pulls each finished run, verifies it, optionally stops the pod |
| `prune_ckpts.py`, `best_step.py` | keep only a run's best checkpoint while it trains; name the best saved checkpoint |
| `pilot.py`, `bench_hf.py`, `bench_vllm.py`, `check_precision.py` | the 2026-11-30 pilot and measurements (pilot and benches use prompt v1) |

## Running

From the ISAC root on the Spark host:

```bash
setsid nohup bash scripts/bird/run_collect.sh full > interlat/logs/bird/collect_full.log 2>&1 &
```

Small test: `bash scripts/bird/run_collect.sh test32 --splits dev train --limit 16`. Stage 2 runs in NVIDIA's `nvcr.io/nvidia/vllm:26.11-py3` container; the other stages run in `interlat`. To resume after a crash, run the same command again: finished note parts and state shards are skipped.

## Output: `interlat/data/bird/collect/<run>/`

| Path | Content |
|---|---|
| `config.json` | model, prompt version and full template, sampling, seed, state dtype, prompt-length stats |
| `questions.jsonl` | qid (`dev-<question_id>`, `train-<index>`), split, db_id, db_path, difficulty (dev only), question, evidence, gold_sql, prompt, prompt_tokens |
| `gold.jsonl` | qid, ok, error, n_rows, result_hash, seconds |
| `notes/part_NNNN.jsonl` | id (`<qid>-n<j>`), qid, j, token_ids, text, n_tokens, finish, flags (has_sql, has_think, mentions_hint, capped), attempts |
| `states/shard_NNNNN.safetensors` | `note_states` [rows, 2560], `note_entropy` [rows], `h1_layers` [Q, 37, 2560], `h1_entropy` [Q] |
| `states/shard_NNNNN.json` | questions in order; per note id → start, len in `note_states` |

Row j of a note is the last-layer state with note token j as input, i.e. the state that predicts token j+1. These are the rows Interlat's collector saves; the closing `<|im_end|>` is not included. `h1_layers[:, -1]` is h_1, the state at the last prompt position, which Interlat drops; we keep it as the gate's input. The splits (actor-train / gate-train / test) are not fixed here; they are chosen afterwards from `db_id`.

## Choices and why

| Choice | Value | Why |
|---|---|---|
| Notes per question | 4, T 0.7, top-p 0.9, ≤ 320 tokens | Interlat's collector sampling; a gate that decides before the note exists needs labels averaged over notes |
| Prompt | v2 | v1 notes said "use the hint", which the actor never sees; v2 asks for the hint's content |
| Thinking | off | matches the paper's instruct senders; think tokens would blur what the message is |
| State precision | fp32 compute and storage, TF32 off | the authors' collector default. Measured on 8 pilot notes vs fp32: bf16 compute has relative error 1.9% (p99 4.5%, min cosine 0.969), 12× the 0.17% of rounding fp32 to bf16 |
| State pass | instruction + schema prefix cached once per database; the rest of the prompt in 2,048-token chunks; the 4 notes on the repeated cache | the shared prefix is 98% of prompt tokens. On the 32 test questions it matches a plain fp32 forward to 1e-5 (mean 4e-6) and runs 3× faster. Chunks are needed because fp32 attention falls back to a kernel that builds the full score matrix: 57 GiB for the 21.8k-token `works_cycles` prompt |

## Data

BIRD dev (1,534 questions, 11 databases) and train (9,428, 69 databases) in `interlat/data/bird/raw/` (train databases 31 GB). Train has no question ids or difficulty labels. Prompts: median 1,772 tokens; 474 `works_cycles` questions have a 21.8k-token schema; everything else is under 8k.

## Measured speed on the Spark (32 dev questions × 4 notes)

| Step | Speed |
|---|---|
| Notes, HF generate (16 sequences/batch) | 31 tok/s, 17.7 s per question |
| Notes, vLLM 0.33 | 743–918 tok/s, 0.6–0.7 s per question |
| States, plain forward of 4 × 2,450 tokens | bf16 2.2 s, fp32 14.7 s per question |
| States, fp32 with prompt sharing (32 test questions) | 3 min; with the database prefix cache 1 min (while vLLM ran) |
| Longest prompt (21.8k tokens), fp32, 4 notes | 40 s, 43 GiB peak |

## Training recipe (decided 2026-11-30)

Where the paper is explicit we follow it; where the paper and the released code disagree, the choice is listed.

| Item | Setting | Source |
|---|---|---|
| Message rows | h_1 … h_L: `h1_layers[:, -1]` followed by note rows 0 … L−2 (drops the row that predicts `<|im_end|>`) | paper §3: h_ℓ is the state "immediately before predicting" token ℓ. The released collector drops h_1 |
| Curriculum | `--mix_order paper`: r uniform over {0, 0.1, …, 1.0}, note-token embeddings first, latent states after | paper §3.2. Released code: latents first, 0.1–0.9 only |
| Negatives | random other example in the global batch, never the example itself | paper §5 ("different tasks within the same batch"); fixed in `cross_gpu_negatives` |
| Loss code | released (`--sep_mode js`, released weights) | the paper's Fig. 3 plots this form (plateau at 0.69) |
| Optimizer | AdamW 1e-5, global batch 16, 3% linear warmup, bf16, DeepSpeed | paper §5 |
| Length | about 3,000 steps (~6 epochs), best checkpoint on a 5% validation split | paper selects on a 5% split; its Fig. 3 shows the separation loss flat until ~2.2k steps |
| Actor prompt | the released template line, unchanged | released code |
| Text actor | same notes, `--baseline_mode cot`, one seed (a second seed, the same-channel control, was dropped on 2026-11-30 to save cost) | our baseline |

Not yet confirmed: gate cross-fitted on dev by database (actors train on all usable train questions); dropping the 353 train questions whose gold query fails and the 283 whose gold returns no rows; one note per training question (j = 0, or the first unflagged note).

## Training files and the Spark smoke test (2026-11-30)

`export_train.py` writes the trainer's inputs: `data.json` (question → gold SQL) and `hidden/data.parquet` (note text + message rows). `interlat/data/bird/train/full`: 8,790 train questions, 1.21 M rows, 11 GB (dropped: 353 gold queries that fail, 283 that return no rows, 2 questions whose notes were all flagged). `smoke_train.sh latent|text` runs a short test on the Spark; `log_to_tb.py` turns a trainer log into TensorBoard scalars.

Qwen3-4B-Base on the Spark, one GPU, batch 2 × 8 accumulation, 1,024-question set:

| | Latent actor (`--mix_order paper`) | Text actor (`--baseline_mode cot`) |
|---|---|---|
| Train loss over 50 steps | 2.70 → 0.99 | 1.68 → 0.61 |
| Validation loss (51 questions) | 0.988 | 0.598 |
| Seconds per step (16 examples), padding 448 | 25.4 | 19 |
| Peak GPU memory | below the 97.6 GiB cap (not printed) | 91.3 GiB |

What the test taught us:
- **Cap the memory.** Without `ISAC_CUDA_MEM_FRACTION` the allocator took all of the Spark's RAM (300 MiB left).
- **Save weights only** (`--save_only_model True`). The trainer always writes a checkpoint at the end; a full DeepSpeed checkpoint copies the optimizer state to CPU memory, and the Spark ran out of memory and killed the run.
- **Set `--model_max_length` just above the longest example.** Every example is padded to it. Train conversations are at most 379 tokens (median 142; dev up to 646). 448 instead of 1,024 took the latent actor from 42.5 to 25.4 s per step with the same losses.
- **A checkpoint is 26 GB**, three copies of the weights (`pytorch_model.bin`, `hidden_mha_state.pt`, safetensors).
- **Each training process needs about 30 GiB of RAM** while it loads the full message set (18 GiB afterwards), so 8 processes need about 240 GiB.
- The released trainer forces 2 examples per GPU, so the paper's global batch of 16 is 8 GPUs with no accumulation. `ISAC_PER_DEVICE_BATCH` (set by `pod_train.sh` as `BS`) changes it: 4 GPUs × 4 examples gives the same batch in one pass. Checked on a 2-layer stand-in model (`interlat/runs/_tiny/qwen3-2560-2layer`), since the Spark cannot hold the full model at 4 examples.

## Switch gate features (2026-12-01)

`gate_features.py` writes what the gate may look at. All of it is known at the sender before anything is sent; nothing uses the gold SQL or an actor's output. Built for dev (1,534 questions, 6,136 notes) and for the 439 validation questions (held out from training, same databases).

| When | Feature | What |
|---|---|---|
| before the note | `prompt_tokens`, `question_words`, `hint_chars`, `n_tables`, `n_columns` | size of the question, the hint and the schema |
| before the note | `h1_entropy` | the sender's uncertainty about its first word (the proposal's entropy gate) |
| before the note | `h1_layers` [37 × 2560] | the sender's state at the last prompt token, every layer |
| after the note | `note_tokens` | note length |
| after the note | `ent_mean`, `ent_max`, `ent_std`, `ent_first8`, `ent_frac_gt1` | the sender's uncertainty along the note |
| after the note | `note_mean`, `note_last` [2560] | pooled and final state of the note |
| after the note | `state_norm`, `mentions_hint`, `attempts` | note statistics and flags |

The labels come from `eval_actor.py`'s rows (was the SQL right, per question × note × arm) and are joined on `qid` and `j`.

## Full run `full` (2026-11-30)

10,962 questions × 4 notes = 43,848 notes; 5.95 M note rows; 61 GB. Notes took 3 h 08 min, 82 min of it for the 474 `works_cycles` questions; states took 3 h 23 min. Still flagged after resampling: 54 notes with SQL, 53 capped (48 of them `works_cycles`), 0 with thinking; 4,471 (10%) mention "the hint". Gold check: 354 queries fail, 283 return no rows. Recomputing 4 questions without the prefix cache (including a database switch and a `works_cycles` prompt) matched the stored states to 1.4e-5 relative or better.

## Decode check (2026-12-01)

Does the latent arm lose to text because the vectors lose the note, or because the actor reads them badly? `decode_notes.py` takes the most likely token of every message row under the sender's output head; `eval_actor.py --arms decoded --decoded_file ...` gives those tokens to an actor as words.

| | val (439 questions) | dev (1,534) |
|---|---|---|
| Note tokens given back by the head | 97.2% | 97.2% |
| Schema names in the note that survive | 98.9% | 98.7% |

| Val accuracy | vectors (`latent`) | decoded words | real note (`text`) | no message |
|---|---|---|---|---|
| Latent actor, checkpoint 2000 | 40.5 | 60.5 | 62.3 | 16.2 |
| Text actor, checkpoint 1000 | n/a | 57.9 | 60.7 | 2.0 |

The vectors hold the note: decoding costs 2–3 points (paired, ± 0.6), while the same actor loses 20 ± 1.8 reading the vectors directly. The loss is in the actor's reading of the vectors. The decoded arm was not run on dev. Summaries: `results/bird-4b-gate/decode_<set>.json`; decoded notes: `interlat/data/bird/gate/decoded_<set>.jsonl`.
