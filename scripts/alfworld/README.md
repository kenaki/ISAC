# ALFWorld sender collection (switch gate, Qwen3-4B)

The sender (Qwen3-4B, frozen, thinking off) sees the room description and the task and writes a plan, with the released collector's prompt word for word. For every plan we keep the text, the token ids and the sender's states over the plan, in the same layout as the BIRD collection (`scripts/bird/README.md`, "Output").

The collection does not depend on whether the actor will see the task line. `room` and `goal` are stored apart in `questions.jsonl`, so the actor's side can drop the goal later (the hidden-goal setup, where the message is the only source of the goal).

## Files

| File | What |
|---|---|
| `prep.py` | stage 1: `questions.jsonl` (one row per game, with its prompt) and `config.json` |
| `run_collect.sh` | runs the stages in order; rerunning resumes. Stages 2 and 3 are `scripts/bird/notes_vllm.py` and `states_hf.py`, unchanged |
| `export_train.py` | stage 4: the trainer's inputs from a finished collection: `data.json` (actor sees the task line), `data_nogoal.json` (task line removed), `hidden/data.parquet` (plan text + message rows, shared by both) |
| `pod.sh`, `POD.md` | the 4-GPU training run on a rented pod: a wrapper that sets the ALFWorld values and calls the BIRD pod scripts; runbook in `POD.md` |
| `export_rollout.py` | stage 5: the seen and unseen games' messages (plan 0: words and vectors) in the format the rollout loader reads |
| `rollout.sh`, `rollout_summary.py` | play the test games with a trained actor (one checkpoint, one set, one arm per call) and count the games won |
| `oracle_gate.py`, `seed_splithalf.py` | what a gate could reach: label table and oracles from one greedy play per channel; does the per-game preference repeat over 4 sampled seeds |
| `gate_features.py`, `gate_labels.py`, `gate_train.py` | the learned switch gate (2026-12-03): the clue table (sender-side inputs per game × plan), the answer table (wins per play and channel), and cross-fitted logistic gates with their baselines and checks |
| `check_rollout_prompt.py` | checks, without a GPU, that the rollout gives the actor the token sequence it was trained on |
| `blind_games.py`, `blind_run.sh` | the 790 games no actor trained on and nobody had played: the frozen list and their game folders, then collection, export, prompt check and rollouts (section "The 790 blind games") |
| `check_rule.py`, `gate_check.py` | the check gate: latent first, text when the latent actor's first thought names something that is not in the task's world. The rule is frozen in `check_rule.py`; `gate_check.py` scores it from rollouts on disk |
| `gate_embed.py` | the embed-and-classify gate: two binary success heads on an embedding of the sender's input, cross-fitted by task folder, with its baselines |
| `gate_embed_control.py` | two looks at the blind games that were not in the plan: the plan-state arm against its shuffled copy, and the object-readback form of the check |
| `sentence_emb.py` | all-mpnet-base-v2 on the task texts, the input of `gate_embed.py`'s sentence-encoder arm |
| `gate_bias_variance.py` | bias and variance of the learned gates and of the two actors on the 134 unseen games, from the answers on disk (no new rollouts) |
| `readback_verifier.py`, `readback_test.py`, `readback_run.sh` | the readback verifier gate: goal-vs-first-thought check built without any game outcome, then frozen and tested on plan-1 messages (section "Readback verifier on fresh messages") |
| `repair_test.py`, `repair_run.sh` | the repair-and-retry test on the games the verifier flagged: goal shown, plan-2 retry, and matched control games |
| `entropy_profiles.py`, `entropy_viz.py` | the sender's per-word entropy over each plan, and the figures in `results/alfworld-4b-gate/entropy_viz/` |
| `../demo/` | a live web page that plays one game with both actors side by side (`scripts/demo/README.md`) |
| `rollout_cfg/` | the rollout's task config and the instruction text of the training file |

## Running

From the ISAC root on the Spark host:

```bash
setsid nohup bash scripts/alfworld/run_collect.sh full > interlat/logs/alfworld/collect_full.log 2>&1 &
```

Small test: `bash scripts/alfworld/run_collect.sh test24 --limit 8` (8 games per set). Output: `interlat/data/alfworld/collect/<run>/`.

## Games

| Set | Games | Source |
|---|---|---|
| `train` | 3,119 (945 distinct goals) | `interlat/datasets/alfworld_dataset.json`, the ETO expert games; task = `conversations[2]` |
| `seen` | 140 | rollout test games in rooms seen in training |
| `unseen` | 134 | rollout test games in new rooms |

## Choices and why

| Choice | Value | Why |
|---|---|---|
| Prompt | the released `ALFWORLD_TEMPLATE`, with its line breaks and indentation | stay with the paper's collector |
| Sender | Qwen3-4B, thinking off | the same sender as BIRD; think tokens would blur what the message is |
| Sampling | T 0.7, top-p 0.9, top-k 50 | released collector defaults |
| Plans per game | 4 | as on BIRD; the released collector writes one. Training can use plan 0; the gate's labels average over plans |
| Token cap | 1,024, capped plans resampled up to twice | the actor's slot in our ALFWorld runs. The released default is 5,000, which gave 4.8% runaway plans at 0.5B |
| Task text | one line break before `Your task is to:` in every set (`--task_newlines single`) | the training file has a blank line there and the test games do not; this gives the sender one format. `task_raw` keeps the original |
| States | fp32, h_1 kept (`h1_layers`) | as on BIRD |

## Full run (2026-12-01, `interlat/data/alfworld/collect/full`, 71 GB)

Took 3 h 55 min on the Spark: plans 77 min, states 156 min.

| Check | Result |
|---|---|
| Plans | 13,572 = 3,393 games × 4; all finished on their own at the first attempt (none capped, none thinking, none empty); no two plans of a game are the same |
| Length | 258–949 tokens, median 534, 95% under 692; the same in the three sets (medians 533 / 544 / 551) |
| Goal | every plan names every object of its goal (counting "side table" for `sidetable`); 74.6% quote the goal sentence word for word |
| State files | 27 shards, 7,282,364 rows = the plan token count; every plan indexed once, in game order, with its own length; no NaN or zero rows |
| Recomputed | 80 plans of 20 games against a plain fp32 forward pass: largest relative error 2.3e-4, lowest cosine 0.999999; h_1 layers 4.5e-6 |
| Alignment | the sender's output head on row j gives plan token j+1 for 92.9% of rows (sampled at T 0.7, so not 100%) |

Since every plan names the goal's objects, the plan carries the goal: an actor that does not see the task line can still get it from the message.

## Training files and the Spark tests (2026-12-01)

`export_train.py` wrote `interlat/data/alfworld/train/full` (16 GB): all 3,119 training games with plan 0, 1.67 M state rows, message rows as the paper defines them (h_1 first). `data.json` and `data_nogoal.json` differ only in the task turn (the goal line is 14 tokens at the median); the trainer joins instructions and task and appends the plan line and the slot itself. Checked: same games and order in both files, no goal line left in `data_nogoal.json`, message file ids match, one row group compared with the collection.

What the untrained base model (Qwen3-4B-Base) says about the two setups, on 40 training games, loss per token on the expert's turns:

| Actor's first turn | Slot | First turn | Later turns |
|---|---|---|---|
| goal visible | empty | 1.63 | 1.14 |
| goal visible | plan as words | 1.64 | 1.15 |
| goal hidden | empty | 2.00 | 1.15 |
| goal hidden | plan as words | 1.63 | 1.15 |

With the goal visible the plan changes nothing. With the goal hidden the first turn gets harder and the plan's words bring it back to the visible level; later turns do not care, because the goal is by then in the actor's own first thought. This is a teacher-forced loss on an untrained model, not rollouts.

Tests of the training path on the Spark (`interlat/logs/alfworld/_smoke/`):

| Test | Result |
|---|---|
| 2-layer stand-in model, full lengths, latent and text actor, both goal settings, through `pod.sh train` and `pod.sh check` | all ran; the prompt in the log has the room, no goal line, then the plan line |
| Cutting each batch to its longest game (`TRIM=1`) against padding to 2,880 | validation loss 19.6979 against 19.6973 (an untrimmed repeat gives 19.6973 exactly); 34 s against 60 s |
| Qwen3-4B-Base, latent actor, goal hidden, 2 steps of 16 short games, one game at a time | ran; 72 s per step; validation cross-entropy 5.79 with the untrained adapter (1.7 for the same games without the vectors) |
| Stand-in model, peak GPU memory at 1 / 2 / 4 games per pass, padded | 27.5 / 29.9 / 45.1 GiB: the scores over the vocabulary grow with games × length, whatever the model's depth |

Not measured: memory and speed of the full model at 4 games per card. The Spark holds one game at a time at most (it had 4 GiB of RAM left during the final save, and I stopped that test there). The estimate in the next section says the longest batches do not fit at 4 games per card; the pod's check measures it (`POD.md`, step 4).

## Review before the pod run (2026-12-01)

The trainer's own preprocessing on all 3,119 games of both files, with the tokenizer built as `train.py` builds it (the slow `Qwen2Tokenizer`; conversation template `qwen-7b-chat`, ChatML):

| Check | Result |
|---|---|
| Labels | no game loses its labels to a tokenization mismatch; the slot position is found in every game; 137 to 1,515 supervised tokens per game (median 344) |
| Lengths | conversation as fed: 619 to 2,880 tokens with the goal line (median 1,048), 604 to 2,880 without (median 1,034); 11 games are longer (up to 3,492) and are cut at 2,880. Conversation + slot: median 1,597, longest game 3,531, longest possible batch 3,739 |
| Goal line | `data.json`: `Your task is to: ...` sits right before the plan line in every game. `data_nogoal.json`: the goal sentence is in no human turn. The expert's first turn names at least one of the goal's objects in every game (all of them in 76%) and quotes the goal sentence in 100 games; that turn is what the actor has to get from the message |
| Plan words against vectors | the plan's text re-tokenizes to the vectors' row count in 3,092 games. 27 differ by up to 12 tokens (a sampled token sequence is not always the tokenizer's own split of its text), so in those games the word part and the vector part of a mixed slot meet a few tokens off |
| Split | 155 validation games, 2,964 training games |
| Start-up | tokenizing: 25 s per process. Loading the message set: 8 s with its cache, 59 s to build it; 40 GiB of RAM at the peak per process (24 of its own, 16 of file cache that the processes share) |

Memory of one batch: the real forward and backward pass on the 2-layer stand-in model (same vocabulary and lengths as Qwen3-4B, so the same score tensors), for batches of chosen real games. "Long" = the four longest games (2,880 tokens, about 1,500 supervised tokens each); "median" = four games near the median (1,035 tokens, 345 supervised).

| Batch | Length | Supervised tokens | Latent actor | Text actor |
|---|---|---|---|---|
| 4 median | 1,636 | 1,382 | 18.1 GiB | 13.1 |
| 4 median, padded to 2,880 | 3,478 | 1,382 | 32.1 | 28.0 |
| 1 long + 3 median | 3,531 | 2,532 | 35.6 | 28.3 |
| 2 long + 2 median | 3,531 | 3,704 | 42.9 | 28.3 |
| 3 long + 1 median | 3,531 | 4,871 | 50.5 | 28.3 |
| 4 long | 3,531 | 6,012 | 57.7 | 28.3 |
| 2 median | 1,636 | 690 | 9.4 | 6.5 |
| 1 long + 1 median | 3,531 | 1,839 | 23.0 | 14.2 |
| 2 long | 3,531 | 3,014 | 30.7 | 14.2 |

The latent actor's memory grows with the length (1.5 MiB per token and game) and with the supervised tokens (6.0 MiB each): its two extra loss terms hold several copies of the scores over the vocabulary at every supervised position. The text actor's grows with the length only (2.1 MiB per token and game). On the pod, add about 22 GiB for the full model and its optimizer (from the BIRD pod run's 29.3 GiB peak) and 2 to 4 GiB for the full model's layers: `POD.md` step 4 has the resulting table. This is why the check has a worst-case run on the 64 longest games, and why `pod.sh` runs 2 games per card (`BS=2`; on 4 cards with 2 accumulation steps) instead of the 4 the BIRD run used.

The exported vectors against the plan tokens (42 games spread over the file, 22,212 rows, the sender's own output head): row j predicts plan token j in 92.5% of rows (the collection measured 92.9%; the plans were sampled at T 0.7), token j+1 in 0.5% and token j-1 in 0.0%. No game's row count or plan text differs from the collection. So the message rows are the paper's (h_1 first) and belong to their games.

Where the BIRD pod run's time went (`interlat/logs/bird/pod/`, from the progress bar's times): the released code prints every parameter's statistics every 50 steps, and with Qwen3-4B each print stopped training for about 54 seconds in the latent run and 67 in the text run.

| Actor | Steps | Plain steps | The prints | Validation and saves |
|---|---|---|---|---|
| latent | 3,000 | 1.63 s each, 80 min | 60, about 54 min (38% of the run) | about 6 min |
| text | 2,800 | 1.09 s each, 50 min | 56, about 63 min (54%) | about 2 min |

`NO_DUMP=1` skips the print (on by default for ALFWorld). Stand-in run with and without it: the validation loss after 2 steps is the same to the last digit (19.697940826416016); after 4 steps the two differ in the fourth decimal (17.6521 and 17.6519), as two runs of the same setting do (17.6534 and 17.6521).

Tests of the changed pod scripts on the Spark (`interlat/logs/alfworld/_smoke/review_*`): `pod.sh check` with the stand-in model for both goal settings, the worst-case run included; the same check with the memory cap lowered until the worst case runs out of memory (the two actor runs are skipped and the table says what to do); the stop of the pod with a stand-in for `runpodctl`, with the pod's id in the environment, only in RunPod's file, and missing; a relaunch over an earlier attempt's folder; the free-disk test; the RAM report inside a container with a memory limit.

## Rollouts: games won (2026-12-02)

A trained actor plays the 140 seen and 134 unseen test games in the real ALFWorld environment (20 steps at most, as in the paper) and the games it wins are counted. One call plays one checkpoint, one set and one arm. Everything runs in the container, from `interlat/`.

```bash
# once: the test games' messages, plan 0 of every game (17 s, 1.4 GB, data/alfworld/rollout/full)
docker exec -i interlat python /work/ISAC/scripts/alfworld/export_rollout.py --run_dir data/alfworld/collect/full --out data/alfworld/rollout/full

# after any change to the rollout code: the prompt check (no GPU, 10 min)
docker exec -e CUDA_VISIBLE_DEVICES= -i interlat python /work/ISAC/scripts/alfworld/check_rollout_prompt.py --ckpt runs/alfworld-4b-nogoal-latent-s1/checkpoint-250

# one checkpoint, one set (seen|unseen), one arm (latent|wrong|none|text), in the background
docker exec -d interlat bash -c "bash /work/ISAC/scripts/alfworld/rollout.sh runs/alfworld-4b-nogoal-latent-s1/checkpoint-250 unseen latent > logs/alfworld/rollout/latent-250_unseen_latent.log 2>&1"

# the table for a checkpoint: every set and arm played so far
docker exec -i interlat python /work/ISAC/scripts/alfworld/rollout_summary.py results_alfworld/alfworld-4b-nogoal-latent-s1-250
```

A 5-game test of any arm: add `-e PART=0/27 -e OUT=results_alfworld/_smoke` after `docker exec -d`. Results go to `interlat/results_alfworld/<run>-<step>/<set>/<arm>/`: one file per game, `trace.txt` with everything the actor read and wrote, `performance_metrics.csv` with the time per game. A rerun continues where the folder stops.

| Arm | Slot | Actor | Harness variant |
|---|---|---|---|
| `latent` | the sender's vectors for this game | latent | `none` |
| `wrong` | the vectors of a game with another goal, drawn per game from `SEED` | latent | `cross_task` |
| `text` | the plan's words, cut at 1,024 tokens as in training | text | `text` |
| `none` | empty, `<bop><eop>` | either | `no_comm` |

`rollout.sh` hides the goal when the run's name has `-nogoal-` (`GOAL=hidden|visible` overrides), decodes greedily (`AGENT=hidden_t03` for T 0.3) and uses `SEED=0`.

What was changed in `interlat/eval/alfworld/eval_agent/` (uncommitted):

| Change | Why |
|---|---|
| `main.py --hide_goal` | cuts the `Your task is to: ...` line from the actor's first turn with the split `prep.py` uses, so the turn is the `room` field that `data_nogoal.json` trains on. The message is still looked up by the full task text |
| `main.py`: with `--hide_goal`, the wrong arm draws only games with another goal | a message for the same goal in another room is not a wrong message |
| `main.py`: the agent's prompt cache is emptied at the start of every game | a game that ended after one agent call left its prompt and message for the next game |
| `hidden_agent.py`: `model.eval()` after loading | the adapter's attention dropout (0.1) was on during rollouts: the same message gave vectors that differ by about 1% of their norm from game to game. This also held for our 0.5B rollouts |
| `hidden_agent.py`: `use_cache=True` in `generate` | the trainer saves `use_cache: false` in the checkpoint's config |

No change was needed to load a Qwen3-4B checkpoint: the loader reads the slot length (1,024) and the adapter from the checkpoint folder.

The rollout reads its instruction text from `rollout_cfg/alfworld_inst_train.txt`, the training file's own text. The released rollout file differs from it in one word (`take {obj} from {recep}`; the training games say `task {obj} from {recep}`), so with the released file the prompt is one token off from training.

### On a rented pod (`pod_rollout.sh`)

One run (one checkpoint, one set, one arm) per card, all cards at once. One checkpoint per actor on the unseen games is five runs, so five 24 GB cards (RTX 4090) play them side by side. Disk: 60 GB, no volume; `fetch` brings the results to the Spark before the pod stops.

```bash
# Spark, in ~/ISAC: code, test games, messages and one checkpoint per actor (19 GB; about 20 min at 16 MB/s)
STEP=<250|500|1000> bash scripts/alfworld/pod_rollout.sh upload <ip> <port>

# pod
cd /workspace/ISAC && bash scripts/alfworld/pod_rollout.sh setup 2>&1 | tee /workspace/setup.log
setsid nohup bash scripts/alfworld/pod_rollout.sh run > /workspace/rollout.log 2>&1 &
bash scripts/alfworld/pod_rollout.sh status

# Spark, while the pod plays: pulls the results every minute, prints the table at the end, stops the pod
STOP=1 setsid nohup bash scripts/alfworld/pod_rollout.sh fetch <ip> <port> <pod_id> > interlat/logs/alfworld/rollout/pod_fetch.log 2>&1 &
```

| Step | What it does |
|---|---|
| `upload` | sends only what the rollouts read and compares SHA-256 of the weights and the messages on both sides. `DRY=1` lists what would be sent. The big files go through `pod_push_parallel.sh` (32 MB chunks over `P=128` ssh connections), because one connection from the Spark to a pod has been as slow as 0.1 MB/s; `PUSH=rsync` uses one connection. `GOAL=visible` in front of `run` plays the goal-shown setting |
| `setup` | Python environment with the Spark's versions (transformers 4.57.6, datasets 5.0.1, alfworld 0.4.2, textworld 1.7.0), prints the cards, RAM and disk, loads the messages and one game per set |
| `run` | the latent actor's three arms and the text actor's two, for every uploaded checkpoint, on the unseen games (`SETS="seen unseen"` for both). A rerun continues |
| the check inside `run` | on the pod's CPUs, while the cards play: the first input of every test game and arm must have the fingerprint it had on the Spark (`rollout_cfg/first_inputs_ref.json`, written by `check_rollout_prompt.py --dump_ref` after a passed check). It guards against a pod whose environment, tokenizer or loader differs |
| `fetch` | stops the pod only when every run is done, the check passed and a second pass finds nothing left to copy |

### Prompt check (`interlat/logs/alfworld/rollout/check_prompt.log`)

The rollout agent runs with a stand-in model that records the token ids and message rows it is given; the reference is built by the trainer's own preprocessing and slot code.

| Check | Result |
|---|---|
| 40 training games replayed turn by turn, 3 slots each (1,101 agent calls) | every input equals the training sequence up to that turn |
| All 274 test games through `main.py --hide_goal`, 4 arms each (1,096 first inputs) | every input equals the sequence training would build for that room and slot |
| Goal sentence outside the slot | in none of the 1,096 inputs |
| Vectors handed to the adapter | the collection's rows of this game's plan 0 (latent); another goal's rows (wrong); none (text, none) |
| The same check with the released instruction file | fails on every game (the one word above) |

One difference is left and reported by the check: the training sequence has one masked position right after `<eop>` (the pad that replaces the slot marker), and the rollout has none. The tokens the model attends to are the same; every token after the slot sits one position closer to it. Its effect on the actor is not measured.

78 distinct task texts cover the 134 unseen games (139 cover the 140 seen): games with the same room and goal differ only in where the objects are. The loader finds a message by task text, so such games play with the same message (the last game's plan 0), which the sender wrote from the same prompt.

### Smoke test (the first 5 unseen games, checkpoint-250 of each actor, greedy)

| Actor | Arm | Won | Other games |
|---|---|---|---|
| latent | `latent` | 1 of 5 | 20 steps used up |
| latent | `wrong` | 0 of 5 | 20 steps used up |
| latent | `none` | 0 of 5 | 20 steps used up |
| text | `text` | 2 of 5 | 20 steps used up |
| text | `none` | 0 of 5 | 20 steps used up |

All five arms ran end to end with no agent error; all 465 replies ended with `<|im_end|>`. Five games say nothing about the rates. What the traces show: with the right vectors the latent actor's first thought names the game's goal object in 5 of 5 games (bowl, CD, two pillows, pan, spatula), not always the rest of the goal (it wants to clean the pan that has to be cooled); with another game's vectors it names that other game's object in 4 of 5 (mugs, soapbar, mug, tomato); with an empty slot both actors make a goal up (a safe, a toaster, a coffee machine).

### Result: checkpoint 500 of both actors, the 134 unseen games, goal hidden (2026-12-02)

Greedy, seed 0, one rollout per game and arm; played on a pod with 4 × RTX 4090 (`pod_rollout.sh`), results in `interlat/results_alfworld/alfworld-4b-nogoal-{latent,text}-s1-500/unseen/`. The pod's inputs were checked against the Spark's (1,096 of 1,096 equal); no agent error in 670 games.

| Actor | Slot | Won | 95% range |
|---|---|---|---|
| latent | the game's vectors | 79 of 134 = 59.0% | ±8.3 |
| latent | another game's vectors | 3 of 134 = 2.2% | |
| latent | empty | 0 of 134 | |
| text | the plan's words | 75 of 134 = 56.0% | ±8.4 |
| text | empty | 0 of 134 | |

With the goal hidden the message is needed (0 wins without one) and its content is read: the latent actor wins 59% with its own game's vectors and 2% with another game's. Two of the three wins with another game's vectors had a partner with the same goal in other words (`put a hot mug in cabinet` for `heat some mug and put it in cabinet`), which the different-goal filter does not catch.

| Same 134 games | Games |
|---|---|
| both actors win | 53 |
| only the latent actor | 26 |
| only the text actor | 22 |
| neither | 33 |

The two actors are not separated (3 points; exact McNemar test on the 48 games they split, p = 0.67). A gate that always picked the winning channel would reach 101 of 134 = 75.4%, 16 points over the better actor. That is a ceiling from one greedy rollout per arm: how much of the 48-game split repeats under sampling is not measured, and at 0.5B with the goal visible none of it did.

Speed on the pod: 1.45 s per step, 22 to 29 s per game, about 70 minutes for the five runs side by side.

### Oracle gate on that result (`oracle_gate.py`, `results/alfworld-4b-gate/`)

| Gate | Won | Over the latent actor (59.0%) |
|---|---|---|
| coin flip | 57.5% | −1.5 |
| game oracle: per game, the channel that won | 101 of 134 = 75.4% | +16.4 (95% range +9.5 to +20.7) |
| message oracle: per sender message, the channel that won more of its games | 98 of 134 = 73.1% | +14.2 (+7.6 to +18.5) |
| task-type gate, chosen on the other messages | 71 of 134 = 53.0% | −6.0 |

The game oracle looks at the outcome it should predict, so it also counts luck. A gate decides from the sender's side, and the 134 games have 78 messages, so the message oracle is its bound; 34 messages have one game, where the two oracles are the same thing.

What repeats, on the 44 messages with two or three games (100 games): choose the channel on one game, score it on another game with the same message.

| On those game pairs | Won |
|---|---|
| latent / text | 53.7% / 55.9% |
| channel chosen on the other game | 58.8% |
| game oracle | 72.8% |

About 3 of the oracle's 17 points survive one held-out game. When one channel won a game alone, on the other game of that message the same channel won alone 18 times and the other channel 6 times (shuffle test p = 0.027). So a message-level preference exists, weakly; at 0.5B with the goal visible there was none. It may be the room and not the message: games of one message share a room, and in room 10 (77 games) the latent actor wins alone 18 times against 8, in room 308 (27 games) 6 against 10. Task type, plan length and steps do not separate the channels (won games take 9.0 and 9.2 steps).

### The same numbers at 0.5B (unseen games, from `results/alfworld-0.5b-gate/label_table.csv`)

The 0.5B rollouts had the goal visible, temperature 0.3 and 4 seeds; the 4B ones have the goal hidden, greedy decoding and one rollout. Same 134 games, 78 messages in both.

| Slot | 0.5B, goal visible | 4B, goal hidden |
|---|---|---|
| latent | 62.3% | 59.0% |
| text | 63.4% and 59.5% (two text actors) | 56.0% |
| another game's vectors | 61.9% | 2.2% |
| empty | 62.7% (greedy run of 2026-11-09) | 0% |

What changed at 4B is the dependence on the message, which is the hidden goal's doing. The oracle numbers did not change:

| One rollout per arm | 0.5B latent vs text | 0.5B text vs text | 0.5B latent vs wrong message | 4B latent vs text |
|---|---|---|---|---|
| games the two arms split | 40 to 49 | 48 to 58 | 44 to 50 | 48 |
| game oracle over the better arm | +14.2, +15.7 | +17.4 | +15.7 | +16.4 |
| message oracle | +11.8, +14.0 | +15.3 | +11.8 | +14.2 |
| channel chosen on another game of the message | +0.6, +1.8 | +1.3 | −2.4 | +2.9 |
| channel chosen on another seed of the same game | −2.5, −1.2 | +1.6 | −3.0 | not measured |

At 0.5B two text actors, or the latent actor with the right and with a wrong message, give the same +14 to +17 oracle as latent against text, and none of it survives a second seed. So a +16 game oracle is what one rollout per arm produces whatever the arms are, and the 4B value is not yet evidence of headroom for a gate. The sibling-game preference seen at 4B (same channel alone 18 times against 6) is also there at 0.5B, between the two text actors too (about 16 against 6 per seed), so it is a property of an actor pair and a room, not of the channel.

### Result: the same checkpoints with the goal shown (2026-12-02, Spark)

The hidden-goal actors of the result above, checkpoint 500, played with the task line left in the first turn (`GOAL=visible`), so the goal is in the prompt and in the message. No training was done for this; the actors never saw a task line in training. Same 134 unseen games, greedy, seed 0. Folders `interlat/results_alfworld/alfworld-4b-nogoal-{latent,text}-s1-500-goalvisible/unseen/`, logs `interlat/logs/alfworld/rollout/visible_*.log`. The prompt check passes for this setting too (`check_prompt_visible.log`, `rollout_cfg/first_inputs_ref_visible.json`).

```bash
docker exec -d -e GOAL=visible interlat bash -c "bash /work/ISAC/scripts/alfworld/rollout.sh runs/alfworld-4b-nogoal-latent-s1/checkpoint-500 unseen latent > logs/alfworld/rollout/visible_latent-500_unseen_latent.log 2>&1"
```

| Actor | Slot | Goal shown | Goal hidden |
|---|---|---|---|
| latent | the game's vectors | 90/134 = 67.2% | 79/134 = 59.0% |
| latent | another game's vectors | 84/134 = 62.7% | 3/134 = 2.2% |
| latent | empty | 89/134 = 66.4% | 0/134 |
| text | the plan as words | 79/134 = 59.0% | 75/134 = 56.0% |
| text | empty | 77/134 = 57.5% | 0/134 |

Each rate is ±8 points (95%). No game ended in an agent error.

| Pair, goal shown | Both | First only | Second only | Neither | McNemar p | Either wins |
|---|---|---|---|---|---|---|
| latent: right vectors vs empty | 75 | 15 | 14 | 30 | 1.00 | 77.6% |
| latent: right vs wrong vectors | 71 | 19 | 13 | 31 | 0.38 | 76.9% |
| text: plan vs empty | 61 | 18 | 16 | 39 | 0.86 | 70.9% |
| latent vs text | 65 | 25 | 14 | 30 | 0.11 | 77.6% |
| latent, goal shown vs goal hidden | 61 | 29 | 18 | 26 | 0.14 | 80.6% |

- With the goal in the prompt the message stops mattering: the right vectors, wrong vectors and an empty slot give the same rate within noise, and so do the plan words and an empty slot. This is the 0.5B picture again. What the message carried in the hidden-goal result is the goal; the rest of the plan adds nothing that these 134 games can show.
- The latent actor with the goal shown and an empty slot (66.4%) does at least as well as with the goal hidden and the right vectors (59.0%). The 8-point gap between goal shown and hidden is not significant (29 against 18 games).
- "Either wins" is 71 to 81% for every pair, including right against wrong vectors and message against no message, so one greedy rollout per arm gives a 10 to 20 point oracle whatever the two arms are. It is not evidence that a gate has room.

### Time (Spark, measured while BIRD jobs used the same GPU)

| Setting | Per actor step | Per game |
|---|---|---|
| one rollout process, next to one BIRD scoring job | 4.3 s | 81 to 102 s when all 20 steps are used, 25 s for a game won in 9 |
| two rollout processes, next to the BIRD scoring job and, from 03:37 UTC, a second BIRD job | 6.9 to 9.8 s each | 111 to 241 s each for 20 steps |

One checkpoint and one arm on all 274 games: at most 6.5 h (every game 20 steps), 5.8 h at the smoke's mix of game lengths; the 134 unseen games alone at most 3.2 h. All five arms for the three kept checkpoints of both actors are 15 such runs. A process holds 9.0 GiB on the GPU. `PARTS=n` splits a run over n processes (tested: each process plays its own slice); two processes together did 0.9 to 1.2 times the steps per hour of one, but a second BIRD job had started by then, so what it gains is not known. The speed with the GPU free is not measured; every step encodes the whole conversation again, so a game gets slower as it goes on.

Five rollout processes at once with nothing else on the GPU (the goal-shown runs, 2026-12-02 09:57 to 16:10 UTC): about 10.9 s per step in each process, 2.2 s per step together, 157 to 165 s per game, 6.2 h for 670 games.

A rented machine can be far slower than its cards suggest, because the rollout waits on one CPU core between tokens. On 2026-12-02 a 4 × RTX 4090 pod at 203.57.40.99 (EPYC 7B13) dropped its cores to 400 MHz under load and took 10.5 s per step against 1.45 to 1.65 s on the first pod; a second pod rented right after was the same machine. `pod_rollout.sh setup` now times a CPU loop and prints SLOW MACHINE; run it before the upload. The 55 games that pod played are in `interlat/results_alfworld/_slowpod_partial/` and are not part of any table.

## The 790 blind games (2026-12-07)

Games that no actor trained on and nobody had played, used as a blind test of the check gate and as extra labelled games for the embed-and-classify gate. The plan and its rules are in `docs/switch-gate-notes.md` ("Plan approved 2026-12-07"); they were written before any of these games was played.

| Group | Games | Task folders | What it is |
|---|---|---|---|
| `validation` | 155 | 152 | ETO games the trainer held out for the validation loss: a shuffle of the training file with seed 42, the first 5% (`core_training/data_processor.py`) |
| `left_out_train` | 435 | 328 | games in ALFWorld's `train` folder that are not in the ETO file (3,553 game files against 3,119 ETO games; one ETO game has no game file) |
| `valid_train` | 200 | 200 | ALFWorld's `valid_train` folder, which nothing else uses |

Most of these are tasks the actors know with the objects placed differently, as in the seen set: 257 of the 328 `left_out_train` folders and 184 of the 200 `valid_train` folders also hold a training game. Why the ETO file leaves the 435 out is not stated in the ETO paper; they are not longer (expert solution 3 to 10 steps, median 7 against 6) but lean towards the harder types (19% of pick-two and heat games are left out, 4% of plain pick-and-place).

```bash
# once, in the container: the frozen list, the game folders, the task texts (CPU, 15 min)
docker exec interlat python /work/ISAC/scripts/alfworld/blind_games.py list
docker exec interlat python /work/ISAC/scripts/alfworld/blind_games.py texts

# on the host, from the ISAC root; each stage skips finished work
bash scripts/alfworld/blind_run.sh collect   # sender plans and states, interlat/data/alfworld/collect/blind
bash scripts/alfworld/blind_run.sh export    # interlat/data/alfworld/rollout/blind/blind<c>/validation.parquet
bash scripts/alfworld/blind_run.sh check     # prompt check, the two arms played
bash scripts/alfworld/blind_run.sh smoke     # 5 games per arm
bash scripts/alfworld/blind_run.sh play      # detached: the 3 chunks in turn, latent and text side by side
bash scripts/alfworld/blind_run.sh status

# afterwards, in the container from interlat/ (CPU)
python /work/ISAC/scripts/alfworld/gate_check.py
python /work/ISAC/scripts/alfworld/gate_features.py --run_dir data/alfworld/collect/blind --labels \
    --splits validation left_out_train valid_train \
    --out_csv /work/ISAC/results/alfworld-4b-gate/features_blind.csv --out_npz data/alfworld/gate/features_blind.npz
python /work/ISAC/scripts/alfworld/gate_embed.py
```

| Choice | Value | Why |
|---|---|---|
| List | `results/alfworld-4b-gate/blind_games.csv`, frozen: a rerun of `blind_games.py list` checks the file instead of rewriting it | the test set is fixed before any play |
| Game folders | `external/alfworld_data/json_2.1.1/isac_blind/blind<c>/<task folder>/<trial>/`, links to the games' own files | the environment plays a folder; the 435 sit among 3,553 games in `train` |
| Chunks | 3 sets, `blind0` to `blind2` (260, 265, 265 games); a task folder is never split | the rollout loads every message of a set into memory (about 4 GB for 790 games, per process). Games with the same task text play with the same message, and those only occur inside a folder |
| Task text | read from the rollout's own game loader (`blind_games.py texts`): 696 distinct texts in the 790 games | the loader finds a message by task text. For the 155 validation games this text equals the one in the training file, and the sender's prompt equals the first collection's, 155 of 155 |
| Plans | a fresh collection of all 790 (`collect/blind`), the 155 validation games included, with the first collection's sender settings | one run, one export |
| Rollouts | checkpoint 500 of both hidden-goal actors, greedy, seed 0, arms `latent` and `text`, plan 0 | the settings of the greedy plays on seen and unseen |

### Result (2026-12-08): games won, greedy, checkpoint 500, goal hidden

Played 2026-12-07 09:51 to 2026-12-08 00:13 UTC on the Spark (about 62 s per game per process, two processes). Every game ended by success or by the 20-step limit; no agent error.

| Group | Games | Latent | Text | Latent only / text only | Either |
|---|---|---|---|---|---|
| all | 790 | 440 = 55.7% | 449 = 56.8% | 114 / 123 | 71.3% |
| `validation` | 155 | 56.1% | 69.0% | 20 / 40 | 81.9% |
| `left_out_train` | 435 | 49.0% | 46.9% | 66 / 57 | 62.1% |
| `valid_train` | 200 | 70.0% | 69.0% | 28 / 26 | 83.0% |

The channels are level on the 790 (exact sign test on the 237 games only one channel won: p = 0.60). The text lead in `validation` (p = 0.014) was not a planned comparison. Per game: `results/alfworld-4b-gate/answers_blind.csv`.

Check gate (`gate_check.py`, rule frozen in `check_rule.py` before any play): 7 of 790 games flagged (0.9%); latent won none of them, text won 3; sign test p = 0.25, so the pre-set test is not passed. Gate 56.1% = +0.4 over always latent, −0.8 [−4.8, +0.6] against the better channel. Numbers: `results/alfworld-4b-gate/gate_check.json`.

Embed-and-classify gate (`gate_embed.py`, about 6 minutes on CPU; main arm and pass bar fixed before any play). View 1: all 1,064 games (unseen, seen, blind), cross-fitted by task folder; gain over the better single channel (always text, 58.4%), 95% range over task folders.

| Gate | Games won | Gain | Range |
|---|---|---|---|
| always latent | 57.9% | −0.5 | |
| type lookup | 58.2% | −0.1 | −2.4 to +1.0 |
| check gate | 58.9% | +0.6 | −3.0 to +1.7 |
| main: sender's state at the last prompt position, logistic | 58.2% | −0.1 | −2.2 to +0.7 |
| the same, 5 nearest neighbours | 58.5% | +0.2 | −1.9 to +0.9 |
| plan 0's mean state, logistic | 59.8% | +1.4 | −0.7 to +2.3 |
| sentence encoder on the task text, logistic | 57.8% | −0.5 | −2.5 to +0.1 |
| main on shuffled inputs | | −1.5 ± 0.4 | |
| per-game oracle (one play per channel) | 73.6% | +15.2 | |

The main classifier does not pass (bar: above the type lookup, range above 0). View 2, trained on the 930 games outside unseen and tested on unseen (4 sampled plays, always latent 64.2%): every classifier loses 1.4 to 4.3 points, because it sends 82–93% of the unseen games to text, where latent is 4 points better; the check gate gains 3.0 there. Numbers: `results/alfworld-4b-gate/gate_embed.json`; log `interlat/logs/alfworld/gate/gate_embed_2026-12-08.log`.

Not in the plan (`gate_embed_control.py`, `gate_embed_control.json`): the plan-state arm is above its shuffled copy (+1.4 against −1.3 ± 0.6, p = 0.024; seen +2.6, blind +1.7, unseen −4.1). The object-readback form of the check (text when the latent actor's first thought does not name the goal object) finds 14 of the 790 games; latent won none, text won 6 (sign test p = 0.031); +0.8 over always latent, −0.4 against always text.

What was changed for it: `eval_agent/tasks/alfworld.py` takes a set named `blind<c>` (the folder above, every game in it); `prep.py --tasks_file`; `export_rollout.py --blind`; `rollout.sh` and `rollout_summary.py` know the chunks; `check_rollout_prompt.py --sets --variants`.

## Readback verifier on fresh messages (2026-12-08)

The gate: send the latent message, read the receiver's first thought, and send the plan's words instead when a verifier says the thought does not match the sender's goal. The verifier is a logistic head on a frozen sentence encoder (Qwen3-Embedding-0.6B) and is trained on no game outcome. The test uses plan 1 of the 1,064 games as the message; every play before used plan 0.

```bash
# once, in the container from interlat/ (GPU, 2 min): fits the verifier; it never overwrites the saved file
docker exec -e HF_HUB_OFFLINE=1 interlat python /work/ISAC/scripts/alfworld/readback_verifier.py fit

# on the host, from the ISAC root; each stage skips finished work
bash scripts/alfworld/readback_run.sh export     # plan-1 messages (CPU, 5 min, 5.5 GB)
bash scripts/alfworld/readback_run.sh thoughts   # detached: one-step latent play of every game (45 min)
bash scripts/alfworld/readback_run.sh flag       # scores the first thoughts, freezes the flag list
bash scripts/alfworld/readback_run.sh play       # detached: both channels on the flagged games (2 h)
bash scripts/alfworld/readback_run.sh score      # the pre-set sign test
```

| File | What |
|---|---|
| `readback_verifier.py` | builds the verifier (`fit`) and describes it on the plan-0 plays (`plan0`) |
| `readback_test.py` | `flag` writes the flag list and links the flagged games; `score` writes the result |
| `readback_run.sh` | the stages above, plus `smoke`, `status` and `wait` |
| `rollout_cfg/alfworld_train_inst_1step.json` | the rollout settings with a 1-step limit, for the first thought only |
| `results/alfworld-4b-gate/readback_verifier.npz` | the frozen verifier, SHA-256 `05d34b35…a26a62` |
| `results/alfworld-4b-gate/readback_p1_flags.csv` | the frozen flag list, one row per game, SHA-256 `53ef4f16…2de4097` |
| `results/alfworld-4b-gate/readback_p1.json` | the scores and the list of flagged games |

Verifier: 2,964 training games, 10,875 (goal, first thought) pairs; a true pair is a match, the same thought with another game's goal is a mismatch. AUROC 0.994 on held-out pairs. The cut is the score that 5% of held-out true pairs exceed.

Result (rules, verifier and flag list fixed before any full play; checkpoint 500 of both hidden-goal actors, greedy, seed 0):

| Flagged games | Games | Latent won | Text won | Only text | Only latent | Sign test p |
|---|---|---|---|---|---|---|
| All (the pre-set test) | 98 of 1,064 | 27 | 47 | 33 | 13 | 0.0045 |
| One game per message | 81 | 22 | 40 | 29 | 11 | 0.0064 |
| Flagged with plan 0 too | 63 | 15 | 33 | 27 | 9 | 0.0039 |
| Not flagged with plan 0 | 35 | 12 | 14 | 6 | 4 | 0.75 |

The pre-set test is passed, and the gate wins 20 more games than always latent (+1.9 points of 1,064). Limits: the games are the ones the verifier was designed on, with new messages; 63 of the 98 were already flagged with plan 0 and carry the result; the 35 new ones do not separate the channels; the gate is not compared with always text, because the games that are not flagged were not played with plan 1.

What was changed for it: `rollout.sh` takes `EXP=<settings name>` and any set named `blind<anything>`.

## Test run (24 games, 96 plans, 2026-12-01)

Plans: 354–786 tokens, median 535; none capped, none started thinking; all 96 name every object of the goal.

## Learned switch gate, first run (2026-12-03)

Three scripts, no GPU, run in the container from `interlat/`:

```bash
docker exec -i interlat python /work/ISAC/scripts/alfworld/gate_features.py --run_dir data/alfworld/collect/full \
    --out_csv /work/ISAC/results/alfworld-4b-gate/features.csv --out_npz data/alfworld/gate/features.npz
docker exec -i interlat python /work/ISAC/scripts/alfworld/gate_labels.py --out /work/ISAC/results/alfworld-4b-gate/answers.csv
docker exec -i interlat python /work/ISAC/scripts/alfworld/gate_train.py
```

| Script | Output | What |
|---|---|---|
| `gate_features.py` | `results/alfworld-4b-gate/features.csv`, `interlat/data/alfworld/gate/features.npz` | the clue table: what the sender knows before sending, one row per game × plan (seen + unseen by default, 6 s; `--splits seen unseen train` for all games). Task type, object and target come from the goal's wording and match the game paths on all 274 test games |
| `gate_labels.py` | `results/alfworld-4b-gate/answers.csv` | the answers: per game, the greedy play and the 4 sampled plays of each channel (unseen), the greedy play only (seen) |
| `gate_train.py` | `results/alfworld-4b-gate/gate_train.json` | weighted logistic gates, cross-fitted by sender message on the 134 unseen games, with baselines, a shuffled-clue null, a blind check on the seen games and a positive control (about 20 min) |

Result (gain over always latent, 64.2%; 95% range over messages). The main gate and the pass bar were fixed before the run.

| Gate | Gain | Range |
|---|---|---|
| type lookup, chosen on the other messages | +1.7 | −3.2 to +5.9 |
| logistic on task type | +0.9 | −3.5 to +4.2 |
| sender scalars (plan length, entropies) | −0.8 | −4.7 to +1.9 |
| plan content | −1.1 | −5.2 to +2.2 |
| main: type + 4 scalars | +0.1 | −4.2 to +3.4 |
| plan state, PCA 8 (exploratory) | +0.9 | −3.5 to +4.2 |
| lookup ceiling: choose per message on 2 plays, score on the other 2 | +3.7 | −0.7 to +6.9 |

No learned gate passes, and none beats the type lookup. A gate on shuffled clues loses about 1.7 points; only the task-type gates sit above that (p 0.07 to 0.12). The preference repeats at the level of the message (+3.7), so the room for a sender-side gate is there, but plan length, the sender's entropies and the plan-content clues do not find it with 78 messages. Two heads (one model per channel) and adding the seen games' single plays to training change each row by under a point. Log: `interlat/logs/alfworld/gate/gate_train_2026-12-03.log`.
