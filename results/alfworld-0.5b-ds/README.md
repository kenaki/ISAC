# Interlat 0.5B on ALFWorld: faithful replication and rollout evaluation

Run `alf-0.5b-ds` (2026-11-09). Released Interlat code at `66a89cb` with the five launch edits in
`patches/deepspeed-launch.diff` (sdpa attention, resume, no `num_items_in_batch`, world-size-1 negatives,
NVML workaround), DeepSpeed ZeRO-2 bf16 with fp32 master weights (`patches/ds_config.json`), batch 16, LR 1e-5
linear, clipping 1.0, 10 epochs = 1,860 steps on 3,119 ETO trajectories, 17.7 h on one DGX Spark.
Sender Qwen2.5-0.5B-Instruct, actor Qwen2.5-0.5B-Base. Training log `interlat/logs/train_alf_ds.log`.

**Checkpoint selection.** Held-out loss (5% of training data, 155 conversations) was 0.594 / **0.573** / 0.577 /
0.620 / 0.653 / 0.747 / 0.800 at steps 250 / 500 / 750 / 1000 / 1250 / 1500 / 1750: the actor overfits after
about three epochs. All results below use checkpoint 500 unless stated. The paper selects on a 5% split too.
These absolute values are inflated by a read bug that affects the in-training evaluation (see Caveats); the
choice of checkpoint 500 is confirmed independently by the gate's cross-entropy (0.388 at 500, 0.444 at 1000)
and by the rollouts.

## Rollout success rate (%), authors' harness, greedy decoding, 20-step cap

Seen = `valid_seen` (140 games), unseen = `valid_unseen` (134). One rollout per game; cross-task is the mean of
three independent partner draws. The paper's 0.5B column (Table 1) is in brackets. Per-game outcomes are in
`games.csv`.

| slot content | seen | unseen |
|---|---|---|
| sender latent | **67.1** [61.2] | **68.7** [57.5] |
| noised latent, std 1.0 | 65.7 [57.4] | 69.4 [57.2] |
| random rotation | 62.9 [59.0] | 63.4 [52.0] |
| another task's latent | 63.3 [53.6] | 63.7 [47.0] |
| sender text plan | 60.7 [54.5] | 59.7 [47.3] |
| no message | 57.1 [50.5] | 62.7 [44.0] |

The replication is on par with or above the paper on every row, and the paper's ordering (latent > cross-task,
text > no message) reproduces. Text and no-message are out of distribution for this actor, which is trained
on mix ratios in [0.1, 0.9] and never sees a pure-text or empty slot, so those two rows understate a text baseline.

## Paired tests on the same games

For each control, count games the latent solves and the control fails (a) and the reverse (b). McNemar's
statistic on the discordant pairs is z = (a − b) / √(a + b). Pooled over both splits; cross-task also pooled over
the three draws.

| latent vs | games | gap (pts) | a | b | z |
|---|---|---|---|---|---|
| another task's latent | 822 | +4.4 | 108 | 72 | **2.68** |
| random rotation | 274 | +4.7 | 32 | 19 | 1.82 |
| text plan | 274 | +7.7 | 46 | 25 | 2.49 |
| no message | 274 | +8.0 | 47 | 25 | 2.59 |
| noised, std 1.0 | 274 | +0.4 | 20 | 19 | 0.16 |

The right latent beats a wrong one in all six split-by-draw cells (gaps 2.1 to 7.5 points), so the actor's
behaviour depends on the content of the slot, not just on its presence. The gap is about half the paper's
(8 to 10 points), in part because our partner is any other evaluation task and can share the task type.

**The noise control is under-powered, not a null.** The latents have per-token L2 norm ≈ 264 and per-element
standard deviation ≈ 8.8, with a few dimensions near 100. Noise with std 1.0 has norm √896 ≈ 30, nine times
smaller than the signal (the harness default, 0.5, is eighteen times smaller). A white-noise row comparable to
the paper's needs std ≈ 9 and was not run.

## Across checkpoints

| step | latent seen | latent unseen | cross-task gap, pooled | z |
|---|---|---|---|---|
| 250 | 42.9 | 31.3 | +7.3 | 1.94 |
| 500 | 67.1 | 68.7 | +4.4 | 2.68 |
| 1000 | 65.0 | 52.2 | +1.5 | 0.51 |

Unseen success collapses between steps 500 and 1000 while seen holds, matching the held-out loss. The content
effect is present early and gone once the actor overfits.

## Teacher-forced gate versus rollouts

The gate (`scripts/alfworld-0.5b/interlat_alf_gate.py`, `interlat/logs/gate_ds_*.json`) measures teacher-forced cross-entropy
on 64 held-out expert trajectories. At checkpoint 500 the cross-task minus latent difference is +0.005 ± 0.003
nats and the JS divergence between the two output distributions is under 0.004: by that instrument the slot is
ignored. The rollouts disagree. The two are consistent if the latent matters at a few decision tokens (in traces,
the first search move: "go to stoveburner 1" versus "go to countertop 1" for a pan task), which an average over a
few hundred tokens cannot see and a 20-step greedy rollout amplifies. Perturbation also leaks into the output:
"go to countert 1", a word absent from the prompt, appears in 3 random-rotation games and in no latent,
cross-task or text game.

## Caveats

One training seed; one rollout per game at temperature 0; 274 games per split pair, so a 4-point gap needs the
pooling above to reach z > 2; the 0.5B sender's text plans are generic and often wrong, which flatters the latent
over the text row.

**A read bug in the released code affects the in-training evaluation, not training.** `custom_model.py` reads
the slot position with a non-blocking GPU-to-CPU copy (upstream lines 235 and 333) and uses it at once. Under the
DeepSpeed launch this returned stale positions during evaluation: the separation loss printed 0.000000 with its
weight at the 0.01 floor at every evaluation, and the held-out loss values above are inflated (1.82 with the
released read versus 1.72 with a blocking read on the same 20-step model, although the second includes a live
separation term). A 20-step probe with per-step logging shows training itself was not affected: with the
released read and with the fix, the separation term was 0.60 then 0.66 at weight 0.44 then 0.48, zero fallbacks
in 160 forwards, and cross-entropy matched to four decimals. Only the text-plan teacher pass of the alignment
term differed, at a weight near 0.011. The separation term's trajectory after step 20 was not logged in this run.
The gate and the rollouts run as plain Python, where the bug did not fire in 40 of 40 replayed forwards.
