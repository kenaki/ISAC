# Switch gate: negative result with the data in the repo

## Question

Can a small model, trained only on existing labels, decide per example whether the sender should pass its plan as text or as latent hidden states, and do better than always using the better fixed channel?

## Setup

- **Label.** D = latent_p − text_p, where each p is the share of the 4 repeats that channel's actor got right. The gate sends latent when its output is above 0.
- **Score.** Gain = gate win rate minus the better fixed channel, in points. That channel is text on BIRD and latent on ALFWorld.
- **Heads.** Four regressors of D (ridge variants, PCA 10 + ridge, MLP) and a logistic head for "latent wins". Variants with the latent-better cases weighted up were also tried.
- **Evaluation.** 5-fold cross-fitting grouped by database (BIRD) or by sender message (ALFWorld), 20 repeats. A 95% range comes from bootstrapping over groups. A shuffled-feature null (100 shuffles) gives p, the share of shuffles at least as good as the real gate.
- **Headroom.** The best possible gate, given the labels, beats the better fixed channel by +2.1 points on BIRD (range +0.8 to +3.6) and +3.7 on ALFWorld. Gate error bars are about ±1.7 (BIRD) and ±3.3 (ALFWorld), so even a perfect gate is barely distinguishable from the baseline.

## Results

No gate beat the better fixed channel or the shuffled-feature null.

| Dataset | Features | Result (gain vs better fixed channel) |
|---|---|---|
| BIRD 4B (424 q) | bge-small and Qwen3-Embedding-0.6B on question and hint | Loose ridge −4.4 to −6.0. Tuned heads collapse to always-text (+0.0). Weighted or balanced −6.6 to −9.4, sending 33–42% to latent. |
| BIRD 4B (439 q) | Sender's hidden state before writing its note (`h1_layers`, layers 9, 18, 27, 36) | −1.0 to +0.0. Every head collapses to always-text (0–3% sent to latent), so the gain is +0.0 against a null of about 0. |
| ALFWorld 4B (sampled) | Qwen3-Embedding-0.6B on goal, room text, plan | −0.4 to −1.8 vs always-latent, best p = 0.14 |
| ALFWorld 0.5B (274 games, 217 messages) | Sender hidden states: last prompt token, after the plan, both | −1.5 to +0.2, p 0.30–0.74 |

The 0.5B control compares the two text actors (cot42 vs cot43), which are the same channel run twice. It scores −0.3 and +0.2, the same range as the real gates.

## Why the gates don't work

- **Label noise is not the cause on BIRD.** D split-half reliability is 0.66 (0.80 using all 4 notes). On ALFWorld it is 0.34 (0.51), so noise does limit ALFWorld.
- **Not a database effect.** 0% of D variance is between databases, so grouping by database loses nothing.
- **Imbalance is real but not the cause.** 51% of BIRD questions are ties (both channels right or both wrong), 8% are latent-better (32 questions in 24 databases) and 41% are text-better. Dropping ties and weighting latent-better cases up did not help.
- **Not model capacity or embedder.** All four heads fail the same way, and bge-small and Qwen3 give the same answer.
- **Not the objective.** A two-head gate that predicts each channel's accuracy separately also gave no gain.
- **Statistical power is limited.** In a planted-signal check, a real signal needed a correlation of roughly 0.3–0.5 with D to be recovered. The headroom (+2.1 on BIRD) is about the size of the error bar.

The BIRD 4B sender states were the best remaining shot, since BIRD's labels are reliable (0.80). With only 8% of questions latent-better and no feature that separates them, every head learned to always send text. The most likely explanation is that question text, plan text and the sender states carry information about how hard an item is (AUROC 0.64–0.71 for "is this game won at all?") but little about which channel will do better.

## What was not tested

- **BIRD sender states after the note.** Only the pre-note state `h1_layers` was tested. `note_mean` and `note_last` (the state while writing, 1756 notes) are in the same file but were not used.
- **Other layers.** Only layers 9, 18, 27 and 36 of 37 were run.
- **ALFWorld 4B states.** They are in `kenak1/ISAC-data` (`alfworld/collect/full/states/`, 71 GB) but not downloaded.
- **ALFWorld 0.5B is a weak test.** The two channels are nearly tied there (latent 62.2%, text about 62%), so there is little preference to find.

## Files

- Label tables: `results/bird-4b-gate/label_table_val_text.csv` (424 rows with question and hint, recovered by content matching; 15 of 439 are indistinguishable and dropped), `results/alfworld-4b-gate-sampled/label_table.csv`, `results/alfworld-0.5b-gate/label_table_text.csv`
- States: `results/bird-4b-gate/features_val.npz` (from `kenak1/ISAC-data`, `bird/gate/`)
- Embeddings: `results/bird-4b-gate/{bge_small,qwen3_0p6b}.npz`, `results/alfworld-4b-gate-sampled/{bge_small*,qwen3_0p6b}.npz`
- Scripts: `scripts/bird/{gate_embeddings,gate_weighted,embed_text,embed_qwen,add_question_text}.py`, `scripts/alfworld/{gate_baselines,gate_heads,embed_text,embed_qwen}.py`, `scripts/alfworld-0.5b/gate_states.py`, `scripts/bird/gate_states.py`
