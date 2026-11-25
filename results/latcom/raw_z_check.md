# Raw-Z check (Qwen/Qwen3-4B-Base, 200 held-out HotpotQA questions, no training)

| Arm | Prefix | Mean J (nats/token) ± SE | Match acc. ± SE |
|---|---|---|---|
| none | — | 1.786 ± 0.034 | 1.5 ± 0.9 % |
| right_z | own trajectory, 40 vectors | 2.479 ± 0.056 | 1.5 ± 0.9 % |
| wrong_z | trajectory of row i−1 | 2.519 ± 0.059 | 2.5 ± 1.1 % |
| gold_text | — (gold paragraphs as text) | 0.395 ± 0.009 | 100.0 ± 0.0 % |

Right vs wrong Z, paired: J(wrong) − J(right) = +0.040 ± 0.053 nats/token; match right-only 0, wrong-only 2, z = -1.41. Right Z vs none: J(none) − J(right) = -0.693 ± 0.038; match z = +0.00.

The frozen 4B-Base receiver does not read the raw 40-vector trajectory: placing it before the prompt raises J by 0.69 nats/token over no prefix, and the right trajectory is no better than another question's (+0.04 ± 0.05 nats, match 3 vs 5 of 200), while the same evidence as text solves every question. So any content the slots carry after Stage 1 has to be put there by the compressor; this check is reported, not a gate (Decision 14).

Sanity: `none` 3/200 and `gold_text` 200/200 match the eval filter (0 and 300/300 by construction); the 3 flips come from the inputs_embeds path and batch makeup under bf16. Trajectories: 4B eval cache, gold paragraphs + question, one sender.
