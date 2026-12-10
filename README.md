# ISAC: Intelligent Switch for Agentic Communication

<!-- TODO: add the group members. -->

[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Models-kenak1%2FISAC-yellow)](https://huggingface.co/kenak1/ISAC)
[![Data on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Data-kenak1%2FISAC--data-yellow)](https://huggingface.co/datasets/kenak1/ISAC-data)

A text-vs-latent **switch gate** for agent networks, built on [Interlat](https://github.com/XiaoDu-flying/Interlat) (Du et al., ACL 2026). Interlat lets one agent send another its last-layer hidden states instead of text. ISAC asks whether a network that picks the channel per message, text or latent, beats always-text and always-latent. ECS 282G group project, UC Davis, fall 2026.

## Models, data and logs (Hugging Face)

The checkpoints and the large files are on Hugging Face, not in this repo.

| Repo | What |
|---|---|
| [`kenak1/ISAC`](https://huggingface.co/kenak1/ISAC) (model) | the four Qwen3-4B actors (ALFWorld latent and text, goal hidden; BIRD latent and text), plus `results/` and `logs/` |
| [`kenak1/ISAC-data`](https://huggingface.co/datasets/kenak1/ISAC-data) (dataset) | sender collections (plans and notes with their hidden states), training exports, rollout inputs, BIRD gate features |

For example, one checkpoint (about 8.4 GB) and the ALFWorld part of the data; `--include` picks folders, since the full repos are large:

```bash
hf download kenak1/ISAC --include "models/alfworld-4b-nogoal-latent-s1/checkpoint-500/*" --local-dir hf/ISAC
hf download kenak1/ISAC-data --repo-type dataset --include "alfworld/*" --local-dir hf/ISAC-data
```

Reading latent messages needs the Interlat model class (`interlat/core_training/hidden_model/custom_model.py`); plain `AutoModelForCausalLM` loads the language model only. The model card has the details.

## Layout

| Path | What |
|---|---|
| `interlat/` | our copy of the Interlat repo, taken at `66a89cb`, with our changes (listed in `NOTICE`): training switches in `core_training/`, rollout fixes in `eval/alfworld/eval_agent/` |
| `interlat/logs/`, `interlat/results_alfworld/`, `interlat/results_bird/` | training logs, and the raw rollout and scoring outputs per run |
| `scripts/alfworld/` | ALFWorld hidden-goal bench on Qwen3-4B: sender plans, training export, pod scripts, rollouts, oracle gate, learned gates, the 790 blind games, readback verifier and repair test. Start at its `README.md` |
| `scripts/bird/` | BIRD text-to-SQL bench on Qwen3-4B: sender notes and states, training export, pod scripts, scoring, gate features. Start at its `README.md` |
| `scripts/demo/` | a live web page that plays one ALFWorld game with the latent and the text actor side by side |
| `scripts/alfworld-0.5b/` | the earlier ALFWorld work on Qwen2.5-0.5B: eval-set builder, teacher-forced gate check, sampled label rollouts, the mock gate |
| `scripts/math-0.5b/` | the MATH replication on Qwen2.5-0.5B: training-set builder and eval (`interlat_math.py`), diagnostics (`interlat_debug.py`, `interlat_trace.py`, `weight_change_check.py`) |
| `scripts/spikes/` | one-off checks |
| `results/` | small summaries per bench: `alfworld-4b-gate/` (unseen games, blind games, gates, figures), `alfworld-4b-gate-seen/`, `bird-4b-gate/`, `alfworld-0.5b-gate/`, `alfworld-0.5b-ds/` (the 0.5B replication write-up), `math/` |
| `patches/` | the scripts that made the first training and data changes, kept as a record; a fresh clone does not need them |

Checkpoints, collected data and working docs are not in the repo.

## Quick start

```bash
git clone https://github.com/kenaki/ISAC.git && cd ISAC
```

The two current benches each have a README with the commands, the choices and the results: `scripts/alfworld/README.md` and `scripts/bird/README.md`. Everything runs from the Interlat root (`interlat/`).

The 0.5B MATH pass, from the Interlat root:

```bash
python data_collection/collect_data.py math --model_path Qwen/Qwen2.5-0.5B-Instruct --torch_dtype bfloat16 --mode train --subjects algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra precalculus --max_new_tokens 1024 --output_dir data/math_train
python ../scripts/math-0.5b/interlat_math.py build-train --hidden_data data/math_train --out data/math_train.json
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6 python core_training/train.py --model_name_or_path Qwen/Qwen2.5-0.5B --data_path data/math_train.json --hidden_data data/math_train --output_dir runs/math-0.5b --prepended_length 1024 --model_max_length 2880 --num_train_epochs 3 --gradient_accumulation_steps 8 --learning_rate 1e-5 --warmup_ratio 0.03 --eval_steps 500 --save_steps 500 --report_to none --dataloader_num_workers 0 --dataloader_pin_memory False
python ../scripts/math-0.5b/interlat_math.py eval --ckpt runs/math-0.5b --hidden_data data/math_test --template_model Qwen/Qwen2.5-0.5B --out results/math-0.5b --modes latent text crosstask nocomm
```

## Credits

This project would not exist without Interlat. The code under `interlat/` is theirs, under the Apache License 2.0, with our changes listed in `NOTICE`. Please cite them if you use any of this:

```bibtex
@article{du2025latent,
  title={Enabling Agents to Communicate Entirely in Latent Space},
  author={Du, Zhuoyun and Wang, Runze and Bai, Huiyu and Cao, Zouying and Zhu, Xiaoyong and Zheng, Bo and Chen, Wei and Ying, Haochao},
  journal={arXiv preprint arXiv:2511.09149},
  year={2025}
}
```

Also used: Qwen3 and Qwen2.5 (Qwen Team), ALFWorld (Shridhar et al., 2021) on TextWorld (Côté et al., 2018), the BIRD text-to-SQL benchmark (Li et al., 2023), the MATH dataset (Hendrycks et al., 2021), and the ETO expert trajectories (Song et al., 2024, `agent-eto/eto-sft-trajectory`). Related work: HyLaT (arXiv 2605.25421), SwiReasoning (2510.05069), Token Assorted (2502.03275), and the causal audit of latent channels (2607.26773).

## License

Apache License 2.0 for our code (`LICENSE`). Interlat keeps its own Apache 2.0 license inside `interlat/`. ALFWorld is MIT; BIRD questions and databases quoted in `interlat/logs/bird`, `interlat/results_bird` and `results/bird-4b-gate` stay under BIRD's CC BY-SA 4.0.
