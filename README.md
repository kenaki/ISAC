# ISAC: Intelligent Switch for Agentic Communication

<!-- TODO: add the group members. -->

A text-vs-latent **switch gate** for agent networks, built on [Interlat](https://github.com/XiaoDu-flying/Interlat) (Du et al., ACL 2026). Interlat lets one agent send another its last-layer hidden states instead of text. We ask whether a network that picks the channel per message, text or latent, beats always-text and always-latent. ECS 282G group project, UC Davis, fall 2026.

**Status (2026-10-25).** Replicating Interlat at Qwen2.5-0.5B on a single DGX Spark. On MATH the latent channel carries nothing at this scale, in three trainings; the replication log is kept outside the repo for now. Along the way we found that the released `train.py`, launched without DeepSpeed, trains in pure bf16 and leaves most weights frozen (see `patches/patch_a_precision.py`). We are now replicating the one cell the paper reports at 0.5B, ALFWorld. The gate experiments start once a latent channel works.

## Layout

| Path | What |
|---|---|
| `interlat/` | the Interlat repo, unmodified, as a submodule pinned to `66a89cb` |
| `patches/` | every change we make to it: three one-line fixes for the Spark, **patch A** (fp32 master weights, always on), **patch B** (paper-faithful curriculum and loss weights, optional); `apply_spark_patches.sh` applies them in order |
| `scripts/` | `interlat_math.py` (training-set builder with MATH solutions as targets; latent-aware MATH eval with latent / text / crosstask / nocomm modes and a per-problem oracle gate), `interlat_debug.py` (teacher-forced diagnostics: CE per mode, junk-token mass, JS between modes), `interlat_trace.py` (one problem through every stage), `weight_change_check.py` (did the weights move?) |
| `results/` | eval summaries and diagnostics per run (small files only; data, checkpoints and logs stay on the machine) |

## Quick start

```bash
git clone --recurse-submodules https://github.com/kenaki/ISAC.git && cd ISAC
bash patches/apply_spark_patches.sh          # add --paper for patch B
```

The scripts take `--repo interlat` and otherwise run from the Interlat root. Environment notes (container, pip, ALFWorld install) and the full run logs are not published yet.

A MATH pass, from the Interlat root with patches applied:

```bash
python data_collection/collect_data.py math --model_path Qwen/Qwen2.5-0.5B-Instruct --torch_dtype bfloat16 --mode train --subjects algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra precalculus --max_new_tokens 1024 --output_dir data/math_train
python ../scripts/interlat_math.py build-train --hidden_data data/math_train --out data/math_train.json
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6 python core_training/train.py --model_name_or_path Qwen/Qwen2.5-0.5B --data_path data/math_train.json --hidden_data data/math_train --output_dir runs/math-0.5b --prepended_length 1024 --model_max_length 2880 --num_train_epochs 3 --gradient_accumulation_steps 8 --learning_rate 1e-5 --warmup_ratio 0.03 --eval_steps 500 --save_steps 500 --report_to none --dataloader_num_workers 0 --dataloader_pin_memory False
python ../scripts/interlat_math.py eval --ckpt runs/math-0.5b --hidden_data data/math_test --template_model Qwen/Qwen2.5-0.5B --out results/math-0.5b --modes latent text crosstask nocomm
```

## Results so far (MATH, Qwen2.5-0.5B actor and sender, 50 test problems)

| Actor | latent | crosstask | nocomm | text | note |
|---|---|---|---|---|---|
| released code, as launched (pure bf16) | 4% | 0% | 4% | 20% | 85–100% of base weights never changed |
| + patch A (fp32 master weights) | 4% | 6% | 16% | 18% | latents act as noise; crosstask ≈ latent |
| + patch B (paper objective) | 8% | 8% | 6% | 6% | actor ignores the slot: JS(latent, crosstask) = 0.002 nats |

The paper reports MATH only at 7B (36.9% vs 33.3% no-comm) and 0.5B only on ALFWorld (61.2 / 57.5 seen / unseen vs 50.5 / 44.0).

## Credits

This project would not exist without Interlat. The code under `interlat/` is theirs, unmodified, under the Apache License 2.0; our patches are listed in `NOTICE` and `patches/`. Please cite them if you use any of this:

```bibtex
@article{du2025latent,
  title={Enabling Agents to Communicate Entirely in Latent Space},
  author={Du, Zhuoyun and Wang, Runze and Bai, Huiyu and Cao, Zouying and Zhu, Xiaoyong and Zheng, Bo and Chen, Wei and Ying, Haochao},
  journal={arXiv preprint arXiv:2511.09149},
  year={2025}
}
```

Also used: the MATH dataset (Hendrycks et al., 2021), ALFWorld (Shridhar et al., 2021) on TextWorld (Côté et al., 2018), the ETO expert trajectories (Song et al., 2024, `agent-eto/eto-sft-trajectory`), and Qwen2.5 (Qwen Team, 2024). Related work we position against: HyLaT (arXiv 2605.25421), SwiReasoning (2510.05069), Token Assorted (2502.03275), and the causal audit of latent channels (2607.26773).

## License

Apache License 2.0 for our code (`LICENSE`). Interlat keeps its own Apache 2.0 license inside `interlat/`.
