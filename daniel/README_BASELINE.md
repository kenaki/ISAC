# Llama ALFWorld baseline

This is a deliberately small, model-family-neutral baseline. It does not use the old Qwen-specific Interlat evaluator.

1. `prepare_alfworld_data.py` converts trajectory data into planner and actor examples.
2. `train_sft.py --role reasoning` trains the reasoning/planner model.
3. `train_sft.py --role actor` trains the actor on action/response targets.
4. `collect_reasoning_hidden.py` runs the reasoning model and saves one last-layer vector per generated token.
5. `train_latent_adapter.py` freezes the actor and trains only an adapter from reasoning hidden states to actor embeddings.
6. `eval_alfworld_baseline.py` evaluates ordinary text and latent modes on held-out trajectory examples.

The launcher defaults to your RunPod layout:

- input demonstrations: `/root/projects/ISAC/interlat/data/datasets/alfworld_dataset.json`
- models/checkpoints: `/workspace/checkpoints/alfworld_llama_baseline`
- hidden-state data: `/workspace/datasets/hidden_states/alfworld_llama_baseline`
- Hugging Face cache: `/workspace/huggingface-cache`
- ALFWorld cache: `/root/.cache/alfworld`

It deliberately does not use the previous `/workspace/checkpoints/isac_alfworld_llama32_full` checkpoint or `/workspace/datasets/hidden_states/alfworld_llama32_full/hf_dataset` dataset.

Run `bash daniel/run_baseline.sh --fresh` for a clean run. Override `MODEL`, `RAW_DATA`, `OUT`, or `DATA_OUT` if needed.

## Exact RunPod commands

From the container containing this repository:

```bash
cd /root/projects/ISAC
source /workspace/venvs/interlat/bin/activate   # use your actual venv if different
export HF_TOKEN=...                              # needed for gated Meta-Llama models
python -m pip install -r interlat/requirements.txt
python -m pip install transformers datasets accelerate sentencepiece
chmod +x daniel/*.sh daniel/*.py
```

Check the input paths before starting:

```bash
test -f /root/projects/ISAC/interlat/data/datasets/alfworld_dataset.json
test -d /root/.cache/alfworld
```

Start completely fresh:

```bash
export MODEL=meta-llama/Llama-3.2-3B-Instruct
export RAW_DATA=/root/projects/ISAC/interlat/data/datasets/alfworld_dataset.json
export OUT=/workspace/checkpoints/alfworld_llama_baseline
export DATA_OUT=/workspace/datasets/hidden_states/alfworld_llama_baseline
export ALFWORLD_CACHE_PATH=/root/.cache/alfworld
export HF_HOME=/workspace/huggingface-cache
bash daniel/run_baseline.sh --fresh
```

The stages run in this order:

```text
/workspace/datasets/hidden_states/alfworld_llama_baseline/reasoning.jsonl
/workspace/checkpoints/alfworld_llama_baseline/reasoning/
/workspace/checkpoints/alfworld_llama_baseline/actor/
/workspace/datasets/hidden_states/alfworld_llama_baseline/hidden.jsonl
/workspace/checkpoints/alfworld_llama_baseline/adapter/
/workspace/checkpoints/alfworld_llama_baseline/eval_text.jsonl
/workspace/checkpoints/alfworld_llama_baseline/eval_latent.jsonl
```

To run one stage manually, use:

```bash
python daniel/prepare_alfworld_data.py \
  --input /root/projects/ISAC/interlat/data/datasets/alfworld_dataset.json \
  --out-dir /workspace/datasets/hidden_states/alfworld_llama_baseline

python daniel/train_sft.py --role reasoning \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --data /workspace/datasets/hidden_states/alfworld_llama_baseline/reasoning.jsonl \
  --output /workspace/checkpoints/alfworld_llama_baseline/reasoning

python daniel/train_sft.py --role actor \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --data /workspace/datasets/hidden_states/alfworld_llama_baseline/actor.jsonl \
  --output /workspace/checkpoints/alfworld_llama_baseline/actor

python daniel/collect_reasoning_hidden.py \
  --model /workspace/checkpoints/alfworld_llama_baseline/reasoning \
  --data /workspace/datasets/hidden_states/alfworld_llama_baseline/reasoning.jsonl \
  --output /workspace/datasets/hidden_states/alfworld_llama_baseline/hidden.jsonl

python daniel/train_latent_adapter.py \
  --actor /workspace/checkpoints/alfworld_llama_baseline/actor \
  --hidden-data /workspace/datasets/hidden_states/alfworld_llama_baseline/hidden.jsonl \
  --actor-data /workspace/datasets/hidden_states/alfworld_llama_baseline/actor.jsonl \
  --output /workspace/checkpoints/alfworld_llama_baseline/adapter
```

The current evaluator is an offline trajectory evaluator. It uses the demonstration records and does not yet step the live ALFWorld environment. The `/root/.cache/alfworld` path is reserved for the next interactive rollout stage.

## Correct the completed offline evaluation

The first run's `exact: 0.0` should not be treated as a model score. Re-run the evaluator after the mask/scoring fix:

```bash
python daniel/eval_alfworld_baseline.py \
  --actor /workspace/checkpoints/alfworld_llama_baseline/actor \
  --data /workspace/datasets/hidden_states/alfworld_llama_baseline/actor.jsonl \
  --mode text \
  --output /workspace/checkpoints/alfworld_llama_baseline/eval_text_fixed.jsonl

python daniel/eval_alfworld_baseline.py \
  --actor /workspace/checkpoints/alfworld_llama_baseline/actor \
  --data /workspace/datasets/hidden_states/alfworld_llama_baseline/actor.jsonl \
  --mode latent \
  --hidden-data /workspace/datasets/hidden_states/alfworld_llama_baseline/hidden.jsonl \
  --adapter /workspace/checkpoints/alfworld_llama_baseline/adapter \
  --output /workspace/checkpoints/alfworld_llama_baseline/eval_latent_fixed.jsonl

python daniel/inspect_baseline_outputs.py \
  /workspace/checkpoints/alfworld_llama_baseline/eval_text_fixed.jsonl \
  /workspace/checkpoints/alfworld_llama_baseline/eval_latent_fixed.jsonl
```

## Next objective: real ALFWorld rollout

After the offline outputs look sensible, run actual environment evaluation on the development split:

```bash
python daniel/eval_alfworld_interactive.py \
  --reasoning /workspace/checkpoints/alfworld_llama_baseline/reasoning \
  --actor /workspace/checkpoints/alfworld_llama_baseline/actor \
  --mode text --split dev --max-games 20 --max-steps 20 \
  --alfworld-cache /root/.cache/alfworld \
  --alfworld-data /workspace/alfworld-data \
  --alfworld-config /workspace/alfworld/configs/base_config.yaml \
  --output /workspace/checkpoints/alfworld_llama_baseline/interactive_text_dev.jsonl

python daniel/eval_alfworld_interactive.py \
  --reasoning /workspace/checkpoints/alfworld_llama_baseline/reasoning \
  --actor /workspace/checkpoints/alfworld_llama_baseline/actor \
  --adapter /workspace/checkpoints/alfworld_llama_baseline/adapter \
  --mode latent --split dev --max-games 20 --max-steps 20 \
  --alfworld-cache /root/.cache/alfworld \
  --alfworld-data /workspace/alfworld-data \
  --alfworld-config /workspace/alfworld/configs/base_config.yaml \
  --output /workspace/checkpoints/alfworld_llama_baseline/interactive_latent_dev.jsonl
```

`--alfworld-data` is the downloaded data directory; `--alfworld-config` is the
official source-repository config file. They are intentionally separate.

```bash
--alfworld-data /path/to/directory/containing/base_config.yaml
```

The input records may be JSON, JSONL, or an object containing `data`/`records`. Each record should contain `task` plus either `conversations`/`messages`, or explicit `plan` and `action`/`target` fields. The normalized actor target is the final assistant message; the normalized reasoning target is the first assistant message.

This baseline is offline trajectory evaluation. A true interactive ALFWorld score still needs a rollout adapter that connects the generated action to the ALFWorld environment; it should reuse the same actor/adapter loading code rather than the legacy Qwen-specific `hidden_agent.py`.
