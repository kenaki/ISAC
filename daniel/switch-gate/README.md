# Switch-gate oracle dataset

This folder creates live ALFWorld labels for a later switch gate. Each JSONL
record contains the requested fields:

```text
text_answer, text_correctness, latent_answer, latent_correctness
```

It also stores plans and complete traces so failed choices can be diagnosed.

The current evaluator expects three model artifacts:

1. `--reasoning-model`: model that produces a plan and hidden states.
2. `--actor-model`: frozen actor model.
3. `--adapter`: directory containing `adapter.pt` and `config.json`.

If your teammate's Hugging Face upload is a custom Interlat wrapper rather than
these three standard artifacts, provide its model IDs/files before using this
script; the wrapper's latent insertion API must be adapted separately.

## Install ALFWorld

```bash
bash daniel/switch-gate/download_alfworld.sh \
  "$HOME/projects/alfworld" \
  "$HOME/.cache/alfworld"
```

The official repository supplies `configs/base_config.yaml`; the download
command supplies the JSON/PDDL data.

## One-game smoke test

```bash
export ALFWORLD_ROOT="$HOME/projects/alfworld"
export ALFWORLD_DATA="$HOME/.cache/alfworld"

python daniel/switch-gate/oracle_dataset.py \
  --reasoning-model YOUR_REASONING_HF_ID_OR_PATH \
  --actor-model YOUR_ACTOR_HF_ID_OR_PATH \
  --adapter YOUR_ADAPTER_DIRECTORY \
  --split dev \
  --max-games 1 \
  --alfworld-data "$ALFWORLD_DATA" \
  --alfworld-config "$ALFWORLD_ROOT/configs/base_config.yaml" \
  --alfworld-cache "$ALFWORLD_DATA" \
  --output "$HOME/switch_gate_oracle_dev_smoke.jsonl"
```

## Full development oracle

```bash
python daniel/switch-gate/oracle_dataset.py \
  --reasoning-model YOUR_REASONING_HF_ID_OR_PATH \
  --actor-model YOUR_ACTOR_HF_ID_OR_PATH \
  --adapter YOUR_ADAPTER_DIRECTORY \
  --split dev \
  --max-games 140 \
  --alfworld-data "$ALFWORLD_DATA" \
  --alfworld-config "$ALFWORLD_ROOT/configs/base_config.yaml" \
  --alfworld-cache "$ALFWORLD_DATA" \
  --output "$HOME/switch_gate_oracle_dev.jsonl"
```

Run the test split only after the smoke/development run works:

```bash
python daniel/switch-gate/oracle_dataset.py \
  --reasoning-model YOUR_REASONING_HF_ID_OR_PATH \
  --actor-model YOUR_ACTOR_HF_ID_OR_PATH \
  --adapter YOUR_ADAPTER_DIRECTORY \
  --split test \
  --max-games 134 \
  --alfworld-data "$ALFWORLD_DATA" \
  --alfworld-config "$ALFWORLD_ROOT/configs/base_config.yaml" \
  --alfworld-cache "$ALFWORLD_DATA" \
  --output "$HOME/switch_gate_oracle_test.jsonl"
```
