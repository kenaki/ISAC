#!/usr/bin/env bash
set -Eeuo pipefail

# Usage:
#   bash daniel/switch-gate/download_alfworld.sh \
#     /workspace/alfworld /workspace/alfworld-data

ROOT_DIR="${1:-$HOME/projects/alfworld}"
DATA_DIR="${2:-$HOME/.cache/alfworld}"

if [[ ! -d "$ROOT_DIR/.git" ]]; then
  mkdir -p "$(dirname "$ROOT_DIR")"
  git clone --depth 1 https://github.com/alfworld/alfworld.git "$ROOT_DIR"
fi

python -m pip install -e "${ROOT_DIR}[full]"
export ALFWORLD_DATA="$DATA_DIR"
mkdir -p "$ALFWORLD_DATA"

python "$ROOT_DIR/scripts/alfworld-download"

test -f "$ROOT_DIR/configs/base_config.yaml"
test -d "$ALFWORLD_DATA/json_2.1.1/train"
test -d "$ALFWORLD_DATA/json_2.1.1/valid_seen"
test -d "$ALFWORLD_DATA/json_2.1.1/valid_unseen"
test -f "$ALFWORLD_DATA/logic/alfred.pddl"

echo "ALFWorld source: $ROOT_DIR"
echo "ALFWorld data:   $ALFWORLD_DATA"
