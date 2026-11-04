#!/usr/bin/env bash
# Apply every change we make to the Interlat checkout, in order. Run from the ISAC root:
#   bash patches/apply_spark_patches.sh            # sdpa + save fix + prefetch + patch A (fp32 master weights)
#   bash patches/apply_spark_patches.sh --paper    # also patch B (paper-faithful curriculum and loss weights)
#   bash patches/apply_spark_patches.sh --final    # B plus patch C (the final-run objective, docs/patch-c-spec.md)
# Idempotent. Undo everything with: git -C interlat checkout . && git -C interlat clean -fd
set -euo pipefail
cd "$(dirname "$0")/../interlat"

# 1. No FlashAttention-2 build for the DGX Spark (sm_121): use SDPA, same math.
sed -i.bak 's/"flash_attention_2"/"sdpa"/' core_training/train.py compression_training/compress.py && rm -f core_training/train.py.bak compression_training/compress.py.bak

# 2. Repo bug: with --torch_dtype bfloat16 the collector calls .numpy() on a bf16 tensor, crashes, then saves 0 rows.
sed -i.bak 's/hidden_state\.cpu()\.numpy()/hidden_state.float().cpu().numpy()/' data_collection/math_collection.py data_collection/alfworld_collection.py && rm -f data_collection/math_collection.py.bak data_collection/alfworld_collection.py.bak

# 3. Let training run with --dataloader_num_workers 0 (with 2 workers it dies with "Too many open files").
sed -i.bak 's/dataloader_prefetch_factor: int = field(default=2)/dataloader_prefetch_factor: int = field(default=None)/' core_training/arguments.py && rm -f core_training/arguments.py.bak

# 4. Patch A: fp32 master weights. Bare train.py trains in pure bf16 and most weights never update (docs/replication-log.md §11.2).
python ../patches/patch_a_precision.py

# 5. Patch B (optional): the paper's §3.2 curriculum order, r in {0..1}, lambda ranges, shared mix ratios.
if [[ "${1:-}" == "--paper" || "${1:-}" == "--final" ]]; then
  python ../patches/patch_b_paper.py
fi

# 6. Patch C (optional, needs B): paper-form L_align, lambda_align 1.0, CE margin with gradient through the
#    negative pass, per-term loss logging. Runs its self-test after applying.
if [[ "${1:-}" == "--final" ]]; then
  python ../patches/patch_c_final.py
fi

git status --short
