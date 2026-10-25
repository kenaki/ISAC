"""Run A patch: fp32 master weights for core_training/train.py (released code otherwise unchanged).

The repo loads the model in bf16 and force-converts every parameter to bf16, then trains without
DeepSpeed. An AdamW step of ~1e-5 is below half a bf16 rounding step for most weights, so the
update is discarded (measured on runs/math-0.5b: 75% of a typical layer's entries could not move,
RMSNorm weights changed 0.0%). Keep the weights in fp32 and let the Trainer's bf16 autocast do the
mixed precision, which is what DeepSpeed did for the paper's runs.

Also passes --resume_from_checkpoint through to trainer.train().

    python patch_a_precision.py            # apply (idempotent)
    python patch_a_precision.py --check    # only verify the anchors exist
"""

import sys
from pathlib import Path

PATH = Path("core_training/train.py")

EDITS = [
    (
        '        attn_implementation="sdpa",\n        torch_dtype=torch.bfloat16\n',
        '        attn_implementation="sdpa",\n        torch_dtype=torch.float32  # fp32 master weights (patch A)\n',
    ),
    (
        "    safe_to_bfloat16(base_model)\n",
        "    # patch A: keep fp32 weights; Trainer bf16 autocast handles mixed precision\n",
    ),
    (
        '    print("🔧 Safely converting model to bfloat16...")\n    safe_to_bfloat16(model)\n'
        '    print("✅ Model dtype conversion completed, parameter types preserved")\n',
        "    # patch A: no bf16 conversion of the model or adapter\n",
    ),
    (
        "    trainer.train()\n",
        "    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)\n",
    ),
]


def main():
    check = "--check" in sys.argv
    src = PATH.read_text()
    applied, missing = 0, []
    for old, new in EDITS:
        if new in src:
            applied += 1
        elif old in src:
            if not check:
                src = src.replace(old, new, 1)
            applied += 1
        else:
            missing.append(old.splitlines()[0])
    if missing:
        sys.exit(f"anchors not found in {PATH}: {missing}")
    if not check:
        PATH.write_text(src)
    print(f"patch A: {applied}/{len(EDITS)} edits {'present/ready' if check else 'applied'} in {PATH}")


if __name__ == "__main__":
    main()
