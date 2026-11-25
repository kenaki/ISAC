"""Weight-change check: did training move the trainable tensors away from their initialisation?

  python -m latcom.check_ckpt latcom/runs/stage1_lora_4b/step0050 [--init latcom/runs/stage1_lora_4b/step0000]
Compares <ckpt>/compressor.safetensors with the run's step0000/ (the initial trainable tensors that
train.py saves) and prints, per group (lora_A, lora_B, slots, sender_marks, sep): relative change
||x - x0|| / ||x0|| and the share of tensors that changed. LoRA B starts at zero, so for it the norm
itself is printed. No model is loaded.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file


def group(name):
    for g in ("lora_A", "lora_B", "slots", "sender_marks", "sep"):
        if g in name.split("."):
            return g
    return "other"


def compare(ckpt, init):
    a, b = load_file(str(Path(ckpt) / "compressor.safetensors")), load_file(str(Path(init) / "compressor.safetensors"))
    assert set(a) == set(b), "checkpoint and init hold different tensors"
    acc = defaultdict(lambda: dict(n=0, changed=0, d2=0.0, x02=0.0, x2=0.0))
    for k in a:
        x, x0 = a[k].float(), b[k].float()
        s = acc[group(k)]
        s["n"] += 1
        s["changed"] += int(not torch.equal(x, x0))
        s["d2"] += float((x - x0).pow(2).sum())
        s["x02"] += float(x0.pow(2).sum())
        s["x2"] += float(x.pow(2).sum())
    out = {}
    for g, s in sorted(acc.items()):
        out[g] = dict(tensors=s["n"], changed=s["changed"], norm=s["x2"] ** 0.5, init_norm=s["x02"] ** 0.5,
                      delta_norm=s["d2"] ** 0.5, rel_change=(s["d2"] / s["x02"]) ** 0.5 if s["x02"] else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--init", help="default: <run dir>/step0000")
    a = ap.parse_args()
    init = a.init or str(Path(a.ckpt).parent / "step0000")
    res = compare(a.ckpt, init)
    print(f"{a.ckpt} vs {init}")
    print(f"{'group':14s} {'tensors':>7s} {'changed':>7s} {'init norm':>10s} {'norm':>10s} {'|delta|':>10s} {'rel':>8s}")
    for g, r in res.items():
        rel = "-" if r["rel_change"] is None else f"{r['rel_change']:.4f}"
        print(f"{g:14s} {r['tensors']:7d} {r['changed']:7d} {r['init_norm']:10.4f} {r['norm']:10.4f} "
              f"{r['delta_norm']:10.4f} {rel:>8s}")
    ok = all(r["changed"] == r["tensors"] for g, r in res.items() if g in ("lora_A", "lora_B", "slots"))
    print("OK: LoRA A/B and slots all moved" if ok else "WARNING: some LoRA or slot tensors did not move")


if __name__ == "__main__":
    main()
