"""Baseline summary (chunk 1) and the pivot table (chunk 6).

  python -m latcom.summarize                              # 4B: baselines JSON + results/latcom/pivot-table.md
  python -m latcom.summarize --pivot_dir latcom/runs/smoke/pivot --baselines_dir latcom/runs/smoke/baselines \
      --out latcom/runs/smoke/pivot-table.md --baselines_out latcom/runs/smoke/baselines.json
Reads <pivot_dir>/<arm>.jsonl (eval_pivot) and <baselines_dir>/<model-tag>/<method>.jsonl (run_baselines).
QA results are reported on every held-out row and on the rows not used to pick the checkpoint
(train.py selects on the first `n_select` eval rows). Paired tests use common.paired_z on the ids both
arms share; ΔJ = J(arm) - J(slots right), mean ± SE over the same ids. Missing arms show as pending.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from latcom.common import paired_z, read_jsonl
from latcom.eval_pivot import GSM_SLOTS, qa_arms, write_oracle

PAPER = {"text_mas": 89.40, "latent_mas": 88.10}   # LatentMAS paper, Qwen3-4B, GSM8K
PAPER_STAGE1 = 80.06                               # LatCom Table: Stage 1 only, Qwen3-4B, GSM8K
SHIFTS = [1, 7, 53]
MSG = dict(alone="—", text="sender text, tokens", gold="gold paragraphs, tokens", raw_right="own Z, vectors",
           raw_wrong="Z of row i−1, vectors", slots_right="slots, vectors")


def acc_se(correct):
    n = len(correct)
    p = sum(map(bool, correct)) / n
    return 100 * p, 100 * math.sqrt(p * (1 - p) / n)


def mean_se(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0


def baselines(run_dir, out=None):
    """Accuracy ± SE per model tag and method (chunk 1); also written to `out` as JSON."""
    res = {}
    for mdir in sorted(p for p in Path(run_dir).iterdir() if p.is_dir()) if Path(run_dir).exists() else []:
        for f in sorted(mdir.glob("*.jsonl")):
            rows = read_jsonl(f)
            if not rows:
                continue
            a, se = acc_se([r["correct"] for r in rows])
            res.setdefault(mdir.name, {})[f.stem] = dict(
                n=len(rows), acc=round(a, 2), se=round(se, 2), paper=PAPER.get(f.stem),
                mean_out_tokens=round(float(np.mean([r["out_tokens"] for r in rows])), 1))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    return res


def load_arms(pivot_dir, names):
    return {a: {r["id"]: r for r in read_jsonl(Path(pivot_dir) / f"{a}.jsonl")} for a in names}


def paired(arms, a, b, ids=None):
    """paired_z of arm a vs arm b (and ΔJ = J(b) - J(a)) on the ids both have (∩ ids); None if empty."""
    common = [i for i in arms[a] if i in arms[b] and (ids is None or i in ids)]
    if not common:
        return None
    z = paired_z([arms[a][i]["correct"] for i in common], [arms[b][i]["correct"] for i in common])
    return dict(z, n=len(common), dJ=mean_se([arms[b][i]["J"] - arms[a][i]["J"] for i in common]))


def pooled(arms, right, wrongs, ids=None):
    """Right vs every wrong arm, pairs concatenated (each question counted once per shift)."""
    a, b, dj = [], [], []
    for w in wrongs:
        for i in arms[right]:
            if i in arms[w] and (ids is None or i in ids):
                a.append(arms[right][i]["correct"])
                b.append(arms[w][i]["correct"])
                dj.append(arms[w][i]["J"] - arms[right][i]["J"])
    if not a:
        return None
    return dict(paired_z(a, b), n=len(a), dJ=mean_se(dj))


def fmt_acc(recs):
    if not recs:
        return "—"
    a, se = acc_se([r["correct"] for r in recs])
    return f"{a:.1f} ± {se:.1f} ({sum(r['correct'] for r in recs)}/{len(recs)})"


def fmt_z(p):
    return "—" if p is None else f"{p['a_only']}/{p['b_only']}, z = {p['z']:+.2f}"


def fmt_dj(p):
    return "—" if p is None else f"{p['dJ'][0]:+.3f} ± {p['dJ'][1]:.3f}"


def qa_table(arms, rest, shifts):
    names = qa_arms(shifts)
    lines = ["| Arm | Message | Acc. all (%) | Acc. held out (%) | Mean J | Slots right vs arm: "
             "right-only/arm-only, z (all · held out) | ΔJ vs slots right (all) |",
             "|---|---|---|---|---|---|---|"]
    for a in names + ["slots_wrong_pooled"]:
        if a == "slots_wrong_pooled":
            wr = [w for w in names if w.startswith("slots_wrong") and arms[w]]
            if len(wr) < 2:
                continue
            pa, pr = pooled(arms, "slots_right", wr), pooled(arms, "slots_right", wr, rest)
            lines.append(f"| slots wrong, pooled ({len(wr)} shifts) | | | | | {fmt_z(pa)} · {fmt_z(pr)} | "
                         f"{fmt_dj(pa)} |")
            continue
        recs = list(arms[a].values())
        msg = MSG.get(a, f"slots of row i−{a.rsplit('_s', 1)[-1]}, vectors")
        if not recs:
            lines.append(f"| {a} | {msg} | pending | pending | | | |")
            continue
        size = float(np.mean([r["msg_size"] for r in recs]))
        J = mean_se([r["J"] for r in recs])
        held = [r for i, r in arms[a].items() if i in rest]
        cmp = a != "slots_right" and bool(arms["slots_right"])
        pa = paired(arms, "slots_right", a) if cmp else None
        pr = paired(arms, "slots_right", a, rest) if cmp else None
        lines.append(f"| {a} | {msg} ({size:.0f}) | {fmt_acc(recs)} | {fmt_acc(held)} | {J[0]:.3f} ± {J[1]:.3f} | "
                     f"{fmt_z(pa) + ' · ' + fmt_z(pr) if cmp else '—'} | {fmt_dj(pa) if cmp else '—'} |")
    return lines


def gsm_table(arms, base):
    lines = ["| Arm | Model | n | Acc. (%) | Paper | Mean out tokens |", "|---|---|---|---|---|---|"]
    for tag, ms in base.items():
        for m, v in ms.items():
            lines.append(f"| {m} (chunk 1) | {tag} | {v['n']} | {v['acc']:.1f} ± {v['se']:.1f} | "
                         f"{v['paper'] if v['paper'] else '—'} | {v['mean_out_tokens']:.0f} |")
    for a in ["gsm_alone"] + GSM_SLOTS:
        recs = list(arms[a].values())
        paper = PAPER_STAGE1 if a.endswith("right") else "—"
        if not recs:
            lines.append(f"| {a} | Base receiver{'' if a == 'gsm_alone' else ' + compressor'} | pending | | {paper} | |")
            continue
        out = float(np.mean([r["out_tokens"] for r in recs]))
        lines.append(f"| {a} | Base receiver{'' if a == 'gsm_alone' else ' + compressor'} | {len(recs)} | "
                     f"{fmt_acc(recs)} | {paper} | {out:.0f} |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pivot_dir", default="latcom/runs/pivot_4b")
    ap.add_argument("--baselines_dir", default="latcom/runs/baselines_4b")
    ap.add_argument("--qa_dir", default="latcom/data/paper/qa")
    ap.add_argument("--eval_split", default="dev")
    ap.add_argument("--n_select", type=int, default=64, help="first N eval rows picked the checkpoint")
    ap.add_argument("--shifts", default="1,7,53")
    ap.add_argument("--z_crit", type=float, default=1.96)
    ap.add_argument("--out", default="results/latcom/pivot-table.md")
    ap.add_argument("--baselines_out", default="results/latcom/baselines_gsm8k300.json")
    a = ap.parse_args(argv)
    shifts = [int(s) for s in a.shifts.split(",")]
    base = baselines(a.baselines_dir, a.baselines_out)
    for tag, ms in base.items():
        for m, v in ms.items():
            print(f"{tag:16s} {m:11s} n={v['n']:3d} acc={v['acc']:.1f} +- {v['se']:.1f}  paper={v['paper']}")
    arms = load_arms(a.pivot_dir, qa_arms(shifts) + ["gsm_alone"] + GSM_SLOTS)
    if Path(a.pivot_dir).exists():
        write_oracle(a.pivot_dir)
    eval_ids = [r["id"] for r in read_jsonl(Path(a.qa_dir) / f"{a.eval_split}.jsonl")]
    rest = set(eval_ids[a.n_select:])
    n_all = max((len(v) for k, v in arms.items() if k in qa_arms(shifts)), default=0)
    n_rest = max((sum(i in rest for i in v) for k, v in arms.items() if k in qa_arms(shifts)), default=0)

    L = ["# LatCom Stage 1 pivot table (Qwen3-4B-Base, LoRA compressor)", "",
         f"**(a) Held-out split-evidence HotpotQA** ({n_all} questions; held out = the {n_rest} not used to "
         f"pick the checkpoint)", ""]
    L += qa_table(arms, rest, shifts)
    gold, alone = arms["gold"].values(), arms["alone"].values()
    L += ["", "The set is filtered so the receiver is wrong alone and right with the gold paragraphs as text "
          f"(here alone {fmt_acc(list(alone))} %, gold {fmt_acc(list(gold))} %); match = normalised answer in the "
          "output, 64 new tokens. The paired column tests slots right against each row (common.paired_z on "
          "match); ΔJ = J(row) − J(slots right) in nats per target token, positive when the right slots make "
          "the target likelier.", ""]

    L += ["**(b) GSM8K-300** (chunk 1's subset; judger prompt, greedy, 2048 new tokens)", ""]
    L += gsm_table(arms, base)
    gz = [(n, paired(arms, f"gsm{n}_right", f"gsm{n}_wrong")) for n in (1, 3)]
    L += ["", "Paper 80.06 = LatCom Stage 1 only at 4B (sender setup unstated, so one and three senders are both "
          "run). Right vs wrong slots, paired: " + "; ".join(
              f"{n} sender{'s' if n > 1 else ''} {fmt_z(p) if p else 'pending'}" for n, p in gz) + ".", ""]

    wr = [f"slots_wrong_s{k}" for k in shifts if arms[f"slots_wrong_s{k}"]]
    p_all = pooled(arms, "slots_right", wr) if arms["slots_right"] and wr else None
    if p_all is None:
        L.append("**Pivot rule:** pending (slot arms not run yet).")
    else:
        p_rest = pooled(arms, "slots_right", wr, rest)
        go = p_all["z"] >= a.z_crit
        L.append(f"**Pivot rule:** right slots {'beat' if go else 'do not beat'} wrong-question slots on held-out "
                 f"split-evidence questions (match, pooled over shifts {', '.join(k.rsplit('_s', 1)[1] for k in wr)}: "
                 f"z = {p_all['z']:+.2f} on all {n_all}, {p_rest['z'] if p_rest else float('nan'):+.2f} on the "
                 f"{n_rest} held out; threshold z ≥ {a.z_crit}; ΔJ {fmt_dj(p_all)}), so "
                 f"**{'continue to Stage 2 and the gate' if go else 'pivot'}**.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
