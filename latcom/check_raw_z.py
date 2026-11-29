"""Raw-Z check (no training): does the frozen receiver read the uncompressed 40-vector sender trajectory?

  python -m latcom.check_raw_z --config latcom/configs/paper/data.yaml
Held-out rows (<qa_dir>/<eval_split>.jsonl; filtered: receiver wrong alone, right with the information). Arms:
  none       receiver alone
  right_z    the example's own trajectory as prefix
  wrong_z    the trajectory of the example `wrong_shift` places earlier (same question and target)
  gold_text  gold paragraphs as text in the prompt (ceiling)
Per arm: mean J on the example's target and match accuracy (greedy, `max_new_tokens`). Paired right vs
wrong: J difference (mean, SE) and common.paired_z on match. Trajectories come from the cache
(cache_traj --split <eval_split>) when present, else are computed here.
Writes <results>.md and <results>.json.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from latcom import data_qa, lmas
from latcom.cache_traj import load_traj, sender_prompts, traj_paths
from latcom.common import load_section, paired_z, read_jsonl
from latcom.receiver import Receiver
from latcom.sender import rollout

ARMS = ["none", "right_z", "wrong_z", "gold_text"]


def mean_se(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--subset", type=int, help="number of eval rows (default n_check)")
    ap.add_argument("--results")
    a = ap.parse_args()
    cfg = load_section(a.config, "data", dict(model=a.model, n_check=a.subset, results=a.results))
    split = cfg.get("eval_split", "dev")
    rows = read_jsonl(Path(cfg.get("qa_dir", "latcom/data/paper/qa")) / f"{split}.jsonl")[:cfg.get("n_check", 200)]
    n, bs, mnt = len(rows), cfg.get("check_batch_size", 8), cfg.get("max_new_tokens", 64)
    ids = [r["id"] for r in rows]

    wrapper, _ = lmas.load_wrapper(cfg["model"])
    if traj_paths(cfg, split)[0].exists():
        arr, zrow = load_traj(cfg, split)
        Z = torch.from_numpy(np.stack([arr[zrow[i]] for i in ids]))
        source = str(traj_paths(cfg, split)[0])
    else:
        Z = torch.cat([rollout(wrapper, sender_prompts(rows[i:i + 32]), steps=cfg.get("latent_steps", 40)).cpu()
                       for i in range(0, n, 32)])
        source = "computed on the fly"
    shift = cfg.get("wrong_shift", 1)
    wrong = [(i - shift) % n for i in range(n)]  # row i gets the trajectory of row i - shift

    gold = {r["question"]: r["gold"] for r in rows}
    recv = Receiver(wrapper)
    recv_text = Receiver(wrapper, prompt_fn=lambda q: data_qa.receiver_messages(q, gold[q]))
    res = {arm: dict(J=[], correct=[], pred=[]) for arm in ARMS}
    for s in range(0, n, bs):
        b = rows[s:s + bs]
        qs, tg = [r["question"] for r in b], [r["target"] for r in b]
        zr = Z[s:s + bs].cuda()
        zw = Z[wrong[s:s + bs]].cuda()
        for arm, rcv, prefix in [("none", recv, None), ("right_z", recv, zr), ("wrong_z", recv, zw),
                                 ("gold_text", recv_text, None)]:
            with torch.no_grad():
                J = rcv.loss(prefix, qs, tg)
            preds = rcv.generate(prefix, qs, max_new_tokens=mnt)
            res[arm]["J"] += J.tolist()
            res[arm]["pred"] += preds
            res[arm]["correct"] += [data_qa.match(r["answer"], p, r.get("aliases", ())) for r, p in zip(b, preds)]
        print(f"[{s + len(b)}/{n}] " + "  ".join(f"{k} J {np.mean(v['J']):.3f} acc {np.mean(v['correct']):.3f}"
                                                for k, v in res.items()), flush=True)

    summary = {arm: dict(J=mean_se(v["J"]), acc=mean_se(v["correct"])) for arm, v in res.items()}
    dJ = mean_se(np.array(res["wrong_z"]["J"]) - np.array(res["right_z"]["J"]))
    pz = paired_z(res["right_z"]["correct"], res["wrong_z"]["correct"])
    pz_none = paired_z(res["right_z"]["correct"], res["none"]["correct"])
    dJ_none = mean_se(np.array(res["none"]["J"]) - np.array(res["right_z"]["J"]))

    out = Path(cfg.get("results", "results/latcom/raw_z_check"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(dict(
        model=cfg["model"], n=n, max_new_tokens=mnt, wrong_shift=shift, trajectories=source, summary=summary,
        right_vs_wrong=dict(dJ_wrong_minus_right=dJ, paired_z=pz),
        right_vs_none=dict(dJ_none_minus_right=dJ_none, paired_z=pz_none),
        per_example=dict(ids=ids, **{arm: dict(J=v["J"], correct=v["correct"]) for arm, v in res.items()}),
    ), indent=1))

    lines = [f"# Raw-Z check ({cfg['model']}, {n} held-out questions, no training)", "",
             "| Arm | Prefix | Mean J (nats/token) ± SE | Match acc. ± SE |", "|---|---|---|---|"]
    pre = dict(none="—", right_z="own trajectory, 40 vectors", wrong_z=f"trajectory of row i−{shift}",
               gold_text="— (gold paragraphs as text)")
    for arm in ARMS:
        (j, js), (c, cs) = summary[arm]["J"], summary[arm]["acc"]
        lines.append(f"| {arm} | {pre[arm]} | {j:.3f} ± {js:.3f} | {100 * c:.1f} ± {100 * cs:.1f} % |")
    lines += ["", f"Right vs wrong Z, paired: J(wrong) − J(right) = {dJ[0]:+.3f} ± {dJ[1]:.3f} nats/token; "
                  f"match right-only {pz['a_only']}, wrong-only {pz['b_only']}, z = {pz['z']:+.2f}. "
                  f"Right Z vs none: J(none) − J(right) = {dJ_none[0]:+.3f} ± {dJ_none[1]:.3f}; "
                  f"match z = {pz_none['z']:+.2f}.", "",
              "_(interpretation added after the run)_", ""]
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
