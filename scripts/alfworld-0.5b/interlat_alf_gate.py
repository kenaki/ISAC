"""Gate check for Interlat on ALFWorld: does the trained actor actually use the latents?

Teacher-forced, no environment. For each held-out training trajectory, build the actor's input
exactly as core_training/data_processor.py does (same merged first turn, same label mask, same
<FIRST_HUMAN_END> slot), fill the slot with each message variant, and score the expert's
assistant turns:

    latent      adapter(H) from this task's own sender latents (the Interlat message)
    latent r    the first r of the latent rows, then the plan tokens from r onward. Unpatched training
                only samples r in 0.1..0.9, so r=1 (pure latent) is never seen in training; patch B
                (--paper) samples r in 0.0..1.0 like the paper
    crosstask   adapter(H) from a held-out task of a DIFFERENT type (put / clean / heat / ...)
    nocomm      empty message: <bop><eop>
    text        this task's plan as token embeddings

    python interlat_alf_gate.py --ckpt runs/alf-0.5b-fp32 --hidden_data data/alfworld_train --n 31

Run from the Interlat root. Held-out = the same 1% split train.py held out for eval_loss
(json shuffled with random.Random(42), first int(N * eval_ratio) items).

Reading it (first-turn columns matter most; later turns are driven by observations):
  latent < crosstask < nocomm, JS(latent, nocomm) clearly > 0  -> uses task-specific latent content
  latent ~ crosstask < nocomm                                   -> uses "a plan-like input", not this task's
  latent ~ crosstask ~ nocomm, JS ~ 0                           -> ignores the slot (the MATH failure)
"""

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

IGNORE = -100  # training's label pad, used only for the input check
VARIANTS = [("latent", 1.0), ("latent", 0.9), ("latent", 0.5), ("latent", 0.1),
            ("crosstask", 1.0), ("nocomm", 1.0), ("text", 1.0)]


def label(mode, r):
    return mode if r == 1.0 else f"{mode} {r}"


def task_type(item):
    """ALFWorld's 6 task families, from the 'Your task is to: ...' line."""
    t = item["conversations"][2]["value"].split("Your task is to:")[-1].lower()
    if " two " in t:
        return "pick_two"
    for key, name in (("clean", "clean"), ("hot", "heat"), ("heat", "heat"), ("cool", "cool"),
                      ("examine", "look_at"), ("look at", "look_at"), ("lamp", "look_at")):
        if key in t:
            return name
    return "pick_place"


def held_out(data_path, eval_ratio, n):
    """The eval split make_supervised_data_module builds when no eval_data_path is given."""
    data = json.load(open(data_path))
    random.Random(42).shuffle(data)
    return data[: max(1, int(len(data) * eval_ratio))][:n]


def load_rows(hidden_data, ids):
    """task_id -> {hidden_state, plan} for just these ids, without loading the 8 GB column."""
    import pyarrow.parquet as pq

    p = Path(hidden_data)
    path = p / "data.parquet" if p.is_dir() else p
    t = pq.read_table(path, columns=["task_id", "plan", "hidden_state"], filters=[("task_id", "in", list(ids))])
    rows = {}
    for tid, plan, h in zip(t["task_id"].to_pylist(), t["plan"].to_pylist(), t["hidden_state"]):
        rows[tid] = {"plan": plan, "hidden_state": np.asarray(h.as_py(), dtype=np.float32)}
    missing = set(ids) - set(rows)
    if missing:
        raise SystemExit(f"{len(missing)} held-out ids have no latents, e.g. {sorted(missing)[0]}")
    return rows


def build_input(item, tok, template_model, plan_lead):
    """Token ids, labels, attention mask and slot position, via training's own preprocessing."""
    from core_training.data_processor import preprocess_with_position_tracking

    c = copy.deepcopy(item["conversations"])
    first = c[0]["value"] + "\n" + c[2]["value"] + plan_lead  # same merge as make_supervised_data_module
    d = preprocess_with_position_tracking([[{"from": "human", "value": first}] + c[3:]], tok, template_model)
    ids, lab, mask = d["input_ids"][0], d["labels"][0], d["attention_mask"][0]
    pos = int(d["human_end_positions"][0])
    if pos < 0:
        raise SystemExit(f"{item['id']}: no <FIRST_HUMAN_END> slot found (truncated?)")
    end = int(mask.nonzero().max()) + 1  # drop the right padding to model_max_length
    # Training replaced the marker at pos with pad (attention_mask 0) and inserts the message
    # right before it, so the marker's masked pad stays in the "after" part, as here.
    return ids[:end], lab[:end], mask[:end], pos


def assistant_spans(ids, tok):
    """[start, stop) of each assistant turn's content plus its <|im_end|>: the expert's Thought/Action.

    Scored directly instead of through training's labels, which (repo quirk) also keep a few
    template tokens of the human turns (<|im_start|>, <|im_end|>\\n); those are near-free to
    predict and would swamp a first-turn measure.
    """
    head = tok("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    ids, spans, i = ids.tolist(), [], 0
    while i <= len(ids) - len(head):
        if ids[i:i + len(head)] == head:
            s = e = i + len(head)
            while e < len(ids) and ids[e] != end_id:
                e += 1
            spans.append((s, min(e + 1, len(ids))))
            i = e
        else:
            i += 1
    return spans


def js(p, q):
    m = (0.5 * (p + q)).clamp_min(1e-12).log()
    return 0.5 * ((p * (p.clamp_min(1e-12).log() - m)).sum(-1) + (q * (q.clamp_min(1e-12).log() - m)).sum(-1))


def mean_se(xs):
    a = np.asarray(xs, dtype=np.float64)
    return a.mean(), (a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hidden_data", default="data/alfworld_train")
    ap.add_argument("--data_path", default="datasets/alfworld_dataset.json")
    ap.add_argument("--template_model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--eval_ratio", type=float, default=0.01, help="train.py's --eval_ratio")
    ap.add_argument("--model_max_length", type=int, default=4200, help="train.py's --model_max_length")
    ap.add_argument("--n", type=int, default=31)
    ap.add_argument("--out", default=None, help="optional: write per-example results as JSON")
    ap.add_argument("--repo", default=".")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "math-0.5b"))  # interlat_math.py
    import interlat_math as im

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, max_len = im.load_actor(args.ckpt, device)
    tok.model_max_length = args.model_max_length
    emb = model.get_input_embeddings()
    bop = emb(torch.tensor([tok.convert_tokens_to_ids("<bop>")], device=device))
    eop = emb(torch.tensor([tok.convert_tokens_to_ids("<eop>")], device=device))

    items = held_out(args.data_path, args.eval_ratio, args.n)
    rows = load_rows(args.hidden_data, [it["id"] for it in items])
    types = [task_type(it) for it in items]
    print(f"{len(items)} held-out trajectories; types: "
          + ", ".join(f"{t}={types.count(t)}" for t in sorted(set(types))))

    results = []
    for k, item in enumerate(items):
        # crosstask partner: the next held-out item of a different task family
        partner = next((items[(k + j) % len(items)]["id"] for j in range(1, len(items))
                        if types[(k + j) % len(items)] != types[k]), None)
        if partner is None:
            raise SystemExit("all held-out items share one task type; raise --n")

        ids, lab, mask, pos = build_input(item, tok, args.template_model, im.PLAN_LEAD)
        spans = assistant_spans(ids, tok)
        if not spans or spans[0][0] < pos:
            raise SystemExit(f"{item['id']}: no assistant turn after the slot")
        score = torch.zeros(len(ids), dtype=torch.bool)
        for s, e in spans:
            score[s:e] = True
        first = torch.zeros(len(ids), dtype=torch.bool)
        first[spans[0][0]:spans[0][1]] = True
        ids, mask, score, first = ids.to(device), mask.to(device), score.to(device), first.to(device)
        before, after = emb(ids[:pos]), emb(ids[pos:])
        if k == 0:
            trained = int((score & (lab.to(device) != IGNORE)).sum())
            print("\n--- input check, example 0 ---")
            print("BEFORE slot (tail):", repr(tok.decode(ids[:pos][-40:])))
            print("AFTER slot (head): ", repr(tok.decode(ids[pos:][:40])))
            print("FIRST turn scored: ", repr(tok.decode(ids[first])))
            print(f"tokens: before={pos} after={len(ids) - pos} scored={int(score.sum())} "
                  f"(of which in training's labels: {trained}) first turn={int(first.sum())} turns={len(spans)}\n")

        rec = {"id": item["id"], "type": types[k], "partner": partner}
        p_lat = None
        for mode, r in VARIANTS:
            with torch.no_grad():
                msg = im.message(model, tok, mode, rows, item["id"], partner, rows[item["id"]]["plan"], max_len, r)
                n_msg = msg.shape[0] + 2
                x = torch.cat([before, bop, msg.to(before.dtype), eop, after]).unsqueeze(0)
                gap = torch.zeros(n_msg, dtype=torch.bool, device=device)
                am = torch.cat([mask[:pos], torch.ones(n_msg, dtype=mask.dtype, device=device), mask[pos:]])
                tg = torch.cat([ids[:pos], torch.zeros(n_msg, dtype=ids.dtype, device=device), ids[pos:]])
                sc = torch.cat([score[:pos], gap, score[pos:]])
                fs = torch.cat([first[:pos], gap, first[pos:]])
                logits = model.base_model(inputs_embeds=x, attention_mask=am.unsqueeze(0).long()).logits[0]
                # position t predicts token t+1
                keep = sc[1:].nonzero().squeeze(1)
                is_first = fs[1:][keep]
                pred, tgt = logits[:-1][keep].float(), tg[1:][keep]
                ce = F.cross_entropy(pred, tgt, reduction="none")
                rec[label(mode, r)] = {"ce": ce.mean().item(), "ce_first": ce[is_first].mean().item()}
                probs = pred.softmax(-1)
                if mode == "latent" and r == 1.0:
                    p_lat = probs
                else:
                    d = js(probs, p_lat)
                    rec[label(mode, r)].update(js=d.mean().item(), js_first=d[is_first].mean().item())
                del logits, pred, probs
        results.append(rec)
        print(f"[{k + 1}/{len(items)}] {item['id']:14s} {types[k]:10s} first-turn CE  "
              + "  ".join(f"{label(m, r)}={rec[label(m, r)]['ce_first']:.3f}" for m, r in VARIANTS), flush=True)

    names = [label(m, r) for m, r in VARIANTS]
    print(f"\nTeacher-forced CE on {len(results)} held-out trajectories (mean ± s.e., nats):")
    print(f"  {'variant':12s} {'CE all turns':>16s} {'CE first turn':>16s} {'JS vs latent':>14s} {'JS first turn':>14s}")
    for v in names:
        ce, se = mean_se([r[v]["ce"] for r in results])
        cf, sf = mean_se([r[v]["ce_first"] for r in results])
        jsa = f"{mean_se([r[v]['js'] for r in results])[0]:.4f}" if "js" in results[0][v] else "-"
        jsf = f"{mean_se([r[v]['js_first'] for r in results])[0]:.4f}" if "js" in results[0][v] else "-"
        print(f"  {v:12s} {ce:9.3f} ± {se:.3f} {cf:9.3f} ± {sf:.3f} {jsa:>14s} {jsf:>14s}")

    print("\nPaired first-turn CE, other - latent (positive = the latent helps; same trajectories):")
    for v in ("crosstask", "nocomm", "text"):
        diffs = [r[v]["ce_first"] - r["latent"]["ce_first"] for r in results]
        m, s = mean_se(diffs)
        wins = sum(d > 0 for d in diffs)
        print(f"  {v:10s} {m:+.3f} ± {s:.3f}   latent better on {wins}/{len(diffs)}")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(f"\nper-example results -> {args.out}")


if __name__ == "__main__":
    main()
