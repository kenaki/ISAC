"""Chunk 6: the pivot evaluation. One jsonl per arm, one record per question, resumable per arm.

  python -m latcom.eval_pivot --config latcom/configs/pivot_4b.yaml --arms no_ckpt
  python -m latcom.eval_pivot --config latcom/configs/pivot_4b.yaml --arms slots,gsm_slots \
      --ckpt latcom/runs/stage1_lora_4b/step0150
  python -m latcom.eval_pivot --config latcom/configs/smoke.yaml --arms all --ckpt init --subset 8

(a) Held-out split-evidence QA (<qa_dir>/<eval_split>.jsonl, trajectories from cache_traj --split <eval_split>).
This set and its wrong-sender arms are ours; the paper has no such control. Arms:
  alone            receiver alone
  text             sender's greedy text (text_msg_tokens) in the prompt as "Message from the reading agent:"
  gold             gold paragraphs as text (ceiling)
  raw_right/wrong  the 40-vector trajectory of this row / of row i - 1 as prefix (as check_raw_z); with
                   `relay: prompt+latent` the sender prompt's embeddings come before the 40 vectors
  slots_right      compressor slots from this row's trajectory
  slots_wrong_s<k> compressor slots from the trajectory of row i - k, same question (k in wrong_shifts)
  Record: {id, arm, answer, prediction, correct (data_qa.match), J (mean CE on the target), msg_size
  (tokens or vectors), out_tokens[, message][, ckpt]}.
(b) GSM8K, chunk 1's 300-question subset, LatentMAS hierarchical judger prompt, gsm_max_new_tokens. Senders
  (math, science, code) = LatentMAS planner, critic, refiner prompts, each rolled out alone (Decision 5);
  their trajectories are cached by the pseudo-arm gsm_cache. Arms:
  gsm_alone             judger prompt, no prefix (extra control)
  gsm<N>_right/wrong    slots from N = 1 (math) or 3 (math, science, code) senders of this question /
                        of question i - gsm_wrong_shift (all senders shifted together)
  Record: {id (test idx), arm, gold, prediction, correct, J (on the GSM8K solution), msg_size, out_tokens,
  raw_prediction[, ckpt]}.
Wrong rows are taken mod the pool (all eval rows with a cached trajectory; all 300 GSM8K indices), so a
--subset run and a later full run agree. Slot arms need --ckpt <run>/stepNNNN (or `init`: untrained
compressor, smoke only); a resumed slot arm must use the same --ckpt. The compressor's shape (K, lora,
train_embedding, readout, relay) is read from the run's config.yaml next to the checkpoint, so it always
matches the training run; `--set` still overrides. Also writes oracle.jsonl
({id, text_correct, latent_correct} = text vs slots_right) and timing.jsonl.
A config may hold a `pivot:` section; its keys override the top-level ones (smoke.yaml is shared).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from latcom import data_qa, lmas
from latcom.cache_traj import model_tag, traj_paths
from latcom.common import SECTIONS, append_jsonl, load_config, read_jsonl, set_seed
from latcom.losses import raw_prefix
from latcom.receiver import Receiver
from latcom.sender import rollout, sender_text
from latcom.train import Data, build_compressor, compress, wait_for_memory

DEFAULTS = dict(qa_dir="latcom/data/paper/qa", traj_dir="latcom/data/paper/traj", out_dir="latcom/runs/pivot",
                eval_split="dev", subset=None,
                K=64, lora=None, train_embedding=True, seed=42, wrong_shifts=[1, 7, 53], gsm_wrong_shift=1, qa_batch=32,
                j_batch=16, qa_max_new_tokens=64, text_msg_tokens=128, gsm_batch=16, gsm_max_new_tokens=2048,
                latent_steps=40, rollout_batch=32, gsm_subset_file="latcom/configs/subsets/gsm8k_test_300.json",
                max_mem_gb=None, relay="latent", readout="raw", mix_tau=1.0, readout_map=None)  # as train.py
RUN_KEYS = ("K", "lora", "train_embedding", "readout", "relay", "mix_tau", "readout_map")  # taken from the run
SENDERS = [("math", "planner"), ("science", "critic"), ("code", "refiner")]  # LatentMAS hierarchical roles
QA_BASE = ["alone", "text", "gold", "raw_right", "raw_wrong"]
GSM_SLOTS = ["gsm1_right", "gsm1_wrong", "gsm3_right", "gsm3_wrong"]


def qa_arms(shifts):
    return QA_BASE + ["slots_right"] + [f"slots_wrong_s{k}" for k in shifts]


def expand_arms(spec, shifts):
    slots = ["slots_right"] + [f"slots_wrong_s{k}" for k in shifts]
    groups = dict(qa=qa_arms(shifts), no_ckpt=QA_BASE + ["gsm_cache"], slots=slots, gsm_slots=GSM_SLOTS,
                  gsm=["gsm_cache", "gsm_alone"] + GSM_SLOTS,
                  all=qa_arms(shifts) + ["gsm_cache", "gsm_alone"] + GSM_SLOTS)
    out = []
    for a in spec.split(","):
        for arm in groups.get(a, [a]):
            if arm not in groups["all"]:
                raise SystemExit(f"unknown arm {arm}; known: {groups['all']} and groups {list(groups)}")
            if arm not in out:
                out.append(arm)
    return out


def needs_ckpt(arm):
    return arm.startswith("slots") or arm in GSM_SLOTS


def get_config(a):
    f = load_config(a.config)
    cli = dict(model=a.model, subset=a.subset, out_dir=a.out_dir)
    cfg = {**DEFAULTS, **{k: v for k, v in f.items() if k not in SECTIONS}, **(f.get("pivot") or {}),
           **{k: v for k, v in cli.items() if v is not None}}
    run_cfg = Path(a.ckpt).parent / "config.yaml" if a.ckpt and a.ckpt != "init" else None
    if run_cfg is not None and run_cfg.exists():  # the compressor must be built as it was trained
        run = load_config(run_cfg)
        cfg.update({k: run[k] for k in RUN_KEYS if k in run})
    cfg.update(load_config(None, a.set or []))
    return cfg


def done_ids(path, ckpt=None):
    rows = read_jsonl(path)
    if ckpt is not None and any(r.get("ckpt") != ckpt for r in rows):
        raise SystemExit(f"{path} holds rows from another checkpoint than {ckpt}; move it or use --out_dir")
    return {r["id"] for r in rows}


@torch.no_grad()
def j_loss(recv, prefix, qs, targets, bs):
    """Receiver.loss in sub-batches of bs (its log-probs are [B, T, vocab] fp32: 8 GB at B 64)."""
    return [j for s in range(0, len(qs), bs) for j in recv.loss(
        None if prefix is None else prefix[s:s + bs], qs[s:s + bs], targets[s:s + bs]).tolist()]


# ---------------------------------------------------------------- (a) held-out split-evidence QA
def qa_pool(cfg, tok):
    """Data over the eval rows that have a cached trajectory (all 300 at 4B; 64 at 0.6B)."""
    split = cfg["eval_split"]
    cached = set(json.loads(traj_paths(dict(model=cfg["model"], traj_dir=cfg["traj_dir"]), split)[1].read_text()))
    rows = read_jsonl(Path(cfg["qa_dir"]) / f"{split}.jsonl")
    n = next((i for i, r in enumerate(rows) if r["id"] not in cached), len(rows))  # leading rows that are cached
    return Data(cfg, split, n, tok)


def run_qa_arm(arm, ctx):
    cfg, data, wrapper, out = ctx["cfg"], ctx["data"], ctx["wrapper"], ctx["out"]
    pool = len(data)
    n = min(pool, cfg["subset"] or pool)
    ckpt = ctx["ckpt"] if needs_ckpt(arm) else None
    path = out / f"{arm}.jsonl"
    done = done_ids(path, ckpt)
    todo = [i for i in range(n) if data.rows[i]["id"] not in done]
    shift = 1 if arm == "raw_wrong" else int(arm.rsplit("_s", 1)[1]) if arm.startswith("slots_wrong") else 0
    bs, mnt = cfg["qa_batch"], cfg["qa_max_new_tokens"]
    for s in range(0, len(todo), bs):
        idx = todo[s:s + bs]
        b = data.batch(idx, [(i - shift) % pool for i in idx])
        rows, qs, tg = [data.rows[i] for i in idx], b["questions"], b["targets"]
        prefix, recv, extra = None, ctx["recv"], [{} for _ in idx]
        if arm == "alone":
            size = [0] * len(idx)
        elif arm == "gold":
            recv = ctx["recv_gold"]
            size = [len(wrapper.tokenizer(data_qa.format_paragraphs(r["gold"])).input_ids) for r in rows]
        elif arm == "text":
            msgs = sender_text(wrapper, [data_qa.sender_messages(r["question"], r["gold"]) for r in rows],
                               max_new_tokens=cfg["text_msg_tokens"])
            size = list(wrapper.last_out_tokens)
            ctx["msg"].update(zip(qs, msgs))
            extra = [dict(message=m) for m in msgs]
            recv = ctx["recv_msg"]
        elif arm.startswith("raw"):  # the uncompressed hand-off: 40 vectors, or with relay prompt+latent
            prefix = raw_prefix(b["Z"], None, b["sender_ids"], recv.model.get_input_embeddings())  # + the prompt
            size = [len(p) for p in prefix]
        else:
            with torch.no_grad():
                prefix = compress(ctx["comp"], b)
            size = [prefix.shape[1]] * len(idx)
        J = j_loss(recv, prefix, qs, tg, cfg["j_batch"])
        preds = recv.generate(prefix, qs, max_new_tokens=mnt)
        recs = [dict(id=r["id"], arm=arm, answer=r["answer"], prediction=p,
                     correct=data_qa.match(r["answer"], p, r.get("aliases", ())),
                     J=round(j, 5), msg_size=m, out_tokens=o, **e, **({"ckpt": ckpt} if ckpt else {}))
                for r, p, j, m, o, e in zip(rows, preds, J, size, recv.last_out_tokens, extra)]
        append_jsonl(path, recs)
        acc = np.mean([r["correct"] for r in read_jsonl(path)])
        print(f"{arm}: {len(done) + s + len(idx)}/{n} acc {acc:.3f} J_batch {np.mean(J):.3f}", flush=True)
    return len(todo)


# ---------------------------------------------------------------- (b) GSM8K-300
def gsm_rows(cfg):
    items = list(lmas.data.load_gsm8k("test"))
    pool = json.loads(Path(cfg["gsm_subset_file"]).read_text())
    return items, pool, pool[:cfg["subset"]] if cfg["subset"] else pool


def gsm_traj_path(cfg, sender):
    d = Path(cfg["traj_dir"]) / model_tag(cfg["model"])
    return d / f"gsm8k_{sender}.npy", d / f"gsm8k_{sender}.ids.json"


def load_gsm_traj(cfg, sender):
    npy, ids = gsm_traj_path(cfg, sender)
    if not npy.exists():
        return {}
    arr = np.load(npy)
    return {i: arr[k] for k, i in enumerate(json.loads(ids.read_text()))}


def cache_gsm(cfg, wrapper, args, items, need):
    """Sender trajectories for the GSM8K indices in `need`, one file per sender; computes only missing rows."""
    for sender, role in SENDERS:
        have = load_gsm_traj(cfg, sender)
        todo = [i for i in need if i not in have]
        if not todo:
            continue
        t0 = time.time()
        for s in range(0, len(todo), cfg["rollout_batch"]):
            idx = todo[s:s + cfg["rollout_batch"]]
            msgs = [lmas.prompts.build_agent_message_hierarchical_latent_mas(
                role=role, question=items[i]["question"], context="", method="latent_mas", args=args) for i in idx]
            z = rollout(wrapper, msgs, steps=cfg["latent_steps"]).float().cpu().numpy().astype(np.float16)
            have.update(zip(idx, z))
            print(f"gsm_cache {sender}: {s + len(idx)}/{len(todo)}", flush=True)
        ids = sorted(have)
        npy, ids_path = gsm_traj_path(cfg, sender)
        npy.parent.mkdir(parents=True, exist_ok=True)
        arr = np.stack([have[i] for i in ids])
        assert np.isfinite(arr).all()
        np.save(npy.with_suffix(".tmp.npy"), arr)
        npy.with_suffix(".tmp.npy").rename(npy)
        ids_path.write_text(json.dumps(ids))
        print(f"gsm_cache {sender}: wrote {npy} {arr.shape} in {(time.time() - t0) / 60:.1f} min", flush=True)


def run_gsm_arm(arm, ctx):
    cfg, wrapper, out = ctx["cfg"], ctx["wrapper"], ctx["out"]
    items, pool, rows = ctx["gsm"]
    ckpt = ctx["ckpt"] if needs_ckpt(arm) else None
    path = out / f"{arm}.jsonl"
    done = done_ids(path, ckpt)
    todo = [i for i in rows if i not in done]
    if arm != "gsm_alone":
        n_send = int(arm[3])
        shift = cfg["gsm_wrong_shift"] if arm.endswith("wrong") else 0
        src = {i: pool[(pool.index(i) - shift) % len(pool)] for i in todo}
        cache_gsm(cfg, wrapper, ctx["args"], items, sorted(set(src.values())))
        trajs = [load_gsm_traj(cfg, s) for s, _ in SENDERS[:n_send]]
    bs, tok = cfg["gsm_batch"], wrapper.tokenizer
    for s in range(0, len(todo), bs):
        idx = todo[s:s + bs]
        qs = [items[i]["question"] for i in idx]
        prefix, size = None, [0] * len(idx)
        if arm != "gsm_alone":
            Z = torch.from_numpy(np.stack([np.stack([t[src[i]] for t in trajs]) for i in idx]).astype(np.float32))
            enc = tok(qs, padding=True, return_tensors="pt")  # as train.Data.batch
            with torch.no_grad():
                prefix = ctx["comp"](enc.input_ids.cuda(), enc.attention_mask.cuda(), Z.cuda())
            size = [prefix.shape[1]] * len(idx)
        recv = ctx["recv_judger"]
        J = j_loss(recv, prefix, qs, [items[i]["solution"] for i in idx], cfg["j_batch"])
        texts = recv.generate(prefix, qs, max_new_tokens=cfg["gsm_max_new_tokens"])
        recs = []
        for i, t, j, m, o in zip(idx, texts, J, size, recv.last_out_tokens):
            pred, gold = lmas.utils.normalize_answer(lmas.utils.extract_gsm8k_answer(t)), items[i]["gold"]
            recs.append(dict(id=i, arm=arm, gold=gold, prediction=pred, correct=bool(pred and gold and pred == gold),
                             J=round(j, 5), msg_size=m, out_tokens=o, raw_prediction=t,
                             **({"ckpt": ckpt} if ckpt else {})))
        append_jsonl(path, recs)
        acc = np.mean([r["correct"] for r in read_jsonl(path)])
        print(f"{arm}: {len(done) + s + len(idx)}/{len(rows)} acc {acc:.3f} "
              f"max_out {max(recv.last_out_tokens)}", flush=True)
    return len(todo)


# ---------------------------------------------------------------- outputs shared with summarize
def write_oracle(out):
    """oracle.jsonl: per QA id, whether the text arm and the latent (slots_right) arm were right."""
    text = {r["id"]: r["correct"] for r in read_jsonl(Path(out) / "text.jsonl")}
    lat = {r["id"]: r["correct"] for r in read_jsonl(Path(out) / "slots_right.jsonl")}
    ids = list(text) + [i for i in lat if i not in text]
    Path(out, "oracle.jsonl").write_text("".join(
        json.dumps(dict(id=i, text_correct=text.get(i), latent_correct=lat.get(i))) + "\n" for i in ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--arms", default="no_ckpt", help="comma list of arms or groups: qa, no_ckpt, slots, "
                                                       "gsm, gsm_slots, all")
    ap.add_argument("--ckpt", help="<run>/stepNNNN (compressor.safetensors inside), a run folder (its newest "
                                   "checkpoint) or `init`; slot arms only")
    ap.add_argument("--model")
    ap.add_argument("--subset", type=int, help="first N of each pool")
    ap.add_argument("--out_dir")
    ap.add_argument("--set", nargs="*", help="extra key=value config overrides")
    a = ap.parse_args()
    if a.ckpt and a.ckpt != "init" and not (Path(a.ckpt) / "compressor.safetensors").exists():
        steps = sorted((p for p in Path(a.ckpt).glob("step*") if (p / "compressor.safetensors").exists()),
                       key=lambda p: int(p.name[4:]))
        if not steps:
            raise SystemExit(f"--ckpt {a.ckpt}: no compressor.safetensors there or in its step folders")
        a.ckpt = str(steps[-1])
    cfg = get_config(a)
    arms = expand_arms(a.arms, cfg["wrong_shifts"])
    if any(needs_ckpt(x) for x in arms) and not a.ckpt:
        raise SystemExit(f"arms {[x for x in arms if needs_ckpt(x)]} need --ckpt <run>/stepNNNN or --ckpt init")
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for arm in arms:  # checkpoint guard before any model load
        if needs_ckpt(arm):
            done_ids(out / f"{arm}.jsonl", a.ckpt)
    print(f"arms {arms} -> {out}", flush=True)

    set_seed(cfg["seed"])
    if cfg.get("max_mem_gb"):  # shared unified-memory GPU: as train.py
        wait_for_memory(cfg["max_mem_gb"])
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, cfg["max_mem_gb"] * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    wrapper, args = lmas.load_wrapper(cfg["model"], "gsm8k", "latent_mas")
    ctx = dict(cfg=cfg, wrapper=wrapper, args=args, out=out, ckpt=a.ckpt, msg={})
    if any(x in qa_arms(cfg["wrong_shifts"]) for x in arms):
        data = qa_pool(cfg, wrapper.tokenizer)
        gold = {r["question"]: r["gold"] for r in data.rows}
        msg = ctx["msg"]
        ctx.update(data=data, recv=Receiver(wrapper),
                   recv_gold=Receiver(wrapper, prompt_fn=lambda q: data_qa.receiver_messages(q, gold[q])),
                   recv_msg=Receiver(wrapper, prompt_fn=lambda q: data_qa.receiver_message_messages(q, msg[q])))
    if any(x.startswith("gsm") for x in arms):
        ctx["gsm"] = gsm_rows(cfg)
        ctx["recv_judger"] = Receiver(wrapper, prompt_fn=lambda q: lmas.prompts.build_agent_message_hierarchical_latent_mas(
            role="judger", question=q, context="", method="latent_mas", args=args))
    if a.ckpt and any(needs_ckpt(x) for x in arms):
        comp = build_compressor(cfg, wrapper.model)
        if a.ckpt != "init":
            comp.load_trainable(Path(a.ckpt) / "compressor.safetensors")
        ctx["comp"] = comp.eval()
        print(f"compressor: {a.ckpt} (read-out {cfg['readout']}, lora {cfg['lora']}, relay {cfg['relay']})", flush=True)

    for arm in arms:
        t0 = time.time()
        if arm == "gsm_cache":
            _, pool, _ = ctx["gsm"]
            cache_gsm(cfg, wrapper, args, ctx["gsm"][0], pool if not cfg["subset"] else
                      sorted({pool[(k - cfg["gsm_wrong_shift"]) % len(pool)] for k in range(cfg["subset"])}
                             | set(pool[:cfg["subset"]])))
            n = None
        else:
            n = (run_gsm_arm if arm.startswith("gsm") else run_qa_arm)(arm, ctx)
        m = (time.time() - t0) / 60
        append_jsonl(out / "timing.jsonl", dict(arm=arm, new_rows=n, minutes=round(m, 2), ckpt=a.ckpt,
                                                 end=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())))
        print(f"== {arm}: {n} new rows in {m:.1f} min", flush=True)
        torch.cuda.empty_cache()
    write_oracle(out)


if __name__ == "__main__":
    main()
