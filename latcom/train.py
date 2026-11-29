"""Stage 1 trainer (LatCom Sec. 3.2): a trainable compressor between a frozen sender (cached trajectories)
and a frozen receiver.

  python -m latcom.train --config latcom/configs/paper/stage1.yaml
  python -m latcom.train --config latcom/configs/smoke.yaml --max_steps 20 --run_name smoke_train
  python -m latcom.train ... --resume                  # continue from the latest checkpoint of the run
  python -m latcom.train ... --resume auto             # the same if there is one, else start (run_paper.sh)
  python -m latcom.train ... --resume <run>/step0050   # or from a given checkpoint (step count continues)

Config: DEFAULTS below are the paper's values where it gives one (Table 6, Sec. 3.2); a config may hold a
`train:` section whose keys override the top-level ones (smoke.yaml shares its top level with other scripts).
Then named CLI flags, then `--set key=value ...`.

Plain loop: AdamW, cosine schedule with linear warm-up, micro-batches with gradient accumulation (the
total loss of each micro-batch is divided by the accumulation count once, before backward), clip.
Data order: a seeded permutation per epoch (seed + epoch), so a resumed run sees the same order.
Writes to runs/<run_name>/: config.yaml, train.jsonl (one line per optimizer step), eval.jsonl
(held-out J right / wrong / gap every `eval_every` steps and at step 0), step<NNNN>/ checkpoints
(compressor.safetensors = trainable tensors; state.pt = optimizer, scheduler, RNG). step0000/ holds
the initial trainable tensors, for check_ckpt.py. With `keep_state: last` only the newest checkpoint keeps
its state.pt (a full fine-tune's optimizer state is twice the size of the weights).

Two GPUs: `device` holds the compressor (weights, gradients, optimizer state: 64 GB at 4B) and the batches;
`receiver_device` (default: the same device) holds the frozen receiver and its activations. This only moves
tensors between cards; the losses and the gradients are the same. It does not make a step faster.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from latcom import data_qa, lmas
from latcom.cache_traj import load_traj
from latcom.common import SECTIONS, append_jsonl, load_config, read_jsonl, set_seed
from latcom.compressor import Compressor
from latcom.losses import latcom_loss
from latcom.receiver import Receiver

DEFAULTS = dict(
    qa_dir="latcom/data/paper/qa", traj_dir="latcom/data/paper/traj", runs_dir="latcom/runs",
    train_split="train_s1", eval_split="dev", subset=None,
    epochs=3, max_steps=None,                  # paper: not stated
    micro_batch=16, accum=4,                   # paper: global batch 64, accumulation 4
    lr=2e-5, weight_decay=0.01, no_decay=[],   # paper: Stage 1 LR 2e-5, weight decay 0.01
    betas=[0.9, 0.95], eps=1e-8, warmup_frac=0.05, clip=1.0,                      # paper
    delta=0.57, tau=1.0, alpha=0.3,            # paper: margin, temperature, anchor weight
    lam_con=[0.01, 0.5], lam_align=[0.01, 0.2],  # paper: "dynamically adjusted" in these ranges; rule: losses.py
    lam_con_ref=None, lam_align_ref=math.log(2),  # ours: the loss value at which a dynamic weight is at its top
    n_neg=1, sample_neg=True,                  # paper: in-batch negatives are sampled; how many is not stated
    K=64,                                      # paper
    lora=None, train_embedding=True,           # paper: the whole compressor is updated
    readout="raw",                             # paper: slots go to the receiver unchanged (compressor.READOUTS)
    relay="latent",                            # paper: a sender hands over its latent steps ("prompt+latent" is ours)
    mix_tau=1.0, readout_map=None, seed=42,
    eval_every=50, ckpt_every=50, ckpt_final=True, keep_state="last", n_eval=64, eval_shift=1, eval_batch=16,
    grad_ckpt=False, max_mem_gb=None,
    device="cuda", receiver_device=None)       # ours: placement only; receiver_device e.g. "cuda:1"
RELAYS = ("latent", "prompt+latent")
LOSS_KEYS = ["total", "task", "contrast", "align", "js", "anchor", "gap", "lam_con", "lam_align"]
LOSS_ARGS = ("delta", "tau", "alpha", "lam_con", "lam_align", "lam_con_ref", "lam_align_ref", "n_neg", "sample_neg")


def get_config(a):
    f = load_config(a.config)
    cli = dict(model=a.model, subset=a.subset, max_steps=a.max_steps)
    cfg = {**DEFAULTS, **{k: v for k, v in f.items() if k not in SECTIONS}, **(f.get("train") or {}),
           **{k: v for k, v in cli.items() if v is not None}}
    cfg.update(load_config(None, a.set or []))
    return cfg


def lr_lambda(total, warmup_frac):
    """Multiplier on the peak LR at optimizer step s (0-based count of steps already taken): linear
    warm-up over ceil(warmup_frac * total) steps, then cosine decay to 0 at `total`."""
    warm = max(1, math.ceil(warmup_frac * total))

    def f(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))
    return f


def train_step(compressor, receiver, micro_batches, loss_kw, loss_fn=latcom_loss):
    """Forward/backward over the micro-batches of one optimizer step. Each micro-batch's total loss is
    divided by the accumulation count once; returns the mean of every logged term."""
    n = len(micro_batches)
    logs = {k: 0.0 for k in LOSS_KEYS}
    for mb in micro_batches:
        out = loss_fn(compressor, receiver, mb, **loss_kw)
        (out["total"] / n).backward()
        for k in LOSS_KEYS:
            if k in out:
                logs[k] += float(out[k]) / n
    return logs


class Data:
    """QA rows + cached trajectories of one split; `batch(idx)` builds a latcom_loss batch."""

    def __init__(self, cfg, split, n, tok):
        rows = read_jsonl(Path(cfg["qa_dir"]) / f"{split}.jsonl")
        if not rows:
            raise SystemExit(f"no rows in {cfg['qa_dir']}/{split}.jsonl")
        self.rows = rows[:n] if n else rows
        tcfg = dict(model=cfg["model"], traj_dir=cfg["traj_dir"])
        try:
            self.Z, zrow = load_traj(tcfg, split)
        except FileNotFoundError as e:
            raise SystemExit(f"missing trajectory cache for split '{split}': {e.filename} "
                             f"(run: python -m latcom.cache_traj --model {cfg['model']} --split {split})")
        missing = [r["id"] for r in self.rows if r["id"] not in zrow]
        if missing:
            raise SystemExit(f"{len(missing)} rows of '{split}' have no cached trajectory (first: {missing[0]}); "
                             f"rerun cache_traj --split {split}")
        self.zrow = [zrow[r["id"]] for r in self.rows]
        self.tok = tok
        self.device = cfg.get("device") or "cuda"   # batches live with the compressor
        self.relay = cfg.get("relay", "latent")
        if self.relay not in RELAYS:
            raise SystemExit(f"relay must be one of {RELAYS}, got {self.relay!r}")
        if self.relay != "latent" and not getattr(tok, "chat_template", None):
            raise SystemExit("relay prompt+latent renders the sender prompt with the tokenizer's chat template")
        self._sender_ids = {}

    def __len__(self):
        return len(self.rows)

    def sender_ids(self, i):
        """Token ids of row i's sender prompt, as cache_traj fed it to the sender (sender._encode)."""
        if i not in self._sender_ids:
            r = self.rows[i]
            text = self.tok.apply_chat_template(data_qa.sender_messages(r["question"], r["gold"]),
                                                tokenize=False, add_generation_prompt=True)
            self._sender_ids[i] = torch.tensor(self.tok(text, add_special_tokens=False).input_ids)
        return self._sender_ids[i]

    def batch(self, idx, z_idx=None):
        """idx: row indices; z_idx: rows whose trajectories (and sender prompts) to use (default idx)."""
        z_idx = idx if z_idx is None else z_idx
        rows = [self.rows[i] for i in idx]
        qs = [r["question"] for r in rows]
        enc = self.tok(qs, padding=True, return_tensors="pt")
        Z = torch.from_numpy(np.stack([self.Z[self.zrow[i]] for i in z_idx]).astype(np.float32))
        dev = self.device
        sids = [[self.sender_ids(i).to(dev)] for i in z_idx] if self.relay == "prompt+latent" else None
        return dict(question_ids=enc.input_ids.to(dev), question_mask=enc.attention_mask.to(dev),
                    Z=Z[:, None].to(dev), sender_mask=None, sender_ids=sids, questions=qs,
                    targets=[r["target"] for r in rows], ids=[r["id"] for r in rows])


def compress(compressor, b):
    """Slots for a Data batch; the sender prompts are passed only when the batch carries them."""
    kw = {} if b.get("sender_ids") is None else dict(sender_ids=b["sender_ids"])
    return compressor(b["question_ids"], b["question_mask"], b["Z"], b["sender_mask"], **kw)


def build_compressor(cfg, receiver_model):
    """The compressor a config describes (train.py, eval_pivot.py and the probes share this)."""
    return Compressor(cfg["model"], K=cfg["K"], lora=cfg["lora"], realign=receiver_model,
                      readout=cfg["readout"], mix_tau=cfg["mix_tau"], readout_map=cfg["readout_map"],
                      train_embedding=cfg["train_embedding"], device=cfg.get("device") or "cuda")


@torch.no_grad()
def held_out(compressor, receiver, data, cfg):
    """Mean J with the right trajectory and with the trajectory of row i - eval_shift (same question and
    target), on the fixed held-out set. Gap = J(wrong) - J(right); > 0 means the content helps.
    This check is ours (the paper has no wrong-sender control); it does not touch training."""
    compressor.eval()
    n, bs, sh = len(data), cfg["eval_batch"], cfg["eval_shift"]
    Jr, Jw, norms = [], [], []
    for s in range(0, n, bs):
        idx = list(range(s, min(n, s + bs)))
        for z_idx, out in ((idx, Jr), ([(i - sh) % n for i in idx], Jw)):
            b = data.batch(idx, z_idx)
            M = compress(compressor, b)
            if out is Jr:
                norms += M.float().norm(dim=-1).mean(1).tolist()
            out += receiver.loss(M, b["questions"], b["targets"]).tolist()
    compressor.train()
    d = np.array(Jw) - np.array(Jr)
    return dict(J_right=float(np.mean(Jr)), J_wrong=float(np.mean(Jw)), gap=float(d.mean()),
                gap_se=float(d.std(ddof=1) / math.sqrt(len(d))), frac_gap_pos=float((d > 0).mean()),
                slot_norm=float(np.mean(norms)), n=n)


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return float("inf")


def wait_for_memory(gb, poll=60):
    """Unified-memory machines (the Spark): wait until `gb` is free before loading, rather than push others into OOM."""
    if mem_available_gb() < gb:
        print(f"waiting for {gb} GB free (now {mem_available_gb():.0f} GB)", flush=True)
        while mem_available_gb() < gb:
            time.sleep(poll)
        print(f"{mem_available_gb():.0f} GB free, starting", flush=True)


def save_ckpt(path, compressor, opt, sched, step):
    path.mkdir(parents=True, exist_ok=True)
    # Hand the allocator's cached blocks back first: with lora=None the save makes CPU copies of all weights.
    torch.cuda.empty_cache()
    compressor.save_trainable(path / "compressor.safetensors")
    torch.save(dict(step=step, opt=opt.state_dict(), sched=sched.state_dict(),
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), path / "state.pt")


def find_resume(run_dir, resume):
    if resume != "latest":
        return Path(resume)
    ck = sorted((p for p in run_dir.glob("step*") if (p / "state.pt").exists()), key=lambda p: int(p.name[4:]))
    if not ck:
        raise SystemExit(f"--resume: no checkpoint with state.pt in {run_dir}")
    return ck[-1]


def truncate_log(path, step):
    """Drop log lines past `step` (they were written after the checkpoint we resume from)."""
    if path.exists():
        rows = [r for r in read_jsonl(path) if r["step"] <= step]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model")
    ap.add_argument("--subset", type=int, help="first N training rows")
    ap.add_argument("--max_steps", type=int, help="total optimizer steps (overrides epochs; sets the schedule)")
    ap.add_argument("--resume", nargs="?", const="latest",
                    help="checkpoint dir; no value = latest in the run dir; auto = latest if any, else start")
    ap.add_argument("--run_name")
    ap.add_argument("--set", nargs="*", help="extra key=value config overrides")
    a = ap.parse_args()
    cfg = get_config(a)
    run_dir = Path(cfg["runs_dir"]) / (a.run_name or cfg.get("run_name") or "stage1")
    if a.resume == "auto":
        a.resume = "latest" if any((p / "state.pt").exists() for p in run_dir.glob("step*")) else None
    gb = cfg["micro_batch"] * cfg["accum"]

    # data first, so a missing cache fails before any model load
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    train = Data(cfg, cfg["train_split"], cfg["subset"], tok)
    evald = Data(cfg, cfg["eval_split"], cfg["n_eval"], tok)
    steps_per_epoch = len(train) // gb
    if steps_per_epoch == 0:
        raise SystemExit(f"{len(train)} training rows < global batch {gb}")
    total = cfg["max_steps"] if cfg["max_steps"] is not None else cfg["epochs"] * steps_per_epoch
    print(f"train {len(train)} rows ({cfg['train_split']}), eval {len(evald)} ({cfg['eval_split']}), global batch "
          f"{gb} = {cfg['micro_batch']} x {cfg['accum']}, {steps_per_epoch} steps/epoch, {total} steps, relay "
          f"{cfg['relay']}, read-out {cfg['readout']}, lora {cfg['lora']}, negatives {cfg['n_neg']} -> {run_dir}",
          flush=True)
    if total == 0:
        return

    set_seed(cfg["seed"])
    if cfg.get("max_mem_gb"):  # shared GPU: fail with a CUDA OOM in this process instead of starving others
        wait_for_memory(cfg["max_mem_gb"])
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, cfg["max_mem_gb"] * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    devices = sorted({str(torch.device(d)) for d in (cfg["device"], cfg["receiver_device"] or cfg["device"])})
    wrapper, _ = lmas.load_wrapper(cfg["model"], device=cfg["receiver_device"] or cfg["device"])
    receiver = Receiver(wrapper)
    comp = build_compressor(cfg, wrapper.model)
    if len(devices) > 1:
        print(f"compressor on {cfg['device']}, receiver on {cfg['receiver_device']}", flush=True)
    if cfg["grad_ckpt"]:  # both backbones; HF checkpoints only in train mode (Qwen3 has no dropout)
        for m in (comp.backbone, wrapper.model):
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
        wrapper.model.train()
    comp.train()
    named = [(n, p) for n, p in comp.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    nd = set(cfg["no_decay"] or [])
    opt = torch.optim.AdamW(
        [dict(params=[p for n, p in named if n not in nd], weight_decay=cfg["weight_decay"]),
         dict(params=[p for n, p in named if n in nd], weight_decay=0.0)],
        lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=cfg["eps"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, cfg["warmup_frac"]))
    loss_kw = {k: cfg[k] for k in LOSS_ARGS}
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.1f} M params in {len(params)} tensors", flush=True)

    step, last_state = 0, None
    run_dir.mkdir(parents=True, exist_ok=True)
    if a.resume:
        ck = find_resume(run_dir, a.resume)
        comp.load_trainable(ck / "compressor.safetensors")
        st = torch.load(ck / "state.pt", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["rng"])
        torch.cuda.set_rng_state(st["cuda_rng"])
        step, last_state = st["step"], ck / "state.pt"
        del st
        for f in ("train.jsonl", "eval.jsonl"):
            truncate_log(run_dir / f, step)
        print(f"resumed from {ck} at step {step}", flush=True)
    else:
        for f in ("train.jsonl", "eval.jsonl"):
            (run_dir / f).unlink(missing_ok=True)
        (run_dir / "step0000").mkdir(exist_ok=True)
        comp.save_trainable(run_dir / "step0000" / "compressor.safetensors")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(dict(cfg, run_dir=str(run_dir), total_steps=total,
                                                             steps_per_epoch=steps_per_epoch)))

    def do_eval():
        t = time.time()
        r = dict(step=step, **held_out(comp, receiver, evald, cfg), s=round(time.time() - t, 1))
        append_jsonl(run_dir / "eval.jsonl", r)
        print("eval " + json.dumps(r), flush=True)

    if step == 0 and cfg["eval_every"]:
        do_eval()
    for d in devices:
        torch.cuda.reset_peak_memory_stats(d)
    perm_epoch, perm = -1, None
    while step < total:
        t0 = time.time()
        epoch, k = divmod(step, steps_per_epoch)
        if epoch != perm_epoch:
            perm_epoch, perm = epoch, np.random.default_rng(cfg["seed"] + epoch).permutation(len(train))
        idx = perm[k * gb:(k + 1) * gb].tolist()
        mbs = [train.batch(idx[i:i + cfg["micro_batch"]]) for i in range(0, gb, cfg["micro_batch"])]
        logs = train_step(comp, receiver, mbs, loss_kw)
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip"]))
        lr = sched.get_last_lr()[0]
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = dict(step=step, epoch=epoch, lr=lr, **{k: round(v, 5) for k, v in logs.items()},
                   grad_norm=round(gn, 4), s_per_step=round(time.time() - t0, 2),
                   mem_gb=round(torch.cuda.max_memory_allocated(cfg["device"]) / 2**30, 1))
        if len(devices) > 1:
            rec["mem_recv_gb"] = round(torch.cuda.max_memory_allocated(cfg["receiver_device"]) / 2**30, 1)
        append_jsonl(run_dir / "train.jsonl", rec)
        print(json.dumps(rec), flush=True)
        if cfg["eval_every"] and step % cfg["eval_every"] == 0:
            do_eval()
        if (cfg["ckpt_every"] and step % cfg["ckpt_every"] == 0) or (step == total and cfg["ckpt_final"]):
            ck = run_dir / f"step{step:04d}"
            save_ckpt(ck, comp, opt, sched, step)
            if cfg["keep_state"] == "last" and last_state is not None and last_state != ck / "state.pt":
                last_state.unlink(missing_ok=True)
            last_state = ck / "state.pt"
            print(f"saved {ck}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
