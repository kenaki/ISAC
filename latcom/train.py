"""Stage 1 trainer: LoRA compressor between a frozen sender (cached trajectories) and a frozen receiver.

  python -m latcom.train --config latcom/configs/stage1_lora_4b.yaml --run_name stage1_lora_4b
  python -m latcom.train --config latcom/configs/smoke.yaml --subset 64 --max_steps 20 --run_name smoke_train
  python -m latcom.train ... --resume                  # continue from the latest step<NNNN>/ of the run
  python -m latcom.train ... --resume <run>/step0050   # or from a given checkpoint (step count continues)

A config may hold a `train:` section; its keys override the top-level ones (smoke.yaml shares its top
level with the baseline runner). Then named CLI flags, then `--set key=value ...`.

Plain loop: AdamW, cosine schedule with linear warm-up, micro-batches with gradient accumulation (the
total loss of each micro-batch is divided by the accumulation count once, before backward), clip.
Data order: a seeded permutation per epoch (seed + epoch), so a resumed run sees the same order.
Writes to runs/<run_name>/: config.yaml, train.jsonl (one line per optimizer step), eval.jsonl
(held-out J right / wrong / gap every `eval_every` steps and at step 0), step<NNNN>/ checkpoints
(compressor.safetensors = trainable tensors; state.pt = optimizer, scheduler, RNG). step0000/ holds
the initial trainable tensors, for check_ckpt.py.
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

from latcom import lmas
from latcom.cache_traj import load_traj
from latcom.common import append_jsonl, load_config, read_jsonl, set_seed
from latcom.compressor import Compressor
from latcom.losses import latcom_loss
from latcom.receiver import Receiver

DEFAULTS = dict(
    qa_dir="latcom/data/qa", traj_dir="latcom/data/traj", runs_dir="latcom/runs", train_split="train",
    subset=None, epochs=3, max_steps=None, micro_batch=16, accum=4, lr=1e-4, weight_decay=0.01,
    no_decay=["slots", "sender_marks", "sep"], betas=[0.9, 0.95], eps=1e-8, warmup_frac=0.05, clip=1.0,
    delta=0.57, tau=1.0, alpha=0.3, lam_con=0.5, lam_align=0.2, K=64, lora={}, seed=42,
    eval_every=50, ckpt_every=50, n_eval=64, eval_shift=1, eval_batch=16, grad_ckpt=False, max_mem_gb=None)
LOSS_KEYS = ["total", "task", "contrast", "align", "js", "anchor", "gap"]


def get_config(a):
    f = load_config(a.config)
    cli = dict(model=a.model, subset=a.subset, max_steps=a.max_steps)
    cfg = {**DEFAULTS, **{k: v for k, v in f.items() if k != "train"}, **(f.get("train") or {}),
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
            logs[k] += float(out[k]) / n
    return logs


class Data:
    """QA rows + cached trajectories of one split; `batch(idx)` builds a latcom_loss batch."""

    def __init__(self, cfg, split, n, tok):
        rows = read_jsonl(Path(cfg["qa_dir"]) / f"{split}.jsonl")
        self.rows = rows[:n] if n else rows
        ids = [r["id"] for r in self.rows]
        tcfg = dict(model=cfg["model"], out_dir=cfg["traj_dir"])
        try:
            self.Z, _ = load_traj(tcfg, split, ids)
        except FileNotFoundError as e:
            raise SystemExit(f"missing trajectory cache for split '{split}': {e.filename} "
                             f"(run: python -m latcom.cache_traj --model {cfg['model']} --split {split})")
        if len(self.Z) < len(self.rows):
            raise SystemExit(f"trajectory cache has {len(self.Z)} rows, need {len(self.rows)}")
        self.tok = tok

    def __len__(self):
        return len(self.rows)

    def batch(self, idx, z_idx=None):
        """idx: row indices; z_idx: rows whose trajectories to use (default idx)."""
        z_idx = idx if z_idx is None else z_idx
        rows = [self.rows[i] for i in idx]
        qs = [r["question"] for r in rows]
        enc = self.tok(qs, padding=True, return_tensors="pt")
        Z = torch.from_numpy(np.stack([self.Z[i] for i in z_idx]).astype(np.float32))
        return dict(question_ids=enc.input_ids.cuda(), question_mask=enc.attention_mask.cuda(),
                    Z=Z[:, None].cuda(), sender_mask=None, questions=qs,
                    targets=[r["target"] for r in rows], ids=[r["id"] for r in rows])


@torch.no_grad()
def held_out(compressor, receiver, data, cfg):
    """Mean J with the right trajectory and with the trajectory of row i - eval_shift (same question and
    target), on the fixed held-out set. Gap = J(wrong) - J(right); > 0 means the content helps."""
    compressor.eval()
    n, bs, sh = len(data), cfg["eval_batch"], cfg["eval_shift"]
    Jr, Jw = [], []
    for s in range(0, n, bs):
        idx = list(range(s, min(n, s + bs)))
        for z_idx, out in ((idx, Jr), ([(i - sh) % n for i in idx], Jw)):
            b = data.batch(idx, z_idx)
            M = compressor(b["question_ids"], b["question_mask"], b["Z"], b["sender_mask"])
            out += receiver.loss(M, b["questions"], b["targets"]).tolist()
    compressor.train()
    d = np.array(Jw) - np.array(Jr)
    return dict(J_right=float(np.mean(Jr)), J_wrong=float(np.mean(Jw)), gap=float(d.mean()),
                gap_se=float(d.std(ddof=1) / math.sqrt(len(d))), frac_gap_pos=float((d > 0).mean()), n=n)


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return float("inf")


def wait_for_memory(gb, poll=60):
    """GB10 memory is unified: wait until `gb` is free before loading, rather than push others into OOM."""
    if mem_available_gb() < gb:
        print(f"waiting for {gb} GB free (now {mem_available_gb():.0f} GB)", flush=True)
        while mem_available_gb() < gb:
            time.sleep(poll)
        print(f"{mem_available_gb():.0f} GB free, starting", flush=True)


def save_ckpt(path, compressor, opt, sched, step):
    path.mkdir(parents=True, exist_ok=True)
    compressor.save_trainable(path / "compressor.safetensors")
    torch.save(dict(step=step, opt=opt.state_dict(), sched=sched.state_dict(),
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), path / "state.pt")


def find_resume(run_dir, resume):
    if resume != "latest":
        return Path(resume)
    ck = sorted(p for p in run_dir.glob("step*") if (p / "state.pt").exists())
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
    ap.add_argument("--resume", nargs="?", const="latest", help="checkpoint dir, or latest in the run dir")
    ap.add_argument("--run_name")
    ap.add_argument("--set", nargs="*", help="extra key=value config overrides")
    a = ap.parse_args()
    cfg = get_config(a)
    run_dir = Path(cfg["runs_dir"]) / (a.run_name or cfg.get("run_name") or "stage1")
    gb = cfg["micro_batch"] * cfg["accum"]

    # data first, so a missing cache fails before any model load
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    train = Data(cfg, cfg["train_split"], cfg["subset"], tok)
    evald = Data(cfg, "eval", cfg["n_eval"], tok)
    steps_per_epoch = len(train) // gb
    if steps_per_epoch == 0:
        raise SystemExit(f"{len(train)} training rows < global batch {gb}")
    total = cfg["max_steps"] if cfg["max_steps"] is not None else cfg["epochs"] * steps_per_epoch
    print(f"train {len(train)} rows ({cfg['train_split']}), eval {len(evald)}, global batch {gb} = "
          f"{cfg['micro_batch']} x {cfg['accum']}, {steps_per_epoch} steps/epoch, {total} steps -> {run_dir}",
          flush=True)
    if total == 0:
        return

    set_seed(cfg["seed"])
    if cfg.get("max_mem_gb"):  # shared GPU: fail with a CUDA OOM in this process instead of starving others
        wait_for_memory(cfg["max_mem_gb"])
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, cfg["max_mem_gb"] * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    wrapper, _ = lmas.load_wrapper(cfg["model"])
    receiver = Receiver(wrapper)
    comp = Compressor(cfg["model"], K=cfg["K"], lora=cfg["lora"], realign=wrapper.model)
    if cfg["grad_ckpt"]:  # both backbones; HF checkpoints only in train mode (Qwen3 has no dropout)
        for m in (comp.backbone, wrapper.model):
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
        wrapper.model.train()
    comp.train()
    named = [(n, p) for n, p in comp.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    nd = set(cfg["no_decay"])
    opt = torch.optim.AdamW(
        [dict(params=[p for n, p in named if n not in nd], weight_decay=cfg["weight_decay"]),
         dict(params=[p for n, p in named if n in nd], weight_decay=0.0)],
        lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=cfg["eps"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, cfg["warmup_frac"]))
    loss_kw = {k: cfg[k] for k in ("delta", "tau", "alpha", "lam_con", "lam_align")}
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.1f} M params in {len(params)} tensors", flush=True)

    step = 0
    run_dir.mkdir(parents=True, exist_ok=True)
    if a.resume:
        ck = find_resume(run_dir, a.resume)
        comp.load_trainable(ck / "compressor.safetensors")
        st = torch.load(ck / "state.pt", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["rng"])
        torch.cuda.set_rng_state(st["cuda_rng"])
        step = st["step"]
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
    torch.cuda.reset_peak_memory_stats()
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
                   mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
        append_jsonl(run_dir / "train.jsonl", rec)
        print(json.dumps(rec), flush=True)
        if cfg["eval_every"] and step % cfg["eval_every"] == 0:
            do_eval()
        if (cfg["ckpt_every"] and step % cfg["ckpt_every"] == 0) or step == total:
            save_ckpt(run_dir / f"step{step:04d}", comp, opt, sched, step)
            print(f"saved {run_dir / f'step{step:04d}'}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
