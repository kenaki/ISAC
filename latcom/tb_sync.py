"""Mirror the trainer's logs into TensorBoard event files, so runs can be watched and compared in a browser.

The trainer writes runs/<run>/train.jsonl (one line per optimizer step) and eval.jsonl (held-out check
every `eval_every` steps). This script copies every numeric field of those lines into TensorBoard
scalars under <out>/<run>/, and with --watch keeps doing so while runs train. The jsonl files stay the
source of truth; the event files can be deleted and rebuilt at any time.

  python -m latcom.tb_sync                    # one pass over every run that has a train.jsonl
  python -m latcom.tb_sync --watch 30         # then again every 30 s (new lines only)
  tensorboard --logdir latcom/logs/tb --host 0.0.0.0 --port 6006

Scalars: train/<key> from train.jsonl (task, contrast, gap, lr, grad_norm, ...), eval/<key> from
eval.jsonl (J_right, J_wrong, gap, gap_se, ...) plus eval/gap_z = gap / gap_se. The x axis is the
optimizer step. A run whose log got shorter (a resume truncates it) is rebuilt from scratch.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

SKIP = {"step", "epoch", "n", "s"}  # not worth a chart
FILES = (("train.jsonl", "train"), ("eval.jsonl", "eval"))


def read_lines(path):
    """Complete JSON lines of a file that may be being appended to (a half-written last line is left)."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


def write_rows(writer, group, rows):
    for r in rows:
        for k, v in r.items():
            if k not in SKIP and isinstance(v, (int, float)) and not isinstance(v, bool):
                writer.add_scalar(f"{group}/{k}", v, r["step"])
        if group == "eval" and r.get("gap_se"):
            writer.add_scalar("eval/gap_z", r["gap"] / r["gap_se"], r["step"])


class Run:
    def __init__(self, run_dir, out_dir):
        self.dir, self.out = run_dir, out_dir / run_dir.name
        self.seen = {name: 0 for name, _ in FILES}
        self.writer = None

    def reset(self):
        if self.writer:
            self.writer.close()
        shutil.rmtree(self.out, ignore_errors=True)
        self.writer = SummaryWriter(str(self.out))
        self.seen = {name: 0 for name, _ in FILES}

    def sync(self):
        """Write the lines not yet mirrored; returns how many were added."""
        data = {name: read_lines(self.dir / name) for name, _ in FILES}
        if self.writer is None or any(len(data[name]) < self.seen[name] for name, _ in FILES):
            self.reset()
        added = 0
        for name, group in FILES:
            new = data[name][self.seen[name]:]
            write_rows(self.writer, group, new)
            self.seen[name] = len(data[name])
            added += len(new)
        if added:
            self.writer.flush()
        return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="latcom/runs")
    ap.add_argument("--out", default="latcom/logs/tb")
    ap.add_argument("--watch", type=float, help="poll every N seconds instead of exiting after one pass")
    a = ap.parse_args()
    runs_dir, out = Path(a.runs_dir), Path(a.out)
    runs = {}
    while True:
        for d in sorted(runs_dir.iterdir()):
            if (d / "train.jsonl").exists() and d.name not in runs:
                runs[d.name] = Run(d, out)
        for name, run in runs.items():
            n = run.sync()
            if n:
                print(f"{time.strftime('%H:%M:%S')} {name}: +{n} lines "
                      f"(train {run.seen['train.jsonl']}, eval {run.seen['eval.jsonl']})", flush=True)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
