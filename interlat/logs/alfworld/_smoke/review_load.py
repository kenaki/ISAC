"""Review check (temporary): time and memory of loading the full ALFWorld message set the way training does.
Run from interlat/:  python logs/alfworld/_smoke/review_load.py
"""
import sys
import threading
import time

sys.path.insert(0, "core_training")
peak = {"anon": 0, "file": 0, "rss": 0}
stop = False


def status():
    d = {}
    for l in open("/proc/self/status"):
        k, _, v = l.partition(":")
        if k in ("VmRSS", "RssAnon", "RssFile", "VmHWM"):
            d[k] = int(v.split()[0]) / 2**20
    return d


def watch():
    while not stop:
        s = status()
        peak["anon"] = max(peak["anon"], s["RssAnon"])
        peak["file"] = max(peak["file"], s["RssFile"])
        peak["rss"] = max(peak["rss"], s["VmRSS"])
        time.sleep(0.5)


threading.Thread(target=watch, daemon=True).start()
t0 = time.time()
from hidden_state_loader import HiddenStateLoader  # noqa: E402

L = HiddenStateLoader("data/alfworld/train/full/hidden")
t1 = time.time()
stop = True
time.sleep(1)
s = status()
n = sum(v["hidden_state"].shape[0] for v in L.id_to_data.values())
k = next(iter(L.id_to_data.values()))["hidden_state"]
print(f"REVIEW load: {len(L.id_to_data)} games, {n} rows, dtype {k.dtype}, {t1 - t0:.0f} s | peak RSS {peak['rss']:.1f} GiB "
      f"(anonymous {peak['anon']:.1f}, file-backed {peak['file']:.1f}), VmHWM {s['VmHWM']:.1f} | after load: RSS {s['VmRSS']:.1f} "
      f"(anonymous {s['RssAnon']:.1f}, file-backed {s['RssFile']:.1f})", flush=True)
