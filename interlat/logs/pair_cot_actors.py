"""Pair per-game rollout results of the text actors and the latent actor (checkpoint 500, 274 games).

Run from the Interlat root:  python logs/pair_cot_actors.py [dir prefix for text actor B]
Reads logs/<run>/<variant>-{dev,test}/*.json (meta.success; meta.error holds the game file).
dev = 140 seen games, test = 134 unseen games.
"""
import glob
import json
import math
import os
import sys

LOGS = os.path.dirname(os.path.abspath(__file__))
B_PREFIX = sys.argv[1] if len(sys.argv) > 1 else "eval_cot500_s43/text"


def load(prefix):
    d = {}
    for split in ("dev", "test"):
        for f in glob.glob(os.path.join(LOGS, f"{prefix}-{split}", "*.json")):
            m = json.load(open(f))["meta"]
            d[(split, os.path.basename(f)[:-5])] = (bool(m.get("success")), m.get("error"))
    return d


RUNS = {
    "text A": "eval_cot500_s42/text",
    "text B": B_PREFIX,
    "latent": "eval_ds500/none",
    "latent, wrong task 1": "eval_ds500/cross_task",
    "latent, wrong task 2": "eval_ds500/cross_task_r2",
    "latent, wrong task 3": "eval_ds500/cross_task_r3",
    "latent actor, no message": "eval_ds500/no_comm",
}
R = {name: load(p) for name, p in RUNS.items()}
keys = sorted(R["text A"])

print(f"text B read from: {B_PREFIX}")
print("\n== completeness (expect 274 games each, same game files as text A) ==")
ok = True
for name, d in R.items():
    same = sum(1 for k in keys if k in d and d[k][1] == R["text A"][k][1])
    flag = "" if (len(d) == 274 and same == 274) else "   <-- INCOMPLETE OR MISMATCHED"
    ok = ok and not flag
    print(f"{name:26s} games {len(d):3d}  same game file {same:3d}{flag}")
if not ok:
    print("WARNING: at least one run is incomplete; numbers below use only games present in both runs of a pair.")

print("\n== single actors ==")
print(f"{'':26s} {'seen':>12s} {'unseen':>12s} {'all':>14s}")
for name, d in R.items():
    cells = []
    for split in ("dev", "test", None):
        ks = [k for k in d if split is None or k[0] == split]
        w = sum(d[k][0] for k in ks)
        cells.append(f"{w:3d}/{len(ks):3d} {100 * w / max(len(ks), 1):4.1f}%")
    print(f"{name:26s} {cells[0]:>12s} {cells[1]:>12s} {cells[2]:>14s}")


def pair(x, y):
    A, B = R[x], R[y]
    ks = [k for k in A if k in B]
    n = len(ks)
    if n == 0:
        print(f"{x} + {y}: no games in common")
        return None
    na = sum(A[k][0] for k in ks)
    nb = sum(B[k][0] for k in ks)
    ao = sum(A[k][0] and not B[k][0] for k in ks)
    bo = sum(B[k][0] and not A[k][0] for k in ks)
    ei = sum(A[k][0] or B[k][0] for k in ks)
    z = (ao - bo) / math.sqrt(ao + bo) if ao + bo else 0.0
    print(f"{x + ' + ' + y:38s} n={n:3d}  first {na:3d}  second {nb:3d}  first-only {ao:2d}  second-only {bo:2d}  "
          f"z={z:+.2f}  either {ei:3d} ({100 * ei / n:4.1f}%)  over best single {100 * (ei - max(na, nb)) / n:+5.1f} pts")
    return ei


print("\n== pairs: games won by at least one of the two ==")
for x, y in [("text A", "text B"), ("text A", "latent"), ("text B", "latent"),
             ("text A", "latent, wrong task 1"), ("text A", "latent, wrong task 2"), ("text A", "latent, wrong task 3"),
             ("text B", "latent, wrong task 1"), ("text B", "latent, wrong task 2"), ("text B", "latent, wrong task 3"),
             ("text A", "latent actor, no message"), ("text B", "latent actor, no message")]:
    pair(x, y)


def partner_test(base, p, q):
    """Same base actor, two candidate partners. Among games the base loses, which partner rescues more?"""
    A, P, Q = R[base], R[p], R[q]
    ks = [k for k in A if k in P and k in Q]
    lost = [k for k in ks if not A[k][0]]
    x = sum(P[k][0] and not Q[k][0] for k in lost)
    y = sum(Q[k][0] and not P[k][0] for k in lost)
    both = sum(P[k][0] and Q[k][0] for k in lost)
    z = (x - y) / math.sqrt(x + y) if x + y else 0.0
    print(f"base {base}: loses {len(lost):3d} of {len(ks)}.  rescued by both partners {both:2d};  only by {p} {x:2d};  "
          f"only by {q} {y:2d};  difference {x - y:+d} games ({100 * (x - y) / max(len(ks), 1):+.1f} pts), z={z:+.2f}")


print("\n== the test: is the latent actor a better partner than a second text actor? ==")
print("(positive difference = pairing with the latent actor wins more games than pairing with the other text actor)")
partner_test("text A", "latent", "text B")
partner_test("text B", "latent", "text A")
