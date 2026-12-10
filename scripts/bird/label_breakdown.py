#!/usr/bin/env python
"""Latent vs text on BIRD val, broken down by the content labels of note_labels.py, and gates built on those labels.

Reads results/bird-4b-gate/note_labels_val.csv (one row per question x note, with both actors' results).
Prints
  1. accuracy of each actor per label bin, the paired gap with a 95% interval (bootstrap over databases),
     and how many of the questions where latent beats text (4-note mean) fall in the bin
  2. leave-one-database-out gates: per label bin, or a small tree over all labels, route each note to the
     channel that did better on the other databases; gain over always-text with a bootstrap interval
Run anywhere with numpy (sklearn needed for the tree, it is in the container):
  docker exec -i interlat python /work/ISAC/scripts/bird/label_breakdown.py
"""
import argparse, csv, random
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="/work/ISAC/results/bird-4b-gate/note_labels_val.csv")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()

R = list(csv.DictReader(open(a.labels)))
L = np.array([int(r["latent"]) for r in R]); T = np.array([int(r["text"]) for r in R])
db = np.array([r["db_id"] for r in R]); qid = np.array([r["qid"] for r in R])
udb = sorted(set(db)); by_db = {d: np.where(db == d)[0] for d in udb}
rng = random.Random(0)
# latent-favored questions: 4-note latent mean > text mean
qD = defaultdict(int)
for i, q in enumerate(qid):
    qD[q] += L[i] - T[i]
fav = np.array([qD[q] > 0 for q in qid])
print(f"{len(set(qid))} questions, {len(R)} notes, {len(udb)} databases; latent {100*L.mean():.1f}, text {100*T.mean():.1f}; "
      f"questions where latent beats text over 4 notes: {sum(1 for v in qD.values() if v > 0)}")


def boot_idx():
    return np.concatenate([by_db[d] for d in rng.choices(udb, k=len(udb))])


BOOTS = [boot_idx() for _ in range(a.boot)]


def ci(f):
    v = np.array([f(ii) for ii in BOOTS])
    v = v[~np.isnan(v)]
    return np.percentile(v, [2.5, 97.5])


def num(k):
    return np.array([float(r[k]) if r[k] != "" else np.nan for r in R])


def bins_cut(x, edges, names):
    out = np.full(len(x), "", dtype=object)
    for (lo, hi), nm in zip(edges, names):
        out[(x >= lo) & (x <= hi)] = nm
    return out


LABELS = {  # name -> (bin array, deployable before the actor runs?)
    "q_n_tables": (bins_cut(num("q_n_tables"), [(0, 1), (2, 2), (3, 99)], ["1", "2", "3+"]), False),
    "q_n_columns": (bins_cut(num("q_n_columns"), [(0, 2), (3, 4), (5, 999)], ["1-2", "3-4", "5+"]), False),
    "q_join": (np.array([r["q_join"] for r in R], dtype=object), False),
    "q_agg": (np.array([r["q_agg"] for r in R], dtype=object), False),
    "q_group_by": (np.array([r["q_group_by"] for r in R], dtype=object), False),
    "q_order_limit": (np.array([r["q_order_limit"] for r in R], dtype=object), False),
    "q_nested": (np.array([r["q_nested"] for r in R], dtype=object), False),
    "q_arithmetic": (np.array([r["q_arithmetic"] for r in R], dtype=object), False),
    "q_case_cast": (np.array([r["q_case_cast"] for r in R], dtype=object), False),
    "q_n_literals": (bins_cut(num("q_n_literals"), [(0, 0), (1, 1), (2, 2), (3, 999)], ["0", "1", "2", "3+"]), False),
    "n_cov_tables": (bins_cut(num("n_cov_tables"), [(1, 1), (0, 0.999)], ["all", "some missing"]), False),
    "n_cov_columns": (bins_cut(num("n_cov_columns"), [(1, 1), (0, 0.999)], ["all", "some missing"]), False),
    "n_tables_named": (bins_cut(num("n_tables_named"), [(0, 1), (2, 2), (3, 99)], ["0-1", "2", "3+"]), True),
    "n_columns_named": (bins_cut(num("n_columns_named"), [(0, 3), (4, 5), (6, 999)], ["0-3", "4-5", "6+"]), True),
    "n_unknown_names": (bins_cut(num("n_unknown_names"), [(0, 0), (1, 99)], ["0", "1+"]), True),
    "n_quoted_values": (bins_cut(num("n_quoted_values"), [(0, 0), (1, 1), (2, 2), (3, 999)], ["0", "1", "2", "3+"]), True),
    "n_literals": (bins_cut(num("n_literals"), [(0, 0), (1, 1), (2, 2), (3, 999)], ["0", "1", "2", "3+"]), True),
    "n_join_words": (np.array([r["n_join_words"] for r in R], dtype=object), True),
    "n_formula": (np.array([r["n_formula"] for r in R], dtype=object), True),
    "n_order_words": (np.array([r["n_order_words"] for r in R], dtype=object), True),
    "n_count_words": (np.array([r["n_count_words"] for r in R], dtype=object), True),
    "n_sum_avg_words": (np.array([r["n_sum_avg_words"] for r in R], dtype=object), True),
    "n_mentions_hint": (np.array([r["n_mentions_hint"] for r in R], dtype=object), True),
}
w = num("n_words")
t1, t2 = np.percentile(w, [33.3, 66.7])
LABELS["n_words"] = (bins_cut(w, [(0, t1), (t1 + 1e-9, t2), (t2 + 1e-9, 1e9)],
                              [f"<={t1:.0f}", f"{t1:.0f}-{t2:.0f}", f">{t2:.0f}"]), True)

print("\n== 1. accuracy per label bin (% of notes; gap = latent - text, 95% interval over databases)")
print(f"{'label':16s} {'bin':13s} {'notes':>5s} {'latent':>6s} {'text':>6s} {'gap':>6s} {'interval':>15s} {'L-fav q':>7s}")
for name, (b, dep) in LABELS.items():
    for v in sorted(set(b) - {""}, key=lambda s: (len(s), s)):
        m = b == v
        if m.sum() < 8:
            continue
        lo, hi = ci(lambda ii: 100 * (L[ii][m[ii]].mean() - T[ii][m[ii]].mean()) if m[ii].any() else np.nan)
        nq = len(set(qid[m & fav]))
        print(f"{name + (' *' if dep else ''):16s} {v:13s} {m.sum():5d} {100*L[m].mean():6.1f} {100*T[m].mean():6.1f} "
              f"{100*(L[m].mean()-T[m].mean()):+6.1f} [{lo:+6.1f},{hi:+6.1f}] {nq:7d}")
    print()
print("* = known before the actor runs (a gate may use it); q_* and n_cov_* need the gold SQL (explanation only)")

print("\n== 2. leave-one-database-out gates: route each note to the channel that did better on the other databases")


def lodo_rule(b, min_n=20):
    pick = np.zeros(len(R), dtype=int)  # 1 = latent
    for d in udb:
        te = by_db[d]; tr = np.setdiff1d(np.arange(len(R)), te)
        for v in set(b[te]):
            s = tr[b[tr] == v]
            pick[te[b[te] == v]] = int(len(s) >= min_n and L[s].mean() > T[s].mean())
    return pick


def report(name, pick):
    out = np.where(pick == 1, L, T)
    lo, hi = ci(lambda ii: 100 * (out[ii].mean() - T[ii].mean()))
    print(f"  {name:34s} {100*out.mean():5.1f} vs text {100*T.mean():5.1f}  {100*(out.mean()-T.mean()):+5.2f} "
          f"[{lo:+5.2f},{hi:+5.2f}]  to latent {100*pick.mean():4.1f}% of notes")


for name, (b, dep) in LABELS.items():
    p = lodo_rule(b)
    if p.any():
        report(f"{name}{' *' if dep else ''}", p)
print("  (labels whose rule never picks latent on any held-out database are not listed: gain 0)")

try:
    from sklearn.tree import DecisionTreeRegressor
    cols_dep = ["n_tables_named", "n_columns_named", "n_unknown_names", "n_quoted_values", "n_literals", "n_join_words",
                "n_formula", "n_order_words", "n_count_words", "n_sum_avg_words", "n_words", "n_mentions_hint"]
    cols_all = cols_dep + ["q_n_tables", "q_n_columns", "q_join", "q_group_by", "q_order_limit", "q_nested",
                           "q_arithmetic", "q_case_cast", "q_n_literals", "n_cov_tables", "n_cov_columns"]
    D = (L - T).astype(float)
    for tag, cols in (("tree, note labels only *", cols_dep), ("tree, + gold-SQL labels", cols_all)):
        X = np.nan_to_num(np.column_stack([num(c) for c in cols]), nan=1.0)
        for depth in (2, 3):
            pick = np.zeros(len(R), dtype=int)
            for d in udb:
                te = by_db[d]; tr = np.setdiff1d(np.arange(len(R)), te)
                t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=40, random_state=0).fit(X[tr], D[tr])
                pick[te] = (t.predict(X[te]) > 0).astype(int)
            report(f"{tag}, depth {depth}", pick)
except ImportError:
    print("  (sklearn missing: tree gates skipped)")
print("  ceiling, best channel per note (in-sample):", round(100 * np.maximum(L, T).mean(), 1))
