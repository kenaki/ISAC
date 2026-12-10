#!/usr/bin/env python
"""Figures on the sender's word entropy on ALFWorld 4B: where it sits, what it predicts, clusters, and gates.

"Word entropy" = the entropy (nats) of the sender's next-token distribution at the moment it chose a word of
its plan. The collection stores the entropy *after* each plan token, so the value for token t is the stored
value at t-1, and the first token takes `h1_entropy`. A word's entropy is the sum over its token pieces.

Games: every game with one greedy play per channel (274 seen + unseen, 790 blind), plan 0 as the message.
Several games can share one message, so folds and bootstrap samples are drawn over messages.

Inputs  results/alfworld-4b-gate/{answers,answers_blind,features,features_blind,readback_p1_flags}.csv
        interlat/data/alfworld/gate/entropy_profiles.npz   (entropy_profiles.py, run in the container)
Outputs results/alfworld-4b-gate/entropy_viz/{1_words,2_one_plan,3_entropy_and_gates,4_clusters,5_gates_by_cluster}.png
        results/alfworld-4b-gate/entropy_viz/entropy_viz.json   (every number in the figures)

Run on the host from anywhere (numpy, pandas, scikit-learn, matplotlib; no GPU):
  python scripts/alfworld/entropy_viz.py
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--results", default=str(ROOT / "results/alfworld-4b-gate"))
ap.add_argument("--profiles", default=str(ROOT / "interlat/data/alfworld/gate/entropy_profiles.npz"))
ap.add_argument("--k", type=int, default=3, help="number of entropy clusters")
ap.add_argument("--repeats", type=int, default=20, help="fold assignments, averaged")
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--example", default="", help="message qid for the word-by-word figure (default: a flagged mug game)")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
R = Path(a.results)
OUT = R / "entropy_viz"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(a.seed)

ENT = ["h1_entropy", "ent_mean", "ent_max", "ent_std", "ent_first8", "ent_frac_gt1"]
TYPES = {"pick_and_place_simple": "place", "look_at_obj_in_light": "look", "pick_clean_then_place_in_recep": "clean",
         "pick_heat_then_place_in_recep": "heat", "pick_cool_then_place_in_recep": "cool",
         "pick_two_obj_and_place": "two"}

# ---------------------------------------------------------------- style
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LATENT, TEXT = "#257de0", "#f47230"                    # validated pair (dataviz validate_palette.js)
CLUSTER = ["#008a17", "#6a4ce2", "#ec4647"]            # validated all-pairs, light surface
MARK = ["o", "s", "^"]
ENTBAR = "#8a8a8a"                                     # entropy magnitudes stay neutral
GREYS = LinearSegmentedColormap.from_list("ent", ["#ffffff", "#d9d9d9", "#9a9a9a", "#4a4a4a"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 0,
                     "ytick.major.size": 0, "figure.facecolor": "white", "savefig.dpi": 200})


def title(ax, head, sub=""):
    ax.set_title(head, loc="left", fontsize=11, fontweight="bold", color=INK, pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.0, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom", ha="left")
        ax.title.set_position((0, 1.0))


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pm(v, nd=1):
    return f"{v:+.{nd}f}".replace("-", "\u2212")


def dotrows(ax, names, vals, cis, labels, xlim, zero):
    """One row per name: a dot with its interval, the name printed above the row."""
    yy = np.arange(len(names))[::-1]
    for yi, n, v, ci, lab in zip(yy, names, vals, cis, labels):
        ax.hlines(yi, ci[0], ci[1], color=ENTBAR, linewidth=1.5)
        ax.plot(v, yi, "o", color=INK, markersize=7, markeredgecolor="white", markeredgewidth=1.2)
        ax.text(ci[1] + 0.02 * (xlim[1] - xlim[0]), yi, lab, va="center", fontsize=9, color=INK)
        ax.text(xlim[0], yi + 0.22, n, va="bottom", ha="left", fontsize=8.8, color=INK)
    ax.axvline(zero, color=AXIS, linewidth=1)
    ax.set_yticks([])
    ax.set_ylim(-0.5, len(names) - 0.25)
    ax.set_xlim(*xlim)
    ax.spines["left"].set_visible(False)
    grid(ax, "x")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("saved", OUT / name)


# ---------------------------------------------------------------- data
ans, blind = pd.read_csv(R / "answers.csv"), pd.read_csv(R / "answers_blind.csv")
ans["folder"], ans["trial"] = ans.game.str.split("/").str[1], ans.game.str.split("/").str[2]
blind["folder"], blind["trial"], blind["set"] = blind.task_folder, blind.game.str.split("/").str[2], "blind"
keep = ["folder", "trial", "set", "message", "type", "latent_greedy", "text_greedy"]
g = pd.concat([ans[keep], blind[keep]], ignore_index=True).rename(columns={"latent_greedy": "L", "text_greedy": "T"})
rb = pd.read_csv(R / "readback_p1_flags.csv")[["task_folder", "trial", "flag0"]]             # flag0 = the flag on plan 0
g = g.merge(rb.rename(columns={"task_folder": "folder", "flag0": "flag"}), on=["folder", "trial"], how="left", validate="one_to_one")
assert g.flag.notna().all()
feat = pd.concat([pd.read_csv(R / "features.csv"), pd.read_csv(R / "features_blind.csv")])
feat = feat[feat.j == 0].set_index("qid")
for c in ENT + ["note_tokens", "other_appliances", "goal_object"]:
    g[c] = g.message.map(feat[c])
g["D"] = g["L"] - g["T"]
msgs = sorted(g.message.unique())
g["mid"] = g.message.map({m: i for i, m in enumerate(msgs)})
by_msg = [np.flatnonzero(g.mid.values == i) for i in range(len(msgs))]
N, M = len(g), len(msgs)
print(f"{N} games, {M} messages; latent {100 * g['L'].mean():.1f}%  text {100 * g['T'].mean():.1f}%  flagged {int(g.flag.sum())}")

z = np.load(a.profiles)
off, ent_after, pieces = z["offsets"], z["entropy"], z["pieces"]
pos_of = {q: i for i, q in enumerate(z["qids"])}


def chosen(q):
    """Pieces of message q and the entropy at the moment each piece was chosen."""
    i = pos_of[q]
    e = ent_after[off[i]:off[i + 1]]
    return pieces[off[i]:off[i + 1]], np.r_[feat.loc[q, "h1_entropy"], e[:-1]]


# ---------------------------------------------------------------- words
vocab = set()
for r in feat.loc[msgs].itertuples():
    vocab |= {r.goal_object, r.goal_target} | {x.split(":")[0] for x in r.room_types.split(";")}
STOP = set("a an the to of in on at for with and or but if is are be it its you your that this then there from by as "
           "not can may will have has into them they any all some each one two".split())
WORD = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]+")


def words_of(q):
    """[(word, entropy, lead)] for message q; lead = the whitespace before the word."""
    p, e = chosen(q)
    text = "".join(p)
    starts = np.cumsum([0] + [len(x) for x in p[:-1]])
    spans = [(m.start(), m.group()) for m in WORD.finditer(text)]
    ws = np.array([s for s, _ in spans])
    acc = np.zeros(len(spans))
    for s, x, v in zip(starts, p, e):
        k = len(x) - len(x.lstrip())
        j = np.searchsorted(ws, s + k, side="right") - 1 if k < len(x) else min(np.searchsorted(ws, s, side="right"), len(spans) - 1)
        acc[max(j, 0)] += v
    ends = [0] + [s + len(w) for s, w in spans[:-1]]
    return [(w, v, text[e0:s]) for (s, w), v, e0 in zip(spans, acc, ends)]


def word_class(w):
    lw = w.lower()
    if w.isdigit():
        return "numbers (cabinet 3)"
    if not w[0].isalpha():
        return "formatting and punctuation"
    if lw in vocab or lw.rstrip("s") in vocab:
        return "objects and places in the room"
    return "function words (the, to, if)" if lw in STOP else "all other words"


rows, obj_first = [], {}
for q in msgs:
    obj = feat.loc[q, "goal_object"]
    for w, v, _ in words_of(q):
        rows.append((q, w.lower(), word_class(w), v))
        if q not in obj_first and w.lower().rstrip("s") == obj:
            obj_first[q] = v
W = pd.DataFrame(rows, columns=["q", "w", "cls", "e"])
cls = W.groupby("cls").e.agg(["mean", "count", "sum"])
cls["share_entropy"], cls["share_words"] = cls["sum"] / cls["sum"].sum(), cls["count"] / cls["count"].sum()
cls = cls.sort_values("mean")
alpha = W[W.w.str.fullmatch(r"[a-z]{3,}")].groupby("w").e.agg(["mean", "count"])
alpha = alpha[alpha["count"] >= 400].sort_values("mean")
obj_e = np.array(list(obj_first.values()))
print(cls.round(3).to_string())
print(f"goal object, first mention: {len(obj_e)} plans, median {np.median(obj_e):.3f}, mean {obj_e.mean():.3f}, "
      f"share under 0.05 nats {np.mean(obj_e < 0.05):.2f}")

# ---------------------------------------------------------------- clusters (messages, no outcome used)
mf = feat.loc[msgs]
Z = StandardScaler().fit_transform(mf[ENT].values)
sil = {k: float(silhouette_score(Z, KMeans(k, n_init=20, random_state=a.seed).fit_predict(Z))) for k in range(2, 7)}
km = KMeans(a.k, n_init=20, random_state=a.seed).fit(Z)
order = np.argsort([mf.ent_mean.values[km.labels_ == c].mean() for c in range(a.k)])       # low -> high mean entropy
relabel = {old: new for new, old in enumerate(order)}
mlab = np.array([relabel[c] for c in km.labels_])
g["cluster"] = mlab[g.mid.values]
print("silhouette by k:", {k: round(v, 3) for k, v in sil.items()})


def cluster_name(c):
    """Name a cluster from its centre: entropy level over the plan, and the first word if it stands out."""
    rank = sorted(range(a.k), key=lambda k: mf.ent_mean.values[mlab == k].mean()).index(c)
    level = "low entropy" if rank == 0 else ("high entropy" if rank == a.k - 1 else "middle entropy")
    zf = (mf.h1_entropy.values[mlab == c].mean() - mf.h1_entropy.mean()) / mf.h1_entropy.std()
    return level + (", unsure first word" if zf > 0.4 else ", sure first word" if zf < -0.4 else "")


CNAME = [cluster_name(c) for c in range(a.k)]
CSHORT = [f"{'ABCDEF'[c]}" for c in range(a.k)]


def profile(q, n=20):
    _, e = chosen(q)
    idx = np.minimum(np.arange(len(e)) * n // len(e), n - 1)
    return np.array([e[idx == k].mean() for k in range(n)])


P = np.array([profile(q) for q in msgs])


# ---------------------------------------------------------------- cross-fitting and bootstrap over messages
def boot(stat, n=None):
    """95% interval of stat(game rows) over resampled messages."""
    out = []
    for _ in range(n or a.n_boot):
        rowsb = np.concatenate([by_msg[i] for i in rng.integers(0, M, M)])
        out.append(stat(rowsb))
    return [float(x) for x in np.nanpercentile(out, [2.5, 97.5])]


def crossfit(fit_predict):
    """Mean over fold assignments of fit_predict(train rows, test rows) -> a score per test game."""
    out = np.zeros(N)
    for _ in range(a.repeats):
        fold = rng.permutation(M)[g.mid.values] % 5
        for k in range(5):
            out[fold == k] += fit_predict(np.flatnonzero(fold != k), np.flatnonzero(fold == k))
    return out / a.repeats


def logit(X, y, w=None):
    def fp(tr, te):
        use = tr[w[tr] > 0] if w is not None else tr
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X[use]), y[use])
        return m.predict_proba(sc.transform(X[te]))[:, 1]
    return fp


L, T, D = g["L"].values.astype(float), g["T"].values.astype(float), g.D.values
Xent = g[ENT].values
onehot = np.array([[float(t == u) for u in TYPES] for t in g.type])
Xmain = np.c_[onehot, np.log(g.note_tokens), g.ent_mean, g.h1_entropy, g.other_appliances]
decided = (D != 0).astype(float)

# what the six entropy numbers can predict (cross-fitted AUROC)
targets = {"latent succeeds": (L, None), "text succeeds": (T, None),
           "which channel wins (games only one channel wins)": ((D > 0).astype(float), decided),
           "the readback check flags the game": (g.flag.values.astype(float), None)}
auc = {}
for name, (y, w) in targets.items():
    p = crossfit(logit(Xent, y, w))
    use = np.ones(N, bool) if w is None else w > 0

    def stat(r, y=y, p=p, use=use):
        r = r[use[r]]
        return roc_auc_score(y[r], p[r]) if 0 < y[r].sum() < len(r) else np.nan
    auc[name] = {"auroc": float(stat(np.arange(N))), "ci": boot(stat, 1000), "games": int(use.sum())}
    print(f"AUROC {name!r:60s} {auc[name]['auroc']:.3f} {np.round(auc[name]['ci'], 3)}")


# gates: share of plays sent latent per game -> success, gain over always latent
def lookup(tr, te):
    """Per entropy cluster, the channel that won more training games."""
    best = float(L[tr].mean() >= T[tr].mean())
    out = np.full(len(te), best)
    for c in range(a.k):
        m = tr[g.cluster.values[tr] == c]
        if len(m):
            out[g.cluster.values[te] == c] = float(L[m].mean() >= T[m].mean())
    return out


def threshold(fp):
    return lambda tr, te: (fp(tr, te) >= 0.5).astype(float)


send = {"always text": np.zeros(N),
        "learned gate on the six entropy numbers": crossfit(threshold(logit(Xent, (D > 0).astype(float), decided))),
        "learned gate, paper's main clues (type, length, 2 entropies, appliances)":
            crossfit(threshold(logit(Xmain, (D > 0).astype(float), decided))),
        "entropy cluster lookup": crossfit(lookup),
        "readback check (text when the first thought misnames the object)": 1.0 - g.flag.values}
gates = {}
for name, s in send.items():
    gain = s * L + (1 - s) * T - L
    gates[name] = {"success": float((L + gain).mean()), "gain_vs_latent": float(gain.mean()),
                   "ci": boot(lambda r, gain=gain: gain[r].mean()), "sent_latent": float(s.mean())}
    print(f"gate {name.splitlines()[0]:45s} {100 * gates[name]['gain_vs_latent']:+5.1f} "
          f"{np.round(100 * np.array(gates[name]['ci']), 1)}  latent on {100 * s.mean():.0f}%")
bl = g.set.values == "blind"
gates_blind_readback = float((g.flag.values * (T - L))[bl].mean())
print(f"readback check on the {bl.sum()} blind games only: {100 * gates_blind_readback:+.1f} over always latent, "
      f"{int(g.flag.values[bl].sum())} flagged")

# quintiles of the plan's mean word entropy
g["q5"] = pd.qcut(g.ent_mean, 5, labels=False)
quint = []
for b in range(5):
    m = (g.q5 == b).values
    quint.append({"lo": float(g.ent_mean[m].min()), "hi": float(g.ent_mean[m].max()), "mid": float(g.ent_mean[m].median()),
                  "n": int(m.sum()), "L": float(L[m].mean()), "T": float(T[m].mean()),
                  "L_ci": boot(lambda r: L[r[m[r]]].mean(), 1000), "T_ci": boot(lambda r: T[r[m[r]]].mean(), 1000)})

clus = []
for c in range(a.k):
    m = (g.cluster == c).values
    clus.append({"name": CNAME[c], "messages": int((mlab == c).sum()), "games": int(m.sum()),
                 "centre": {k: float(mf[k].values[mlab == c].mean()) for k in ENT + ["note_tokens"]},
                 "L": float(L[m].mean()), "T": float(T[m].mean()), "gap": float(D[m].mean()),
                 "L_ci": boot(lambda r: L[r[m[r]]].mean(), 1000), "T_ci": boot(lambda r: T[r[m[r]]].mean(), 1000),
                 "gap_ci": boot(lambda r: D[r[m[r]]].mean()), "flagged": float(g.flag.values[m].mean()),
                 "flagged_L": float(L[m & (g.flag.values == 1)].mean()), "flagged_T": float(T[m & (g.flag.values == 1)].mean()),
                 "types": {v: float((g.type[m] == k).mean()) for k, v in TYPES.items()}})
    print(f"cluster {CSHORT[c]} {CNAME[c]:55s} msgs {clus[-1]['messages']:4d} games {clus[-1]['games']:4d} "
          f"L {100 * clus[-1]['L']:.1f} T {100 * clus[-1]['T']:.1f} gap {100 * clus[-1]['gap']:+.1f} "
          f"{np.round(100 * np.array(clus[-1]['gap_ci']), 1)} flagged {100 * clus[-1]['flagged']:.1f}%")

json.dump({"games": N, "messages": M, "latent": float(L.mean()), "text": float(T.mean()),
           "word_classes": cls.reset_index().to_dict("records"),
           "goal_object_first_mention": {"plans": int(len(obj_e)), "median": float(np.median(obj_e)), "mean": float(obj_e.mean())},
           "silhouette_by_k": sil, "clusters": clus, "auroc": auc, "gates": gates,
           "readback_gain_blind_only": gates_blind_readback, "quintiles": quint, "settings": {k: str(Path(v).relative_to(ROOT)) if isinstance(v, str) and v.startswith(str(ROOT)) else v for k, v in vars(a).items()}},
          open(OUT / "entropy_viz.json", "w"), indent=1)

# ================================================================ figure 1: which words carry the entropy
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.75})
y = np.arange(len(cls))
ax1.barh(y, cls["mean"], height=0.36, color=ENTBAR)
ax1.set_yticks(y, cls.index, color=INK)
for yi, r in zip(y, cls.itertuples()):
    ax1.text(r.mean + 0.012, yi, f"{r.mean:.2f}   ({100 * r.share_entropy:.0f}% of all entropy, {100 * r.share_words:.0f}% of words)",
             va="center", fontsize=8.5, color=INK2)
ax1.set_xlim(0, 1.25)
ax1.set_xticks([0, 0.2, 0.4, 0.6])
ax1.set_xlabel("mean entropy per word (nats)", loc="left")
grid(ax1, "x")
title(ax1, "The sender is sure about objects and numbers", f"mean entropy when choosing a word, {len(W):,} words in {M} plans")
for ax, part, head, sub in ((ax2, alpha.tail(14), "Least certain words", "words used 400+ times"),
                            (ax3, alpha.head(14).iloc[::-1], "Most certain words", "words used 400+ times")):
    part = part.sort_values("mean")
    yy = np.arange(len(part))
    ax.barh(yy, part["mean"], height=0.55, color=ENTBAR)
    ax.set_yticks(yy, part.index, color=INK)
    for yi, v in zip(yy, part["mean"]):
        ax.text(v + 0.02, yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 1.3)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("mean entropy (nats)", loc="left")
    grid(ax, "x")
    title(ax, head, sub)
save(fig, "1_words.png")

# ================================================================ figure 2: one plan, word by word
ex = a.example
if not ex:
    cand = g[(g.flag == 1) & (g.goal_object == "mug") & (g.set == "unseen")]
    ex = (cand if len(cand) else g[g.flag == 1]).message.iloc[0]
exg = g[g.message == ex].iloc[0]
COLS, MAXL, VMAX = 92, 17, 2.0
lines, cur, col = [], [], 0
for w, v, lead in words_of(ex):
    nl = lead.count("\n")
    lead = " " if (lead and not nl) else ""
    if nl or col + len(lead) + len(w) > COLS:
        lines.append(cur)
        cur, col, lead = [], 0, ""
    cur.append((col + len(lead), w, v))
    col += len(lead) + len(w)
lines.append(cur)
lines = [ln for ln in lines if ln][:MAXL]
fw = 11.5
fs = fw * 0.92 * 72 / COLS / 0.602
fig = plt.figure(figsize=(fw, 0.30 * len(lines) + 1.7))
ax = fig.add_axes([0.04, 0.16, 0.92, 0.66])
ax.set_xlim(0, COLS)
ax.set_ylim(len(lines), 0)
ax.axis("off")
for i, ln in enumerate(lines):
    for x, w, v in ln:
        t = min(v / VMAX, 1.0)
        ax.add_patch(Rectangle((x, i + 0.06), len(w), 0.88, color=GREYS(t), linewidth=0))
        ax.text(x, i + 0.5, w, family="DejaVu Sans Mono", fontsize=fs, va="center", ha="left",
                color="white" if t > 0.55 else INK)
fig.text(0.04, 0.93, "One plan, word by word: darker = the sender was less sure which word to write",
         fontsize=11, fontweight="bold")
res = lambda ok: "solved" if ok else "failed"
fig.text(0.04, 0.875, f"Goal: \"{feat.loc[ex, 'goal']}\" (message {ex}, first {len(lines)} lines).   Sent as vectors: {res(exg['L'])}.   "
         f"Sent as text: {res(exg['T'])}.   Readback check: {'flagged' if exg.flag else 'not flagged'}.", fontsize=9, color=INK2)
cax = fig.add_axes([0.04, 0.07, 0.22, 0.028])
cax.imshow(np.linspace(0, 1, 200)[None], aspect="auto", cmap=GREYS, extent=[0, VMAX, 0, 1])
cax.set_yticks([])
cax.set_xticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2+"])
cax.tick_params(labelsize=8)
for s in cax.spines.values():
    s.set_visible(True)
fig.text(0.275, 0.075, "entropy when the word was chosen (nats)", fontsize=8.5, color=INK2)
save(fig, "2_one_plan.png")

# ================================================================ figure 3: entropy, success and gates
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1, 0.9, 1.1], "wspace": 0.3})
xs = np.array([q["mid"] for q in quint])
for key, col_, lab, dx in (("L", LATENT, "latent", -0.0012), ("T", TEXT, "text", 0.0012)):
    v = np.array([100 * q[key] for q in quint])
    ci = np.array([[100 * c for c in q[key + "_ci"]] for q in quint])
    ax1.vlines(xs + dx, ci[:, 0], ci[:, 1], color=col_, linewidth=1, alpha=0.55)
    ax1.plot(xs + dx, v, color=col_, linewidth=2, marker="o", markersize=6.5, markeredgecolor="white", markeredgewidth=1.2, label=lab)
ax1.set_ylim(30, 85)
ax1.set_yticks([40, 50, 60, 70, 80], ["40%", "50%", "60%", "70%", "80%"])
ax1.set_xlabel("mean word entropy of the plan (nats)\neach point = a fifth of the games", loc="left")
ax1.legend(frameon=False, loc="upper right", fontsize=9, handlelength=1.6)
grid(ax1)
title(ax1, "More entropy, harder game, both channels", f"games solved, {N:,} games; bars = 95% interval")

names = list(auc)
dotrows(ax2, names, [auc[n]["auroc"] for n in names], [auc[n]["ci"] for n in names],
        [f"{auc[n]['auroc']:.2f}" for n in names], (0.36, 0.74), 0.5)
ax2.set_xticks([0.4, 0.5, 0.6, 0.7])
ax2.set_xlabel("AUROC, cross-fitted (0.5 = guessing)", loc="left")
title(ax2, "It predicts difficulty, not the channel", "logistic model on six entropy numbers of the plan")

names = list(gates)
dotrows(ax3, names, [100 * gates[n]["gain_vs_latent"] for n in names], [100 * np.array(gates[n]["ci"]) for n in names],
        [pm(100 * gates[n]["gain_vs_latent"]) for n in names], (-4.5, 6.5), 0)
ax3.set_xticks([-4, -2, 0, 2, 4, 6], ["\u22124", "\u22122", "0", "+2", "+4", "+6"])
ax3.set_xlabel("points of success over always latent", loc="left")
title(ax3, "Gates that read entropy gain nothing", f"always latent = {100 * L.mean():.1f}%; line = 95% interval over messages")
save(fig, "3_entropy_and_gates.png")

# ================================================================ figure 4: clusters of plans
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1.05, 1, 0.9], "wspace": 0.42})
for c in range(a.k):
    m = mlab == c
    ax1.scatter(mf.h1_entropy.values[m], mf.ent_mean.values[m], s=16, marker=MARK[c], color=CLUSTER[c], alpha=0.55,
                linewidths=0.4, edgecolors="white", label=f"{CSHORT[c]}  {CNAME[c]} ({m.sum()} plans)")
for c in range(a.k):
    m = mlab == c
    cx, cy = mf.h1_entropy.values[m].mean(), mf.ent_mean.values[m].mean()
    ax1.scatter([cx], [cy], s=150, marker=MARK[c], color=CLUSTER[c], edgecolors="white", linewidths=2, zorder=5)
    ax1.annotate(CSHORT[c], (cx, cy), xytext=(9, 9), textcoords="offset points", fontsize=12, fontweight="bold", color=INK, zorder=6)
ax1.set_xlabel("entropy of the first word (nats)", loc="left")
ax1.set_ylabel("mean entropy over the plan (nats)", loc="top")
ax1.set_ylim(0.19, 0.56)
fig.legend(*ax1.get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.115, -0.09),
           ncol=a.k, handletextpad=0.3, columnspacing=2.5, markerscale=1.8)
grid(ax1, "both")
title(ax1, f"{a.k} clusters of plans by word entropy", f"k-means on six entropy numbers, {M} plans; large mark = centre")

xp = (np.arange(P.shape[1]) + 0.5) / P.shape[1] * 100
for c in range(a.k):
    yv = P[mlab == c].mean(0)
    ax2.plot(xp, yv, color=CLUSTER[c], linewidth=2, marker=MARK[c], markersize=4.5, markeredgecolor="white", markeredgewidth=0.6)
    ax2.text(xp[9], yv[9] + 0.012, CSHORT[c], color=INK, fontsize=11, fontweight="bold", va="bottom", ha="center")
ax2.set_xlim(0, 101)
ax2.set_xticks([0, 25, 50, 75, 100], ["start", "25%", "50%", "75%", "end"])
ax2.set_xlabel("position in the plan", loc="left")
grid(ax2)
title(ax2, "They differ in level along the whole plan", "mean entropy per token along the plan, 20 slices")

tt = list(TYPES.values())
H = np.array([[100 * cl["types"][t] for t in tt] for cl in clus])
ax3.imshow(H, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#6aabf1", "#1b64be"]), vmin=0, vmax=45, aspect="auto")
for i in range(a.k):
    for j in range(len(tt)):
        ax3.text(j, i, f"{H[i, j]:.0f}%", ha="center", va="center", fontsize=9, color="white" if H[i, j] > 30 else INK)
ax3.set_xticks(range(len(tt)), tt, color=INK, fontsize=8.5)
ax3.set_yticks(range(a.k), [f"{CSHORT[c]}  ({clus[c]['games']} games)" for c in range(a.k)], color=INK)
for s in ax3.spines.values():
    s.set_visible(False)
ax3.set_xticks(np.arange(-0.5, len(tt)), minor=True)
ax3.set_yticks(np.arange(-0.5, a.k), minor=True)
ax3.grid(which="minor", color="white", linewidth=2)
ax3.tick_params(which="minor", length=0)
ax3.set_xlabel("task type (share of the cluster's games)", loc="left")
title(ax3, "The clusters follow the task type", "each row adds to 100%")
save(fig, "4_clusters.png")

# ================================================================ figure 5: the gates inside each cluster
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 3.6), gridspec_kw={"width_ratios": [1.2, 0.8, 1], "wspace": 0.3})
yy = np.arange(a.k)[::-1]
rowlab = [f"{CSHORT[c]}  {CNAME[c].replace(', ', chr(10))}" for c in range(a.k)]
for yi, cl in zip(yy, clus):
    ax1.hlines(yi, 100 * min(cl["L"], cl["T"]), 100 * max(cl["L"], cl["T"]), color=AXIS, linewidth=2, zorder=1)
    if abs(cl["L"] - cl["T"]) < 0.012:                      # the two dots would hide each other: draw half discs
        ax1.plot(100 * cl["L"], yi, marker=matplotlib.markers.MarkerStyle("o", fillstyle="left"), color=LATENT,
                 markerfacecoloralt=TEXT, markersize=9, markeredgecolor="white", markeredgewidth=1.5, zorder=4)
    for key, col_ in (("L", LATENT), ("T", TEXT)):
        ax1.plot(100 * cl[key], yi, "o", color=col_, markersize=9, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    lo, hi = sorted([("latent", cl["L"]), ("text", cl["T"])], key=lambda t: t[1])
    ax1.text(100 * lo[1] - 1.4, yi, f"{lo[0]} {100 * lo[1]:.1f}%", ha="right", va="center", fontsize=8.5, color=INK)
    ax1.text(100 * hi[1] + 1.4, yi, f"{hi[0]} {100 * hi[1]:.1f}%", ha="left", va="center", fontsize=8.5, color=INK)
ax1.set_yticks(yy, rowlab, color=INK, fontsize=8.5)
ax1.set_ylim(-0.6, a.k - 0.4)
ax1.set_xlim(35, 90)
ax1.set_xticks([40, 50, 60, 70, 80], ["40%", "50%", "60%", "70%", "80%"])
ax1.plot([], [], "o", color=LATENT, label="latent")
ax1.plot([], [], "o", color=TEXT, label="text")
ax1.legend(frameon=False, fontsize=8.5, loc="lower right", ncol=2, handletextpad=0.1, columnspacing=1)
ax1.spines["left"].set_visible(False)
grid(ax1, "x")
title(ax1, "Clusters differ in difficulty, not in the better channel", "games solved per entropy cluster")

for yi, cl in zip(yy, clus):
    v, ci = 100 * cl["gap"], 100 * np.array(cl["gap_ci"])
    ax2.hlines(yi, ci[0], ci[1], color=ENTBAR, linewidth=1.5)
    ax2.plot(v, yi, "o", color=INK, markersize=7, markeredgecolor="white", markeredgewidth=1.2)
    ax2.text(ci[1] + 0.6, yi, pm(v), va="center", fontsize=9, color=INK)
ax2.axvline(0, color=AXIS, linewidth=1)
ax2.set_yticks(yy, [CSHORT[c] for c in range(a.k)], color=INK, fontweight="bold")
ax2.set_ylim(-0.6, a.k - 0.4)
ax2.set_xlim(-13, 15)
ax2.set_xticks([-10, -5, 0, 5, 10], ["−10", "−5", "0", "+5", "+10"])
ax2.set_xlabel("latent minus text (points)", loc="left")
ax2.spines["left"].set_visible(False)
grid(ax2, "x")
title(ax2, "Every gap includes zero", "95% interval over messages")

for yi, cl in zip(yy, clus):
    ax3.barh(yi, 100 * cl["flagged"], height=0.42, color=ENTBAR)
    ax3.text(100 * cl["flagged"] + 0.35, yi, f"{100 * cl['flagged']:.1f}% flagged; on those games latent solves {100 * cl['flagged_L']:.0f}%, "
             f"text {100 * cl['flagged_T']:.0f}%", va="center", fontsize=8.5, color=INK2)
ax3.set_yticks(yy, [CSHORT[c] for c in range(a.k)], color=INK, fontweight="bold")
ax3.set_ylim(-0.6, a.k - 0.4)
ax3.set_xlim(0, 42)
ax3.set_xticks([0, 5, 10, 15], ["0%", "5%", "10%", "15%"])
ax3.spines["bottom"].set_bounds(0, 15)
ax3.set_xlabel("games the readback check flags", loc="left")
grid(ax3, "x")
title(ax3, "The readback check flags games in every cluster", "flag = the receiver's first thought misnames the goal object")
save(fig, "5_gates_by_cluster.png")
