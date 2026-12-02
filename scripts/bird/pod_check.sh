#!/usr/bin/env bash
# The check before the long run (POD.md step 4): a few real training steps of each actor on every GPU
# of this machine, then one table: did it run, memory per GPU, free RAM, seconds per step, and what
# 3,000 steps would take and cost.
#
#   bash scripts/bird/pod_check.sh          env: STEPS (10), PRICE (USD per hour of this pod, default 8.76),
#                                                KEEP_CHECK=1 to keep the check runs (9 GB each)
# Everything pod_train.sh reads (BS, MODEL, DATA, MEMFRAC, BENCH, PREP, MAXLEN, DATA_JSON, NO_DUMP) passes through.
# TOTAL (3000) = the number of steps the time and cost are projected to; EVAL_STEPS (250) = how often the long
# run validates and saves, for the same projection.
#
# With TRIM=1 (each batch cut to its longest example) there is a third run first, `check-worst`: WORST_STEPS (3)
# steps of the latent actor on the WORST_N (64) longest examples of the training file only, each padded to
# MAXLEN (TRIM=0). Memory grows with the batch's length and with its number of supervised tokens, and the steps
# of the other two runs hold whatever their first batches happen to hold. ALFWorld: the longest batch of a
# 3,000-step run is about 8% longer than the longest of the first ten steps, and at 4 games per card a run meets
# about 30 batches with two of the 64 longest games and, one run in three, a batch with three (at 2 per card:
# about 10 batches with two). In `check-worst` every batch holds only these games, BS of them per card, so its
# memory is the run's ceiling. The latent actor holds three sets of scores over the vocabulary where the text
# actor holds one, so it covers both.
# Pass rule: the largest memory any process had allocated stays under 92% of the card. NO_WORST=1 skips this
# run. The subset is written next to the training file as worst_<file>. CARD_MIB = the card's memory when
# nvidia-smi does not report it (the Spark).
#
# If the longest examples do not run, the two actor runs are skipped: the answer is already "not at this BS".
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
STEPS=${STEPS:-10}
HALF=$(( STEPS / 2 ))
export PRICE=${PRICE:-8.76}
export BENCH=${BENCH:-bird} TOTAL=${TOTAL:-3000}
export EVERY=${EVAL_STEPS:-250}
L=logs/$BENCH
cd "$ROOT/interlat"
mkdir -p $L runs   # a fresh pod has neither folder yet
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f /workspace/venv/bin/activate ]; then source /workspace/venv/bin/activate; fi
WORST=
if [ "${TRIM:-}" = 1 ] && [ -z "${NO_WORST:-}" ]; then
  WORST=1; W=${WORST_STEPS:-3}
  D=${DATA:-data/$BENCH/train/full}; J=${DATA_JSON:-data.json}
  python - "$D/$J" "$D/worst_$J" "${WORST_N:-64}" <<'PY'
import json, sys
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
games = json.load(open(src))
games.sort(key=lambda g: -sum(len(t["value"]) for t in g["conversations"]))   # characters: close enough to tokens
json.dump(games[:n], open(dst, "w"))
print(f"worst-case set: the {min(n, len(games))} longest of {len(games)} examples -> {dst}")
PY
  rm -rf runs/check-worst
  # a quarter of the subset is its validation split, so that pass is not left with 3 examples for all cards
  TRIM=0 EVAL_RATIO=0.25 DATA_JSON=worst_$J STEPS=$W EVAL_STEPS=$W SAVE_STEPS=$W RUN=check-worst \
    bash "$ROOT/scripts/bird/pod_train.sh" latent > "$L/check_worst.out" 2>&1
  echo "check worst case (latent, the longest examples): exit $?  ($(tail -1 $L/check_worst.out | cut -c1-110))"
fi
WORST_OK=1
if [ -n "$WORST" ] && ! grep -q "train check-worst finished" "$L/check_worst.out"; then WORST_OK=; fi
export WORST WORST_OK
if [ -n "$WORST_OK" ]; then
  for arm in latent text; do
    rm -rf "runs/check-$arm"
    STEPS=$STEPS EVAL_STEPS=$HALF SAVE_STEPS=$HALF RUN=check-$arm bash "$ROOT/scripts/bird/pod_train.sh" "$arm" \
      > "$L/check_$arm.out" 2>&1
    echo "check $arm: exit $?  ($(tail -1 $L/check_$arm.out | cut -c1-110))"
  done
else
  echo "the longest examples did not run, so the two actor runs are skipped"
fi
python - "$STEPS" <<'PY'
import glob, os, re, subprocess, sys
steps = int(sys.argv[1]); price = float(os.environ["PRICE"]); L = "logs/" + os.environ["BENCH"]; total_steps = int(os.environ["TOTAL"])
every = int(os.environ["EVERY"]); no_dump = os.environ.get("NO_DUMP") == "1"
try:
    total = [int(x) for x in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True).split()]
except Exception:
    total = [int(os.environ["CARD_MIB"])] if os.environ.get("CARD_MIB") else []


def read(run, arm):
    """What one check run left: did it finish, per-card peaks sampled by nvidia-smi, lowest free RAM and the
    pod's RAM limit if it has one, the allocator's own peaks (one line per process, printed when it exits)."""
    out = open(f"{L}/check_{arm}.out").read() if os.path.exists(f"{L}/check_{arm}.out") else ""
    p = f"{L}/train_{run}.log"
    log = open(p, errors="replace").read().replace("\r", "\n") if os.path.exists(p) else ""
    ran = f"train {run} finished" in out and bool(glob.glob(f"runs/{run}/checkpoint-*/model*.safetensors"))
    peaks, ram, limit = None, None, None
    if os.path.exists(f"{L}/train_{run}_mem.log"):
        for line in open(f"{L}/train_{run}_mem.log"):
            m = re.search(r"gpu MiB: (.*?)\| ram: (\d+) used, (\d+) available(?: \(pod limit (\d+)\))?", line)
            if not m:
                continue
            g = [int(x) for x in m.group(1).split() if x.isdigit()]
            if g:
                peaks = g if peaks is None else [max(a, b) for a, b in zip(peaks, g)]
            ram = int(m.group(3)) if ram is None else min(ram, int(m.group(3)))
            limit = int(m.group(4)) if m.group(4) else limit
    exact = [(float(a), float(b)) for a, b in re.findall(r"ISAC peak GPU memory: allocated ([\d.]+) GiB, reserved ([\d.]+) GiB", log)]
    alloc = max((a for a, _ in exact), default=None)
    oom = "out of memory" in log.lower()
    return dict(out=out, log=log, ran=ran, peaks=peaks, ram=ram, limit=limit, alloc=alloc, n_proc=len(exact), oom=oom,
                clean=ran and "Traceback" not in log and (ram is None or ram > 8000))


ok_all = True
limit = None
if os.environ.get("WORST"):
    w = read("check-worst", "worst")
    limit = w["limit"]
    share = w["alloc"] * 1024 / total[0] if w["alloc"] and total else None
    w_ok = w["clean"] and (share is None or share < 0.92)
    ok_all &= w_ok
    print("\nworst case (latent actor on the longest examples only, padded to the full length):")
    if w["alloc"] and not w["ran"]:
        print(f"  it stopped with {w['alloc']:.1f} GiB allocated in a process")
    elif w["alloc"]:
        print(f"  largest memory allocated in a process: {w['alloc']:.1f} GiB"
              + (f" = {share:.0%} of the card (must stay under 92%)" if share is not None else " (card size unknown: set CARD_MIB)")
              + f"; {w['n_proc']} process(es) reported")
    print(f"  ran: {'yes' if w['ran'] else 'NO'}; sampled GPU peak MiB: {' '.join(map(str, w['peaks'])) if w['peaks'] else 'n/a'}"
          + (f"; lowest free RAM {w['ram']} MiB" if w["ram"] is not None else "")
          + ("" if w_ok else "   <-- look at this"))
    if w["oom"]:
        print("  OUT OF MEMORY on the longest batches: put fewer examples on a GPU (BS=2 in front of the command; "
              "BS=1 if this was BS=2) and run the check again")
    elif share is not None and share >= 0.92:
        print("  too close to the card's size for a long run: put fewer examples on a GPU (BS=2 in front of the "
              "command) and run the check again")

arms = ("latent", "text") if os.environ.get("WORST_OK") else ()
if arms:
    print(f"\n{'actor':8} {'ran':5} {'GPU peak MiB (per card)':34} {'RAM free min':13} {'s/step':7} {f'{total_steps:,} steps':12} {'cost':7}")
for arm in arms:
    r = read(f"check-{arm}", arm)
    limit = r["limit"] or limit
    log, peaks, ram = r["log"], r["peaks"], r["ram"]
    t = {}
    # the training bar only: a validation bar is followed by tqdm's cursor-up code (ESC [ A) and may have the same total
    for k, mm, ss in re.findall(rf"\b(\d+)/{steps} \[(\d+):(\d+)<[^\]]*\](?!\s*\x1b\[A)", log):
        t.setdefault(int(k), int(mm) * 60 + int(ss))   # first time the bar shows step k (it redraws during saves)
    half = steps // 2   # the validation pass and the save happen after step `half`; time the steps after them
    sps = (t[steps] - t[half + 1]) / (steps - half - 1) if steps in t and half + 1 in t and steps - half > 1 else None
    # what the steps alone do not show: one validation pass + save every `every` steps (measured here after step
    # `half`), and, unless NO_DUMP=1, the print of every parameter's statistics every 50 steps (measured at step 0)
    extra = None
    if sps and half in t and 1 in t:
        extra = max(0.0, t[half + 1] - t[half] - sps) * (total_steps // every)
        if not no_dump:
            extra += max(0.0, t[1] - sps) * (total_steps // 50)
    hours = (sps * total_steps + (extra or 0.0)) / 3600 if sps else None
    fits = (not peaks) or (not total) or max(p / tt for p, tt in zip(peaks, total)) < 0.92
    ok = r["clean"] and fits
    ok_all &= ok
    print(f"{arm:8} {'yes' if r['ran'] else 'NO':5} {(' '.join(map(str, peaks)) if peaks else 'n/a'):34} "
          f"{(str(ram) + ' MiB') if ram is not None else 'n/a':13} {f'{sps:.1f}' if sps else 'n/a':7} "
          f"{f'{hours:.1f} h' if hours else 'n/a':12} {f'${hours * price:.0f}' if hours else 'n/a':7}"
          + ("" if ok else "   <-- look at this"))
    if sps and extra is not None:
        print(f"         of which validation, saves{'' if no_dump else ' and parameter prints'}: {extra / 60:.0f} min"
              + ("" if no_dump else "  (NO_DUMP=1 removes the parameter prints)"))
    if r["alloc"]:
        print(f"         largest memory allocated in a process: {r['alloc']:.1f} GiB")
if total and arms:
    print(f"card memory: {total[0]} MiB each; these two runs pass with every card's sampled peak under 92% of it")
if limit:
    print(f"RAM: the pod's own limit is {limit} MiB; 'RAM free min' is measured against it")
else:
    print("RAM: no container limit found, so 'RAM free min' is the whole machine's free memory")
if arms:
    print("s/step is the mean of the last few steps and their batches differ in length: read the hours as +-25%")
print("\nRESULT:", "PASS: start the run (POD.md step 5)" if ok_all else f"NOT PASSED: read {L}/train_check-*.log before the long run")
PY
if [ -z "${KEEP_CHECK:-}" ]; then rm -rf runs/check-latent runs/check-text runs/check-worst; fi
