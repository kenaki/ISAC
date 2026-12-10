#!/usr/bin/env python
"""Content labels for BIRD questions and sender notes, joined with the latent and text actors' results.

Two label sets, both read from text already on disk (no GPU):
  q_*  from the gold SQL, parsed with sqlglot: what the question needs. Diagnostic only: a gate never sees gold SQL.
  n_*  from the note text: what the sender said. Known before the actor runs, so a gate may use them.
       n_cov_* compare the note with the gold query (diagnostic only, like q_*).

Output: one row per (question, note) with both label sets and the two actors' results on that note.
Run in the container (sqlglot is there), from the Interlat root:
  docker exec -i interlat python /work/ISAC/scripts/bird/note_labels.py \
      --out /work/ISAC/results/bird-4b-gate/note_labels_val.csv
"""
import argparse, csv, glob, json, os, re, sqlite3
from collections import defaultdict

import sqlglot
from sqlglot import exp

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", default="data/bird/collect/full")
ap.add_argument("--latent_rows", default="results_bird/bird-4b-latent-s1-2000-val/rows.jsonl")
ap.add_argument("--text_rows", default="results_bird/bird-4b-text-s1-1000-val/rows.jsonl")
ap.add_argument("--out", required=True)
a = ap.parse_args()


def load_rows(path, arm):
    o = {}
    for l in open(path):
        r = json.loads(l)
        if r["arm"] == arm:
            o[(r["qid"], r["j"])] = int(bool(r["correct"]))
    return o


lat = load_rows(a.latent_rows, "latent")
txt = load_rows(a.text_rows, "text")
qids = sorted({q for q, _ in lat})
qs = {}
for l in open(os.path.join(a.run_dir, "questions.jsonl")):
    q = json.loads(l)
    if q["qid"] in set(qids):
        qs[q["qid"]] = q
notes = defaultdict(dict)
for fn in sorted(glob.glob(os.path.join(a.run_dir, "notes", "*.jsonl"))):
    for l in open(fn):
        n = json.loads(l)
        if n["qid"] in qs:
            notes[n["qid"]][n["j"]] = n

_schema = {}
orig = {}  # lower-case name -> name as written in the schema (first database that has it)


def schema(path):
    """lower-case table names, lower-case column names, for one database"""
    if path not in _schema:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        cols = set()
        for t in tables:
            for r in con.execute(f'PRAGMA table_info("{t}")'):
                cols.add(r[1].lower())
                orig.setdefault(r[1].lower(), r[1])
            orig.setdefault(t.lower(), t)
        con.close()
        _schema[path] = ({t.lower() for t in tables}, cols)
    return _schema[path]


# ---------- question labels from the gold SQL
def gold_labels(sql, tables_db, cols_db):
    try:
        t = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return {"q_parse_ok": 0}, set(), set()
    tabs = {x.name.lower() for x in t.find_all(exp.Table)} & tables_db
    cols = {x.name.lower() for x in t.find_all(exp.Column)} & cols_db
    aggs = [type(x).__name__.upper() for x in t.find_all(exp.AggFunc)]
    agg = ("none" if not aggs else "count" if set(aggs) <= {"COUNT"} else
           "max/min" if set(aggs) <= {"MAX", "MIN"} else "sum/avg" if set(aggs) <= {"SUM", "AVG"} else "mixed")
    where_nums = sum(1 for w in t.find_all(exp.Where) for x in w.find_all(exp.Literal) if not x.is_string)
    strs = sum(1 for x in t.find_all(exp.Literal) if x.is_string)
    arith = any(True for _ in t.find_all(exp.Div, exp.Mul, exp.Sub, exp.Add))
    return {
        "q_parse_ok": 1,
        "q_n_tables": len(tabs),
        "q_n_columns": len(cols),
        "q_join": int(any(True for _ in t.find_all(exp.Join))),
        "q_agg": agg,
        "q_group_by": int(any(True for _ in t.find_all(exp.Group))),
        "q_order_limit": int(any(True for _ in t.find_all(exp.Order)) and any(True for _ in t.find_all(exp.Limit))),
        "q_nested": int(sum(1 for _ in t.find_all(exp.Select)) > 1 or any(True for _ in t.find_all(exp.Union))),
        "q_arithmetic": int(arith),
        "q_case_cast": int(any(True for _ in t.find_all(exp.Case, exp.If, exp.Cast))),
        "q_distinct": int(any(True for _ in t.find_all(exp.Distinct))),
        "q_like": int(any(True for _ in t.find_all(exp.Like))),
        "q_n_str_literals": strs,
        "q_n_literals": strs + where_nums,
    }, tabs, cols


# ---------- note labels from the note text
TICK = re.compile(r"`([^`\n]+)`")
DQUOTE = re.compile(r'"([^"\n]{1,80})"')
NEG = re.compile(r"\bno\b|\bnot\b|n't\b|\bwithout\b|\bunnecessary\b", re.I)
QUOTED = re.compile(r"(?<![A-Za-z])'([^'\n]{1,80})'(?![A-Za-z])")
EQ_NUM = re.compile(r"(?:=|<|>|!=|<>|>=|<=)\s*-?\d+(?:\.\d+)?\b")
JOIN_W = re.compile(r"\bjoin", re.I)
FORMULA_W = re.compile(r"\bdivid|\bratio\b|\bpercent|\bmultipl|\bsubtract|\bdifference\b|[)`]\s*[/*]|[/*]\s*[(`]|\s[/*]\s", re.I)
ORDER_W = re.compile(r"\bhighest\b|\blowest\b|\btop\b|\bmaximum\b|\bminimum\b|\bdescending\b|\bascending\b|\bmost\b|\bleast\b|\border by\b|\brank", re.I)
COUNT_W = re.compile(r"\bcount\b|\bnumber of\b|\bhow many\b", re.I)
AVG_W = re.compile(r"\baverage\b|\bavg\b|\bsum\b|\btotal\b", re.I)
OP_CHARS = set("=<>'\"(),")
SQL_WORDS = {"SELECT", "FROM", "WHERE", "JOIN", "ON", "AND", "OR", "NOT", "NULL", "IS", "IN", "LIKE", "ORDER", "GROUP",
             "BY", "LIMIT", "DESC", "ASC", "DISTINCT", "COUNT", "SUM", "AVG", "MAX", "MIN", "CAST", "REAL", "INTEGER",
             "TEXT", "CASE", "WHEN", "THEN", "ELSE", "END", "IIF", "AS", "HAVING", "BETWEEN", "TRUE", "FALSE", "STRFTIME"}


def bounded(name):
    return re.compile(r"(?<![\w])" + re.escape(name) + r"(?![\w])", re.I)


_pat = {}


def names_in(spans_text, names):
    found = set()
    for nm in names:
        p = _pat.get(nm)
        if p is None:
            p = _pat[nm] = bounded(nm)
        if p.search(spans_text):
            found.add(nm)
    return found


def note_labels(text, tables_db, cols_db, gold_tabs, gold_cols):
    spans = TICK.findall(text)
    dq = DQUOTE.findall(text)
    joined = " | ".join(spans + dq)
    # names count when quoted with backticks or double quotes; names that cannot be plain English words
    # (underscore, digit, inner capital, space) also count when written bare
    odd = lambda nm: bool(re.search(r"[_\d ]|[a-z][A-Z]", nm))
    tabs = names_in(joined, tables_db) | names_in(text, {t for t in tables_db if odd(orig.get(t, t))})
    cols = names_in(joined, cols_db) | names_in(text, {c for c in cols_db if odd(orig.get(c, c))})
    # backtick spans that are a bare name (no operator, not a number) but match no table or column
    unknown, unk_list = 0, []
    for s in spans:
        s2 = s.strip()
        low = s2.lower()
        if not s2 or low in cols_db or low in tables_db:
            continue
        if any(c in OP_CHARS for c in s2) or len(s2) > 60:  # an expression, not a bare name
            continue
        if re.fullmatch(r"[\d.\-%]+", s2) or any(w.upper() in SQL_WORDS for w in s2.split()):
            continue
        if re.search(r"[+*/@%]| - ", s2) or s2.isupper() or low in ("none", "nan", "yyyy-mm-dd"):  # arithmetic, values, functions
            continue
        parts = low.split(".")
        if len(parts) == 2 and parts[1] in cols_db:  # table.column or alias.column
            continue
        unknown += 1
        unk_list.append(s2)
    quoted = QUOTED.findall(text) + [d for d in dq if d.lower() not in cols_db and d.lower() not in tables_db]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    join_said = any(JOIN_W.search(x) and not NEG.search(x) for x in sentences)
    return {
        "n_tables_named": len(tabs),
        "n_unknown_list": "; ".join(unk_list),
        "n_columns_named": len(cols),
        "n_unknown_names": unknown,
        "n_quoted_values": len(quoted),
        "n_literals": len(quoted) + len(EQ_NUM.findall(text)),
        "n_join_words": int(join_said),
        "n_formula": int(bool(FORMULA_W.search(text))),
        "n_order_words": int(bool(ORDER_W.search(text))),
        "n_count_words": int(bool(COUNT_W.search(text))),
        "n_sum_avg_words": int(bool(AVG_W.search(text))),
        "n_words": len(text.split()),
        "n_mentions_hint": int(bool(notes_flag(text))),
        "n_cov_tables": round(len(gold_tabs & tabs) / len(gold_tabs), 3) if gold_tabs else "",
        "n_cov_columns": round(len(gold_cols & cols) / len(gold_cols), 3) if gold_cols else "",
    }


def notes_flag(text):
    return re.search(r"\bthe hint\b", text, re.I)


rows = []
bad = 0
for qid in qids:
    q = qs[qid]
    tdb, cdb = schema(q["db_path"])
    g, gt, gc = gold_labels(q["gold_sql"], tdb, cdb)
    bad += 1 - g["q_parse_ok"]
    for j in range(4):
        n = notes[qid][j]
        rows.append({"qid": qid, "j": j, "db_id": q["db_id"], **g,
                     **note_labels(n["text"], tdb, cdb, gt, gc),
                     "latent": lat[(qid, j)], "text": txt[(qid, j)]})
keys = []
for r in rows:
    for k in r:
        if k not in keys:
            keys.append(k)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"{len(qids)} questions, {len(rows)} notes, gold parse failures {bad} -> {a.out}")
