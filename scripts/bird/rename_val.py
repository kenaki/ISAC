#!/usr/bin/env python
"""Rename test: do the trained actors read names out of the message, or recall the 69 training schemas?

Builds a copy of the validation questions in which every table and column has a new, realistic name
(synonyms, abbreviations, a different case style), consistently in the database, the schema the sender
sees, the hint, the sender's notes and the gold SQL. The data in the databases is unchanged, so a
predicted query is still scored against the original gold result. The output is a collection folder in
the layout states_hf.py and eval_actor.py read; only the state pass and the scoring are run afterwards.

One name map per database (a test: the actor has never seen any of the new names). Training-time
augmentation would draw a fresh map per question.

  python /work/ISAC/scripts/bird/rename_val.py --src data/bird/collect/full \
      --qid_file data/bird/train/full/val_qids.txt --out data/bird/collect/rename_val
  python /work/ISAC/scripts/bird/states_hf.py --run_dir data/bird/collect/rename_val
  python /work/ISAC/scripts/bird/eval_actor.py --ckpt runs/bird-4b-latent-s1/checkpoint-2000 --split train \
      --run_dir data/bird/collect/rename_val --out results_bird/bird-4b-latent-s1-2000-val-renamed \
      --arms latent,wrong,text,none

Checks (written to <out>/report.json; a database that fails one is left out):
  - every table and column renamed in the copy, and no foreign key still pointing at an old name
  - the renamed gold SQL returns the same rows on the renamed copy as the gold SQL on the original
  - no old name left in a note or hint inside backticks, in table.column form, or in an identifier-like name
"""
import argparse
import json
import os
import random
import re
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from common import PROMPTS, chat, result_hash, run_sql, schema_text  # noqa: E402

# Word-level synonyms and abbreviations a real schema could use. Several options per word; one is drawn.
SYN = {
    "id": ["ref", "no", "num", "key_no"], "name": ["title", "label", "nm"], "date": ["dt", "day"],
    "country": ["nation"], "code": ["cd", "tag_code"], "product": ["item", "prod"], "year": ["yr"],
    "state": ["st", "province_code"], "modified": ["changed", "updated"], "city": ["town"],
    "order": ["purchase", "ord"], "type": ["kind", "variety"], "address": ["addr", "location_text"],
    "last": ["final", "lst"], "sales": ["revenue", "turnover"], "time": ["tm", "clock"],
    "first": ["given", "initial"], "description": ["details", "summary"], "number": ["num", "no"],
    "user": ["member", "account"], "post": ["entry", "message"], "business": ["firm", "venture"],
    "customer": ["client", "buyer"], "title": ["heading", "caption"], "movie": ["film_item", "picture"],
    "region": ["zone", "territory_area"], "label": ["tag", "caption_label"], "category": ["cat", "class_name"],
    "person": ["individual", "human"], "price": ["charge", "amount"], "gender": ["sex"],
    "population": ["pop", "inhabitants"], "value": ["val", "amt"], "phone": ["tel", "telephone"],
    "birth": ["born", "nativity"], "area": ["surface", "extent"], "location": ["place", "site"],
    "status": ["stat", "condition"], "language": ["lang", "tongue"], "start": ["begin", "commence"],
    "award": ["prize", "honor"], "ship": ["dispatch", "deliver"], "rate": ["ratio", "pct_rate"],
    "list": ["listing", "roster"], "province": ["prov", "territory_name"], "rating": ["grade", "stars_given"],
    "team": ["squad", "club"], "total": ["overall", "tot"], "school": ["academy", "institution"],
    "quantity": ["qty", "units_count"], "qty": ["quantity_n", "amount_n"], "unit": ["piece", "uom"],
    "line": ["ln", "row_line"], "update": ["change", "revise"], "latitude": ["lat"], "longitude": ["lng", "lon"],
    "email": ["mail", "e_mail"], "method": ["mode", "approach"], "episode": ["ep", "installment"],
    "credit": ["acknowledgment", "cred"], "cost": ["expense", "outlay"], "level": ["tier", "lvl"],
    "district": ["precinct", "borough"], "review": ["feedback", "critique"], "height": ["stature", "ht"],
    "employee": ["worker", "staffer"], "class": ["cls", "klass"], "currency": ["curr", "money_unit"],
    "match": ["fixture", "bout"], "history": ["log", "hist"], "image": ["picture_img", "pic"],
    "payment": ["pay", "remittance"], "season": ["period", "campaign"], "store": ["shop", "outlet"],
    "series": ["show", "run_series"], "count": ["cnt", "tally"], "weight": ["mass", "wt"],
    "age": ["years_old", "agegroup"], "card": ["deck_card", "crd"], "comment": ["remark", "note_text"],
    "role": ["part", "function_role"], "num": ["number_val", "nbr"], "genre": ["style_genre", "kind_genre"],
    "full": ["complete", "whole"], "contact": ["liaison", "contact_person"], "transaction": ["txn", "deal"],
    "office": ["bureau", "branch"], "rank": ["standing", "position_rank"], "event": ["occurrence", "happening"],
    "app": ["application", "program"], "model": ["mdl", "design"], "votes": ["ballots", "vote_count"],
    "patient": ["case_person", "subject"], "item": ["article", "itm"], "games": ["contests", "matches_played"],
    "game": ["contest", "gm"], "page": ["pg", "sheet"], "publisher": ["press", "issuer"],
    "author": ["writer", "creator"], "keyword": ["term", "kw"], "job": ["occupation", "work_role"],
    "day": ["dy", "date_day"], "discount": ["markdown", "rebate"], "photo": ["snapshot", "pic_photo"],
    "territory": ["domain", "terr"], "purchase": ["acquisition", "buy"], "group": ["grp", "cluster"],
    "source": ["origin", "src"], "notes": ["remarks", "annotations"], "note": ["remark", "annotation"],
    "device": ["gadget", "dev_unit"], "river": ["stream", "waterway"], "delay": ["lag", "holdup"],
    "film": ["movie_item", "feature"], "station": ["stn", "depot"], "actor": ["performer", "cast_member"],
    "release": ["launch", "rel"], "middle": ["mid", "center"], "paper": ["article_paper", "manuscript"],
    "department": ["dept", "division"], "reason": ["cause", "rationale"], "tax": ["levy", "duty"],
    "organization": ["org", "body"], "flag": ["marker", "indicator"], "actual": ["real", "true_val"],
    "postal": ["post_code", "mailing"], "point": ["pt", "spot"], "company": ["corp", "enterprise"],
    "course": ["module", "subject_course"], "student": ["pupil", "learner"], "winner": ["victor", "champ"],
    "position": ["pos_slot", "role_pos"], "reviews": ["critiques", "feedbacks"], "document": ["doc", "record_doc"],
    "info": ["information", "data_info"], "death": ["decease", "passing"], "brand": ["make", "marque"],
    "home": ["residence", "house"], "street": ["road", "avenue"], "county": ["shire", "county_area"],
    "character": ["persona", "role_char"], "customers": ["clients", "buyers"], "platform": ["system", "venue_platform"],
    "income": ["earnings", "revenue_inc"], "vendor": ["supplier", "seller"], "active": ["enabled", "live"],
    "owner": ["proprietor", "holder"], "inspection": ["audit", "check_visit"], "university": ["college", "uni"],
    "staff": ["personnel", "crew"], "book": ["volume", "publication"], "teacher": ["instructor", "educator"],
    "donation": ["gift", "contribution"], "rental": ["hire", "lease"], "venue": ["arena", "ground"],
    "salary": ["pay_amount", "wage"], "player": ["athlete", "participant"], "list_price": ["catalog_price"],
    "amount": ["sum_amt", "amt"], "score": ["points_scored", "mark"], "points": ["pts_total", "tally_points"],
    "result": ["outcome_res", "res"], "member": ["participant_m", "enrollee"], "users": ["members", "accounts"],
    "zip": ["postcode", "zipcode"], "url": ["link", "web_address"], "email_address": ["mail_addr"],
    "street_name": ["road_name"], "client": ["customer_c", "patron"], "account": ["acct", "ledger"],
    "district_name": ["borough_name"], "atom": ["element_unit", "atm"], "bond": ["link_bond", "bnd"],
    "molecule": ["compound", "mol"], "label_id": ["tag_ref"], "film_id": ["picture_ref"],
}

RENDER = ("snake", "camel", "lowercamel")


def words(name):
    out = []
    for part in name.split("_"):
        out += re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", part)
    return [w for w in out if w]


def style_of(name):
    if "_" in name and name == name.lower():
        return "snake"
    if re.fullmatch(r"[A-Z][a-z]+(?:[A-Z0-9][a-z0-9]*)*", name):
        return "camel"
    if re.fullmatch(r"[a-z]+(?:[A-Z0-9][a-z0-9]*)+", name):
        return "lowercamel"
    return "other"


def render(ws, style):
    ws = [w for x in ws for w in x.split("_")]  # a synonym may itself be two words
    if style == "snake":
        return "_".join(w.lower() for w in ws)
    cap = [w if w.isdigit() else w[:1].upper() + w[1:].lower() for w in ws]
    if style == "camel":
        return "".join(cap)
    return cap[0].lower() + "".join(cap[1:])


def abbreviate(w):
    w2 = w[0] + re.sub(r"[aeiou]", "", w[1:].lower())
    return w2 if len(w2) >= 3 and w2.lower() != w.lower() else None


def syn(w, rng):
    lw = w.lower()
    if lw in SYN:
        return rng.choice(SYN[lw])
    if lw.endswith("s") and lw[:-1] in SYN:
        return rng.choice(SYN[lw[:-1]]) + "s"
    return None


def new_name(name, is_table, style, rng):
    """One candidate new name for an identifier, or None."""
    if re.search(r"[^A-Za-z0-9_]", name):  # names with spaces, brackets, %, +: keep the shape
        changed = [False]

        def sub(m):
            s = syn(m.group(0), rng)
            if s is None:
                return m.group(0)
            changed[0] = True
            s = s.replace("_", " ")
            return s[:1].upper() + s[1:] if m.group(0)[:1].isupper() else s
        out = re.sub(r"[A-Za-z]+", sub, name)
        if not changed[0]:  # abbreviate the longest word, so the old name is not left inside the new one
            runs = sorted(re.finditer(r"[A-Za-z]{4,}", name), key=lambda m: -len(m.group(0)))
            ab = abbreviate(runs[0].group(0)) if runs else None
            if ab:
                out = name[:runs[0].start()] + ab + name[runs[0].end():]
            else:
                out = (rng.choice(["Rec ", "Tbl "]) + name) if is_table else (name + rng.choice([" Val", " Fld", " Amt"]))
        return out
    ws = words(name)
    if not ws:
        return None
    new, changed = [], False
    for w in ws:
        s = syn(w, rng) if not w.isdigit() else None
        if s is not None and rng.random() < 0.85:
            new.append(s)
            changed = True
        else:
            new.append(w)
    if not changed:
        long_i = [i for i, w in enumerate(ws) if len(w) >= 5 and abbreviate(w)]
        if long_i and rng.random() < 0.5:
            i = rng.choice(long_i)
            new[i] = abbreviate(ws[i])
        elif is_table:
            new = [rng.choice(["tbl", "ref", "dim", "t"])] + new
        else:
            new = new + [rng.choice(["val", "fld", "attr", "x"])] if rng.random() < 0.5 else [rng.choice(["col", "c", "f"])] + new
    return render(new, style)


def build_map(tables, rng, keywords):
    """tables: {table: [columns]}. One map over all identifiers, keyed by lower-case name (SQLite names are
    case-insensitive). New names are distinct, never an old name, never a keyword."""
    idents = {}
    for t, cols in tables.items():
        idents.setdefault(t.lower(), (t, True))
        for c in cols:
            idents.setdefault(c.lower(), (c, False))
    old = set(idents)
    styles = Counter(style_of(n) for n, _ in idents.values())
    dominant = styles.most_common(1)[0][0]
    style = rng.choice([s for s in RENDER if s != dominant])
    mp, used = {}, set()
    for key in sorted(idents, key=lambda k: (not idents[k][1], k)):  # tables first
        name, is_table = idents[key]
        for attempt in range(40):
            cand = new_name(name, is_table, style, rng)
            if attempt >= 30:
                cand = f"{cand}_{attempt}"
            if (cand and cand.lower() not in old and cand.lower() not in used and cand.upper() not in keywords
                    and cand.lower() != key):
                break
        else:
            raise RuntimeError(f"no new name for {name}")
        mp[key] = cand
        used.add(cand.lower())
    return mp


def qi(name):
    return '"' + name.replace('"', '""') + '"'


def rename_db(src, dst, tables, mp):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    mfile = dst + ".map.json"
    if not (os.path.exists(dst) and os.path.exists(mfile) and json.load(open(mfile)) == mp):
        shutil.copyfile(src, dst + ".tmp")
        con = sqlite3.connect(dst + ".tmp")
        con.execute("PRAGMA legacy_alter_table=OFF")
        for t, cols in tables.items():
            for c in cols:
                con.execute(f"ALTER TABLE {qi(t)} RENAME COLUMN {qi(c)} TO {qi(mp[c.lower()])}")
            con.execute(f"ALTER TABLE {qi(t)} RENAME TO {qi(mp[t.lower()])}")
        con.commit()
        con.close()
        os.replace(dst + ".tmp", dst)
        json.dump(mp, open(mfile, "w"))


def db_tables(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ts = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()]
    out = {t: [r[1] for r in con.execute(f"PRAGMA table_info({qi(t)})").fetchall()] for t in ts}
    con.close()
    return out


B = r"(?<![A-Za-z0-9_])"
E = r"(?![A-Za-z0-9_])"


def is_plain(name):
    """Names that are also ordinary words in prose (county, Name, ID): replaced only where they read as names."""
    return bool(re.fullmatch(r"[A-Z]?[a-z]+|[A-Z]{1,3}", name))


class TextRenamer:
    """Replaces old names with new ones in one pass (so a new name is never renamed again), longest first."""

    def __init__(self, mp, originals):
        self.mp = mp
        names = sorted(originals, key=len, reverse=True)
        self.plain = {n.lower() for n in names if is_plain(n)}
        self.rx = re.compile(B + "(" + "|".join(re.escape(n) for n in names) + ")" + E, re.I)

    @staticmethod
    def spans(text):
        return [(m.start(), m.end()) for m in re.finditer(r"`[^`]*`", text)]

    def name_context(self, text, s, e, spans):
        if any(a < s and e < b for a, b in spans):
            return True
        if (s > 0 and text[s - 1] == "." and s > 1 and re.match(r"[A-Za-z0-9_`\"\]]", text[s - 2])) or \
                (text[e:e + 1] == "." and re.match(r"[A-Za-z_`\"\[]", text[e + 1:e + 2])):
            return True
        if text[s - 1:s] == '"' and text[e:e + 1] == '"':
            return True
        if re.match(r"\s+(?:table|column|field|tables|columns|fields)\b", text[e:]):
            return True
        if re.search(r"\b(?:table|column|field)s?\s+$", text[max(0, s - 10):s]):
            return True
        if re.match(r"\s*(?:[=<>!]|IN\b|LIKE\b|BETWEEN\b|IS\b)", text[e:]):
            return True
        if text[s - 1:s] == "(" and text[e:e + 1] == ")":
            return True
        return False

    def __call__(self, text, plain_too=True):
        spans = self.spans(text)
        n = [0]

        def rep(m):
            s, e = m.span(1)
            old = m.group(1)
            if text[s - 1:s] == "'" and text[e:e + 1] == "'":  # a value, not a name
                return old
            if text[e:e + 1] == "(":  # a function call such as YEAR(...), not a name
                return old
            if old.lower() in self.plain and (not plain_too or not self.name_context(text, s, e, spans)):
                return old
            n[0] += 1
            return self.mp[old.lower()]
        return self.rx.sub(rep, text), n[0]

    def leftovers(self, text):
        """Old names still present where they read as names."""
        spans = self.spans(text)
        out = []
        for m in self.rx.finditer(text):
            s, e = m.span(1)
            if (text[s - 1:s] == "'" and text[e:e + 1] == "'") or text[e:e + 1] == "(":
                continue
            if m.group(1).lower() not in self.plain or self.name_context(text, s, e, spans):
                out.append(m.group(1))
        return out


def rename_sql(sql, mp):
    import sqlglot
    from sqlglot import exp
    tree = sqlglot.parse_one(sql, read="sqlite")
    aliases = {a.name.lower() for a in tree.find_all(exp.TableAlias) if a.name}
    for t in tree.find_all(exp.Table):
        k = t.name.lower()
        if k in mp:
            t.set("this", exp.to_identifier(mp[k], quoted=True))
    for c in tree.find_all(exp.Column):
        k = c.name.lower()
        if k in mp and not isinstance(c.this, exp.Star):
            c.set("this", exp.to_identifier(mp[k], quoted=True))
        q = c.table.lower() if c.table else ""
        if q and q in mp and q not in aliases:
            c.set("table", exp.to_identifier(mp[q], quoted=True))
    return tree.sql(dialect="sqlite")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/bird/collect/full")
    ap.add_argument("--qid_file", default="data/bird/train/full/val_qids.txt")
    ap.add_argument("--out", default="data/bird/collect/rename_val")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import sqlglot
    from sqlglot.tokens import Tokenizer
    from transformers import AutoTokenizer

    keywords = {k.upper() for k in Tokenizer.KEYWORDS} | {
        "ABORT", "ACTION", "ADD", "AFTER", "ALL", "ALTER", "ANALYZE", "AND", "AS", "ASC", "ATTACH", "BEFORE",
        "BEGIN", "BY", "CASCADE", "CASE", "CAST", "CHECK", "COLLATE", "COLUMN", "COMMIT", "CONFLICT", "CONSTRAINT",
        "CREATE", "CROSS", "DEFAULT", "DELETE", "DESC", "DISTINCT", "DROP", "EACH", "ELSE", "END", "ESCAPE",
        "EXCEPT", "EXISTS", "FROM", "FULL", "GROUP", "HAVING", "IN", "INDEX", "INNER", "INSERT", "INTO", "IS",
        "JOIN", "KEY", "LEFT", "LIKE", "LIMIT", "MATCH", "NOT", "NULL", "OF", "OFFSET", "ON", "OR", "ORDER",
        "OUTER", "PLAN", "PRIMARY", "QUERY", "RAISE", "REFERENCES", "REPLACE", "RIGHT", "ROW", "SELECT", "SET",
        "TABLE", "THEN", "TO", "UNION", "UNIQUE", "UPDATE", "USING", "VALUES", "VIEW", "WHEN", "WHERE", "WITH"}
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    want = [l.strip() for l in open(a.qid_file) if l.strip()]
    wset = set(want)
    qs = [q for q in (json.loads(l) for l in open(os.path.join(a.src, "questions.jsonl"))) if q["qid"] in wset]
    qs.sort(key=lambda q: (q["db_id"], want.index(q["qid"])))  # grouped by database, as states_hf.py expects
    gold = {}
    for l in open(os.path.join(a.src, "gold.jsonl")):
        g = json.loads(l)
        if g["qid"] in wset:
            gold[g["qid"]] = g
    notes = defaultdict(list)
    for fn in sorted(os.listdir(os.path.join(a.src, "notes"))):
        for l in open(os.path.join(a.src, "notes", fn)):
            n = json.loads(l)
            if n["qid"] in wset:
                notes[n["qid"]].append(n)

    os.makedirs(os.path.join(a.out, "notes"), exist_ok=True)
    report = {"databases": {}, "questions": len(qs), "dropped_dbs": {}}
    maps, schemas, renamers = {}, {}, {}
    for db in sorted({q["db_id"] for q in qs}):
        src = next(q["db_path"] for q in qs if q["db_id"] == db)
        dst = os.path.join(a.out, "dbs", db, db + ".sqlite")
        tables = db_tables(src)
        rng = random.Random(f"{a.seed}-{db}")
        try:
            mp = build_map(tables, rng, keywords)
            rename_db(src, dst, tables, mp)
        except Exception as ex:  # noqa: BLE001
            report["dropped_dbs"][db] = f"rename failed: {ex}"[:300]
            continue
        new_tables = db_tables(dst)
        olds = set(mp)
        got = {t.lower() for t in new_tables} | {c.lower() for cs in new_tables.values() for c in cs}
        con = sqlite3.connect(f"file:{dst}?mode=ro", uri=True)
        fks = [r for t in new_tables for r in con.execute(f"PRAGMA foreign_key_list({qi(t)})")]
        con.close()
        fk = {r[2].lower() for r in fks} | {(r[4] or "").lower() for r in fks}
        if got & olds or fk & olds:
            report["dropped_dbs"][db] = f"old names left: {sorted(got & olds)[:5]} foreign keys: {sorted(fk & olds)[:5]}"
            continue
        originals = {n for n in [*tables, *[c for cs in tables.values() for c in cs]]}
        maps[db] = {"path": dst, "map": mp}
        schemas[db] = schema_text(dst)
        renamers[db] = TextRenamer(mp, originals)
        report["databases"][db] = {"identifiers": len(mp), "plain_style": style_of(next(iter(mp.values())))}
    json.dump(maps, open(os.path.join(a.out, "rename_map.json"), "w"), indent=1)

    stats = Counter()
    left_examples = []
    template = PROMPTS[cfg["prompt_version"]]
    with open(os.path.join(a.out, "questions.jsonl"), "w") as fq, open(os.path.join(a.out, "gold.jsonl"), "w") as fg, \
            open(os.path.join(a.out, "notes", "part_0000.jsonl"), "w") as fn:
        for q in qs:
            db = q["db_id"]
            if db not in maps:
                stats["question dropped (database)"] += 1
                continue
            R, mp, dbp = renamers[db], maps[db]["map"], maps[db]["path"]
            question, nq = q["question"], len(R.leftovers(q["question"]))  # the actor's input stays as it was
            evidence, ne = R(q["evidence"])
            stats["questions naming an old identifier (left as is)"] += nq > 0
            stats["hint changed"] += ne > 0
            stats["hint leftovers"] += len(R.leftovers(evidence))
            try:
                gsql = rename_sql(q["gold_sql"], mp)
                rows, err = run_sql(dbp, gsql, timeout=120)
                ok = err is None and result_hash(rows) == gold[q["qid"]]["result_hash"]
            except Exception as ex:  # noqa: BLE001
                gsql, ok, err = None, False, str(ex)[:200]
            stats["gold sql verified"] += ok
            if not ok:
                stats["gold sql not verified"] += 1
                left_examples.append({"qid": q["qid"], "gold": q["gold_sql"], "renamed": gsql, "error": err})
            prompt = chat(tok, template.format(schema=schemas[db], evidence=evidence, question=question))
            fq.write(json.dumps({**q, "db_path": dbp, "question": question, "evidence": evidence,
                                 "gold_sql": gsql or q["gold_sql"], "gold_renamed_ok": ok,
                                 "orig_question": q["question"], "orig_gold_sql": q["gold_sql"],
                                 "prompt": prompt, "prompt_tokens": len(tok(prompt)["input_ids"])}) + "\n")
            fg.write(json.dumps(gold[q["qid"]]) + "\n")
            for n in sorted(notes[q["qid"]], key=lambda x: x["j"]):
                text, k = R(n["text"])
                left = R.leftovers(text)
                stats["notes"] += 1
                stats["note names replaced"] += k
                stats["notes with leftovers"] += bool(left)
                if left and len(left_examples) < 400:
                    left_examples.append({"qid": q["qid"], "j": n["j"], "left": left, "text": text})
                ids = tok(text, add_special_tokens=False).input_ids
                fn.write(json.dumps({**n, "text": text, "token_ids": ids, "n_tokens": len(ids),
                                     "orig_text": n["text"]}) + "\n")
    cfg = {**cfg, "rename_test": {"src": a.src, "qid_file": a.qid_file, "seed": a.seed},
           "n_questions": len(qs) - stats["question dropped (database)"]}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    report["stats"] = dict(stats)
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    json.dump(left_examples, open(os.path.join(a.out, "problems.json"), "w"), indent=1)
    print(json.dumps(report["stats"], indent=1))
    print("dropped databases:", report["dropped_dbs"])


if __name__ == "__main__":
    main()
