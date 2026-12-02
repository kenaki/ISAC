"""Shared pieces of the BIRD collection: schema text, prompts, SQL execution, and
the sender state pass (prompt once, then all notes of that question on top of
the cached prompt)."""
import copy
import re
import sqlite3
import time

import torch

# v1 = the pilot prompt. v2 adds the hint rule: the actor never sees the hint,
# so the note must restate it instead of pointing at it.
SENDER_V1 = (
    "You are the database expert on a two-person team. Your teammate must write one "
    "SQLite query that answers the question below, but they cannot see the database. "
    "Write them a short note with everything they need: the tables and exact column "
    "names to use (quote names that contain spaces with backticks), how the tables join, "
    "value formats and codes, and what the hint means in terms of columns. "
    "Do not write the SQL query itself. Keep it under 150 words.\n\n"
    "Database schema:\n{schema}\n\nHint: {evidence}\n\nQuestion: {question}"
)
SENDER_V2 = (
    "You are the database expert on a two-person team. Your teammate must write one "
    "SQLite query that answers the question below, but they cannot see the database "
    "and they never see the hint. Write them a short note with everything they need: "
    "the tables and exact column names to use (quote names that contain spaces with "
    "backticks), how the tables join, value formats and codes, and any formula or "
    "value mapping from the hint, written out in terms of columns. Do not refer to "
    "\"the hint\"; state its content. Do not write the SQL query itself. "
    "Keep it under 150 words.\n\n"
    "Database schema:\n{schema}\n\nHint: {evidence}\n\nQuestion: {question}"
)
PROMPTS = {"v1": SENDER_V1, "v2": SENDER_V2}

# What the actor reads as text (the pilot's wording). The trainer appends its own template line
# ("Now, you are given a step-by-step plan ...") and the message slot after it.
ACTOR_PROMPT = (
    "Write one SQLite query that answers the question. Reply with only the query in a ```sql block."
    "\n\nQuestion: {question}"
)
# The schema run (2026-12-02): the actor also sees its database's table and column names (names only: no
# types, keys or example rows). The first actors recalled the 69 training schemas instead of reading names
# from the message (rename test: 40.5 -> 0.1 on renamed validation). With the names in the prompt, recall
# buys nothing; the message still carries the hint, the value formats, the joins and the plan.
ACTOR_PROMPT_NAMES = (
    "Write one SQLite query that answers the question. Reply with only the query in a ```sql block."
    "\n\nDatabase tables and columns:\n{schema}\n\nQuestion: {question}"
)
ACTOR_PROMPTS = {"blind": ACTOR_PROMPT, "names": ACTOR_PROMPT_NAMES}
ACTOR_REPLY = "```sql\n{sql}\n```"


def schema_names(db_path):
    """One line per table: table(col1, col2, ...). Names that are not plain identifiers get backticks,
    as the sender's notes write them."""
    def q(name):
        return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) else f"`{name}`"
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    out = []
    for (t,) in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
        cols = [r[1] for r in con.execute(f'PRAGMA table_info("{t}")').fetchall()]
        out.append(f"{q(t)}({', '.join(q(c) for c in cols)})")
    con.close()
    return "\n".join(out)


_SCHEMA_NAMES = {}


def actor_prompt(q, kind="blind"):
    """The actor's text prompt for question row `q` (needs question, and db_path for kind 'names')."""
    if kind == "blind":
        return ACTOR_PROMPT.format(question=q["question"])
    if q["db_path"] not in _SCHEMA_NAMES:
        _SCHEMA_NAMES[q["db_path"]] = schema_names(q["db_path"])
    return ACTOR_PROMPTS[kind].format(schema=_SCHEMA_NAMES[q["db_path"]], question=q["question"])
# The line the trainer appends to the first human turn (core_training/data_processor.py, released wording).
TRAINER_INTRO = "\n" + "Now, you are given a step-by-step plan to complete this task as follow: "


def result_hash(rows):
    """Order-free fingerprint of a query result: BIRD's execution match compares the two row sets."""
    import hashlib
    return hashlib.sha1("\n".join(sorted(map(repr, set(rows)))).encode()).hexdigest()


def message_rows(f, qpos, start, length, mode="paper"):
    """The message for one note from an open state shard `f` (safe_open(..., "np")).

    paper:     h_1..h_L as the paper defines them (h_l = the state immediately before predicting note
               token l): h1_layers[qpos, -1], then note_states rows start..start+L-2.
    collector: the rows the released collector saves: note_states rows start..start+L-1.
    Returns a float32 array [L, H].
    """
    import numpy as np
    if mode == "paper":
        h1 = f.get_slice("h1_layers")[qpos:qpos + 1][0, -1]
        body = f.get_slice("note_states")[start:start + length - 1]
        return np.concatenate([h1[None], body], 0).astype(np.float32)
    return f.get_slice("note_states")[start:start + length].astype(np.float32)

THINK_IDS = (151667, 151668)  # <think>, </think> in the Qwen3 tokenizer


def schema_text(db_path, n_rows=3):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    out = []
    tables = cur.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    for name, sql in tables:
        out.append(sql.strip() + ";")
        try:
            rows = cur.execute(f'SELECT * FROM "{name}" LIMIT {n_rows}').fetchall()
            cols = [d[0] for d in cur.description]
            body = "\n".join("\t".join(str(v)[:40] for v in r) for r in rows)
            out.append(f"/* {n_rows} example rows from {name}:\n" + "\t".join(cols) + "\n" + body + "\n*/")
        except sqlite3.Error:
            pass
    con.close()
    return "\n\n".join(out)


def chat(tok, user):
    """Qwen3 chat prompt with thinking off (ends with an empty <think></think> block)."""
    return tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )


def run_sql(db_path, sql, timeout=30.0):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    deadline = time.time() + timeout
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    try:
        return con.execute(sql).fetchall(), None
    except Exception as e:
        return None, str(e)[:200]
    finally:
        con.close()


def note_flags(text, token_ids, capped):
    return {
        # actual SQL (upper-case SELECT ... FROM, or a sql code block); "Select the `Zip`
        # column" in prose is fine, and an earlier case-insensitive check flagged it
        "has_sql": bool(re.search(r"```sql|\bSELECT\b[\s\S]{0,300}?\bFROM\b", text)),
        "has_think": any(t in THINK_IDS for t in token_ids),
        "mentions_hint": bool(re.search(r"\bthe hint\b", text, re.I)),
        "capped": capped,
    }


@torch.no_grad()
def prompt_cache(model, ids, cache=None, start=0, chunk=2048, want_hidden=False):
    """Run ids[start:] on top of `cache` in chunks of `chunk` tokens. In fp32 the
    attention falls back to a kernel that builds the full score matrix (57 GiB for
    the 21.8k-token works_cycles prompt in one piece), so long prompts go in chunks.
    Returns the grown cache and the last chunk's output (hidden states if asked)."""
    out = None
    for s in range(start, len(ids), chunk):
        out = model.model(torch.tensor([ids[s:s + chunk]], device=model.device), past_key_values=cache,
                          use_cache=True, output_hidden_states=want_hidden and s + chunk >= len(ids))
        cache = out.past_key_values
    return cache, out


def common_prefix_len(seqs):
    """Length of the longest common prefix of token-id lists."""
    n = min(len(s) for s in seqs)
    first = seqs[0]
    for i in range(n):
        if any(s[i] != first[i] for s in seqs):
            return i
    return n


@torch.no_grad()
def question_states(model, prompt_ids, notes, pad_id, chunk=2048, prefix=None):
    """Sender states for one question and its notes, by teacher forcing.

    prompt_ids: prompt token ids (chat template applied).
    notes: list of note token-id lists, without the closing <|im_end|>.
    prefix: optional (n, cache) where cache holds prompt_ids[:n] (n < len(prompt_ids)),
      e.g. the instruction + schema shared by every question of one database; it is
      copied, not changed.
    Returns h1_layers [n_hidden, H] (every hidden_states entry at the last prompt
    position; the last entry is the final-norm state = h_1), and one [T_i, H]
    tensor per note: row j = last-layer state with note token j as input (the
    state that predicts token j+1), the rows Interlat's collector saves.
    The prompt runs once; its cache is then repeated for the notes.
    """
    dev = model.device
    if prefix is None:
        cache, start = None, 0
    else:
        start, cache = prefix[0], copy.deepcopy(prefix[1])
        assert start < len(prompt_ids)
    cache, out = prompt_cache(model, prompt_ids, cache, start, chunk, want_hidden=True)
    h1_layers = torch.stack([h[0, -1] for h in out.hidden_states])
    k, P = len(notes), len(prompt_ids)
    T = max(1, max(len(n) for n in notes))
    ids = torch.full((k, T), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((k, P + T), dtype=torch.long, device=dev)
    mask[:, :P] = 1
    for i, n in enumerate(notes):
        ids[i, :len(n)] = torch.tensor(n, device=dev)
        mask[i, P:P + len(n)] = 1
    if k > 1:
        cache.batch_repeat_interleave(k)
    o = model.model(ids, attention_mask=mask, past_key_values=cache, use_cache=True)
    hs = o.last_hidden_state
    return h1_layers, [hs[i, :len(n)] for i, n in enumerate(notes)]


@torch.no_grad()
def entropies(model, states, chunk=128):
    """Next-token entropy (nats) of each row of a [T, H] state matrix."""
    out = []
    for i in range(0, states.shape[0], chunk):
        lp = torch.log_softmax(model.lm_head(states[i:i + chunk]).float(), -1)
        out.append(-(lp.exp() * lp).sum(-1))
    return torch.cat(out)
