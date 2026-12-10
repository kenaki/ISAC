#!/usr/bin/env python
"""Check that the rollout harness gives the actor the token sequence it was trained on (hidden goal).

No GPU and no model weights: the rollout agent (eval_agent/agents/hidden_agent.py, HiddenAgent.__call__)
runs with a stand-in model that only records which token ids and which message rows it is given, in
order. The reference is built with the trainer's own code: the conversation goes through
core_training/data_processor.preprocess_with_position_tracking and the slot is placed by
custom_model.insert_plan_tokens (the latent pass, _forward_with_hidden_states_curriculum, places its
slot at the same position: before, <bop>, slot, <eop>, after).

Part A, whole games: training games of data_nogoal.json replayed turn by turn through the agent. At the
  last turn the agent's input must equal the trainer's sequence up to the last reply, and the rest of the
  trainer's sequence must be that reply. Arms: vectors, plan words, empty slot.
Part B, the real rollout path: main.interactive_loop with --hide_goal on the test games (real ALFWorld
  environment, real message loader), one agent call per game and arm. Checked per game:
    the first input = the trainer's sequence for [instructions, room without the task line], slot included
    latent    the rows handed to the adapter are the collection's rows of this game's plan
    wrong     they are another game's rows, and that game has a different goal
    text      the slot holds the plan's tokens, as the text actor's training does
    none      the slot is empty
    the goal sentence is nowhere in the input (text arm: outside the slot)

One difference is reported, not failed: the trainer's sequence keeps one masked position after <eop>
(the pad that replaced the slot marker <FIRST_HUMAN_END>); the rollout has no such position. The tokens
the model attends to are the same; every later token sits one position closer to the slot.

Another machine (a rented pod) has neither the training file nor the collection. --dump_ref writes a
fingerprint of every part B input (token ids and message rows, per game file and arm) after a passed
check; --verify_ref on the other machine replays part B there and compares, so its rollouts are known to
read what the checked ones read.

Run from interlat/:
  python /work/ISAC/scripts/alfworld/check_rollout_prompt.py --ckpt runs/alfworld-4b-nogoal-latent-s1/checkpoint-250

The 790 games of blind_games.py (part B only, the two arms that are played):
  python /work/ISAC/scripts/alfworld/check_rollout_prompt.py --ckpt runs/alfworld-4b-nogoal-latent-s1/checkpoint-500 \
      --sets blind0 blind1 blind2 --run_dir data/alfworld/collect/blind --dataset_path data/alfworld/rollout/blind \
      --variants none text --train_games 0
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import types
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "interlat")
sys.path.insert(0, os.path.join(HERE, "..", "bird"))
sys.path.insert(0, os.path.join(ROOT, "core_training"))
sys.path.insert(0, os.path.join(ROOT, "eval", "alfworld", "eval_agent"))

INTRO = "Now, you are given a step-by-step plan to complete this task as follow: "  # data_processor.py
D = 4  # stand-in embedding width: [kind, digit, digit, digit], exact in bf16


def enc(kind, n):
    n = torch.as_tensor(n, dtype=torch.long).flatten()
    return torch.stack([torch.full_like(n, kind), n // 4096, n // 64 % 64, n % 64], -1).to(torch.bfloat16)


def dec(rows):
    r = rows.float().round().long()
    return [(int(k), int(a * 4096 + b * 64 + c)) for k, a, b, c in r.tolist()]


class Recorder(torch.nn.Module):
    """Stands in for the actor: token ids become (0, id), message row i becomes (1, i)."""
    embedding_dim = D
    prepended_length = 1024

    def __init__(self, tok):
        super().__init__()
        self.tok = tok
        self.rows_in = None    # what the agent handed to the adapter
        self.calls = []        # one (kind, value) list per generate call

    def get_input_embeddings(self):
        table = lambda ids: enc(0, ids).reshape(*ids.shape, D)
        table.embedding_dim = D
        return table

    def pre_ln(self, h):
        self.rows_in = h.clone()
        return enc(1, torch.arange(h.shape[0]))

    def hidden_mha(self, q, k, v):
        return torch.zeros_like(q), None

    def post_ln(self, x):
        return x

    def adaptive_proj(self, x):
        return x

    def generate(self, inputs_embeds, attention_mask, **kw):
        assert inputs_embeds.shape[0] == 1 and bool(attention_mask.all())
        assert attention_mask.shape[1] == inputs_embeds.shape[1]
        self.calls.append(dec(inputs_embeds[0]))
        return torch.tensor([self.tok("Thought: check\nAction: look", add_special_tokens=False).input_ids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="a checkpoint folder: its tokenizer is the one training used")
    ap.add_argument("--run_dir", default="data/alfworld/collect/full")
    ap.add_argument("--train_dir", default="data/alfworld/train/full")
    ap.add_argument("--dataset_path", default="data/alfworld/rollout/full")
    ap.add_argument("--exp_path", default=os.path.join(HERE, "rollout_cfg"))
    ap.add_argument("--exp_config", default="alfworld_train_inst")
    ap.add_argument("--base_name", default="Qwen/Qwen3-4B-Base", help="training's --model_name_or_path (chat template)")
    ap.add_argument("--max_len", type=int, default=2880, help="training's --model_max_length")
    ap.add_argument("--train_games", type=int, default=40, help="part A: games spread over the training file")
    ap.add_argument("--games", type=int, default=0, help="part B: first N games per split (0 = all 140 + 134)")
    ap.add_argument("--rows", default="paper")
    ap.add_argument("--sets", nargs="+", default=["unseen", "seen"],
                    help="part B: unseen, seen, or chunks of the blind games (blind0 ...), whose messages are read "
                         "from <dataset_path>/<chunk> and whose games are every game of --run_dir in that chunk")
    ap.add_argument("--variants", nargs="+", default=["none", "cross_task", "text", "no_comm"],
                    help="part B: the harness variants to replay (none = the latent arm)")
    ap.add_argument("--blind_csv", default=os.path.join(HERE, "..", "..", "results", "alfworld-4b-gate", "blind_games.csv"))
    ap.add_argument("--goal", default="hidden", choices=["hidden", "visible"],
                    help="hidden: the task line is cut from the actor's turn (data_nogoal.json). visible: it stays "
                         "(data.json); the reference is then the goal-visible training sequence")
    ap.add_argument("--dump_ref", default="", help="after a passed check, write the part B fingerprints here")
    ap.add_argument("--verify_ref", default="", help="only replay part B and compare with this fingerprint file")
    a = ap.parse_args()
    ref_in = json.load(open(a.verify_ref)) if a.verify_ref else None
    ref_out = {}

    import transformers
    from safetensors import safe_open
    from common import message_rows
    from data_processor import preprocess_with_position_tracking
    from hidden_model.custom_model import ModelWithInsertedHiddenState as TrainWrapper
    import main as rollout  # eval_agent/main.py
    from agents.hidden_agent import HiddenAgent, _load_tokenizer_fallback

    # the trainer's tokenizer (train.py: slow tokenizer, right padding) and the agent's (set_model)
    tok_t = transformers.AutoTokenizer.from_pretrained(a.ckpt, model_max_length=a.max_len, padding_side="right",
                                                       use_fast=False)
    tok_a = _load_tokenizer_fallback(a.ckpt, None)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token or tok_a.unk_token
    tok_a.padding_side = "right"
    pad = tok_t.pad_token_id
    bop, eop = (tok_t.convert_tokens_to_ids(t) for t in ("<bop>", "<eop>"))
    fake_trainer = types.SimpleNamespace(tokenizer=tok_t)

    def reference(conv, slot):
        """[(kind, value)] the trainer feeds for this conversation and slot, masked positions dropped,
        and how many masked positions sit before the last real one."""
        with contextlib.redirect_stdout(io.StringIO()):
            d = preprocess_with_position_tracking([conv], tok_t, a.base_name)
        ids, hep = d["input_ids"], int(d["human_end_positions"][0])
        assert hep >= 0 and ids[0, hep] == pad
        out = TrainWrapper.insert_plan_tokens(fake_trainer, ids, d["attention_mask"], None, [hep], [slot],
                                              keep_empty_slot=True)
        seq, mask = out["input_ids"][0].tolist(), out["attention_mask"][0].tolist()
        assert seq[hep] == bop and seq[hep + 1 + len(slot)] == eop
        last = max(i for i, m in enumerate(mask) if m)
        masked_inside = [i for i in range(last) if not mask[i]]
        assert masked_inside == [hep + len(slot) + 2], masked_inside  # the slot marker's pad, right after <eop>
        truncated = last + 1 >= a.max_len + len(slot) + 1
        return [((1, -t - 1) if t < 0 else (0, t)) for t, m in zip(seq, mask) if m], truncated

    def new_agent():
        ag = HiddenAgent.__new__(HiddenAgent)
        ag.config, ag.model_name, ag.temperature, ag.max_new_tokens, ag.top_p = {}, "hidden/qwen3-0", 0.0, 100, 1.0
        ag.device, ag.embedded_messages, ag.tokenizer, ag.model = "cpu", [], tok_a, Recorder(tok_a)
        ag.model_family, ag.attention_analyzer, ag.trace_path = "qwen", None, None
        return ag

    vec = lambda n: [-(i + 1) for i in range(n)]      # placeholders for message rows 0..n-1
    words = lambda plan: tok_t(plan, add_special_tokens=False).input_ids[:1024]  # data_processor + baseline cut
    fails = []

    def expect(ok, what):
        if not ok:
            fails.append(what)
            print("  FAIL", what, flush=True)

    env_cfg = json.load(open(os.path.join(a.exp_path, a.exp_config + ".json")))["env_config"]
    if ref_in is None and a.train_games:
        part_a(a, env_cfg, tok_t, rollout, reference, new_agent, vec, words, expect)
    part_b(a, env_cfg, tok_t, bop, eop, rollout, reference, new_agent, vec, words, expect, ref_in, ref_out,
           safe_open, message_rows)

    if ref_in is None:
        print("[check] note: the trainer's sequence has 1 masked position after <eop> (the slot marker's pad); "
              "the rollout has none. Unmasked tokens are compared.", flush=True)
    if fails:
        print(f"[check] FAILED: {len(fails)} mismatches", flush=True)
        sys.exit(1)
    if ref_in is not None:
        print(f"[check] PASS: {len(ref_out)} rollout inputs equal the reference machine's", flush=True)
        return
    if a.dump_ref:
        json.dump(ref_out, open(a.dump_ref, "w"))
        print(f"[check] wrote {len(ref_out)} fingerprints to {a.dump_ref}", flush=True)
    print("[check] PASS: rollout inputs equal the training sequences", flush=True)


def part_a(a, env_cfg, tok_t, rollout, reference, new_agent, vec, words, expect):
    import pyarrow.parquet as pq
    # ---------------- Part A: whole training games ----------------
    hide = a.goal == "hidden"
    nogoal = json.load(open(os.path.join(a.train_dir, "data_nogoal.json" if hide else "data.json")))
    full = json.load(open(os.path.join(a.train_dir, "data.json")))
    inst = nogoal[0]["conversations"][0]["value"]
    expect(open(env_cfg["instruction_path"]).read() == inst, "the rollout's instruction text is not the training file's")
    pf = pq.ParquetFile(os.path.join(a.train_dir, "hidden", "data.parquet"))
    plan_of = {}
    for b in pf.iter_batches(columns=["task_id", "plan"], batch_size=256):
        plan_of.update(zip(b.column("task_id").to_pylist(), b.column("plan").to_pylist()))
    picks = list(range(0, len(nogoal), max(1, len(nogoal) // a.train_games)))[: a.train_games]
    n_a, n_turns, skipped = 0, 0, 0
    for gi in picks:
        g, gf = nogoal[gi], full[gi]
        c = g["conversations"]
        plan = plan_of[g["id"]]
        # the trainer's merge (make_supervised_data_module)
        conv = [{"from": "human", "value": c[0]["value"] + "\n" + c[2]["value"] + "\n" + INTRO}] + c[3:]
        assert conv[-1]["from"] == "gpt"
        # the rollout's first turn, from the full task text as the environment gives it
        first = c[0]["value"] + "\n" + rollout.actor_task_text(gf["conversations"][2]["value"], hide) + "\n"
        n_plan = len(tok_t(plan, add_special_tokens=False).input_ids)
        for arm, slot, msg in (("latent", vec(min(n_plan, 1024)), torch.zeros(n_plan, 8)),
                               ("text", words(plan), plan), ("none", [], None)):
            ref, truncated = reference(conv, slot)
            if truncated:
                skipped += 1
                continue
            ag = new_agent()
            msgs = [{"role": "user", "content": first}]
            for t in c[3:-1]:
                if t["from"] == "gpt":
                    ag(msgs, msg)
                    msgs.append({"role": "assistant", "content": t["value"]})
                else:
                    msgs.append({"role": "user", "content": t["value"]})
            ag(msgs, msg)
            got = ag.model.calls[-1]
            tail = [(0, t) for t in tok_t(c[-1]["value"] + "<|im_end|>\n", add_special_tokens=False).input_ids]
            expect(got == ref[: len(got)] and ref[len(got):] == tail,
                   f"part A game {g['id']} arm {arm}: rollout input differs from the training sequence")
            n_a += 1
            n_turns += len(ag.model.calls)
    print(f"[check] part A: {n_a} game x arm replays ({len(picks)} training games, {n_turns} agent calls), "
          f"{skipped} skipped (cut at {a.max_len} tokens in training)", flush=True)



def part_b(a, env_cfg, tok_t, bop, eop, rollout, reference, new_agent, vec, words, expect, ref_in, ref_out,
           safe_open, message_rows):
    # ---------------- Part B: the rollout path on the test games ----------------
    verify = ref_in is not None
    hide = a.goal == "hidden"
    qs, notes, q_at, n_at, handles, inst = [], {}, {}, {}, {}, None
    if not verify:
        inst = json.load(open(os.path.join(a.train_dir, "data_nogoal.json")))[0]["conversations"][0]["value"]
        qs = [json.loads(l) for l in open(os.path.join(a.run_dir, "questions.jsonl"))]
        ndir = os.path.join(a.run_dir, "notes")
        for fn in sorted(os.listdir(ndir)):
            if fn.endswith(".jsonl"):
                for l in open(os.path.join(ndir, fn)):
                    n = json.loads(l)
                    if n["j"] == 0:
                        notes[n["qid"]] = n
        sdir = os.path.join(a.run_dir, "states")
        for fn in sorted(os.listdir(sdir)):
            if fn.endswith(".json"):
                idx = json.load(open(os.path.join(sdir, fn)))
                shard = os.path.join(sdir, fn[:-5] + ".safetensors")
                for pos, qid in enumerate(idx["questions"]):
                    q_at[qid] = (shard, pos)
                for e in idx["notes"]:
                    n_at[e["id"]] = (shard, e["start"], e["len"])

    def rows_of(qid):
        shard, start, length = n_at[notes[qid]["id"]]
        if shard not in handles:
            handles[shard] = safe_open(shard, "np").__enter__()
        h = torch.from_numpy(message_rows(handles[shard], q_at[qid][1], start, length, a.rows))
        return h[:1024].to(torch.bfloat16)  # the agent's cut and cast

    chunk_of = {}
    if any(s.startswith("blind") for s in a.sets):
        import csv
        chunk_of = {r["qid"]: "blind" + r["chunk"] for r in csv.DictReader(open(a.blind_csv))}
    for cname in a.sets:
        blind = cname.startswith("blind")
        split = cname if blind else {"unseen": "test", "seen": "dev"}[cname]
        by_text = {}
        for q in qs:
            if (chunk_of.get(q["qid"]) if blind else q["split"]) == cname:
                by_text[q["task"]] = q            # the loader keeps the last row of a task text
        with contextlib.redirect_stdout(io.StringIO()):
            loader = rollout.HiddenStateLoader(os.path.join(a.dataset_path, cname) if blind else a.dataset_path, split)
            all_tasks, n_tasks = rollout.tasks.AlfWorldTask.load_tasks(split, 1, -1)
        keys = list(loader.id_to_data.keys())
        expect(verify or set(keys) == set(by_text), f"{cname}: the message file's task texts are not the collection's")
        n_b, n_games, goals_hidden = 0, 0, 0
        for gi, task in enumerate(all_tasks):
            if a.games and gi >= a.games:
                break
            n_games += 1
            for variant in a.variants:
                ag = new_agent()
                ag.model.generate = _stop_after_first(ag.model)
                args = types.SimpleNamespace(plan_only_mode=False, hide_goal=hide, wrong_other_goal=True)
                game = task.game_file.split("json_2.1.1/")[-1]  # the game order differs between machines
                np.random.seed(zlib.crc32(game.encode()))
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    state = rollout.interactive_loop(task, loader, ag, {"method": variant, "noise_std": 1.0},
                                                     dict(env_cfg), args)
                if len(ag.model.calls) != 1:
                    expect(False, f"{cname} game {gi} {variant}: the agent was not called")
                    continue
                got = ag.model.calls[0]
                rows = ag.model.rows_in
                sig = hashlib.sha1(repr(got).encode()).hexdigest() + ":" + (
                    hashlib.sha1(rows.float().numpy().tobytes()).hexdigest() if rows is not None else "-")
                ref_out[f"{game}|{variant}"] = sig
                if verify:
                    expect(ref_in.get(f"{game}|{variant}") == sig,
                           f"{cname} {game} {variant}: input differs from the reference machine's")
                    n_b += 1
                    continue
                text = task.observation
                q = by_text.get(text)
                if q is None:
                    expect(False, f"{cname} game {gi}: its task text is not in the collection")
                    continue
                conv = [{"from": "human", "value": inst + "\n" + (q["room"] if hide else q["task"]) + "\n" + INTRO}, {"from": "gpt", "value": ""}]
                plan = notes[q["qid"]]["text"]
                if variant == "none":
                    h = rows_of(q["qid"])
                    slot = vec(h.shape[0])
                    expect(ag.model.rows_in is not None and torch.equal(ag.model.rows_in, h),
                           f"{cname} game {gi} latent: the rows are not this game's plan-0 rows")
                elif variant == "cross_task":
                    other = by_text[keys[state.isac_cross_task["row"]]]
                    h = rows_of(other["qid"])
                    slot = vec(h.shape[0])
                    expect(other["goal"] != q["goal"] and torch.equal(ag.model.rows_in, h),
                           f"{cname} game {gi} wrong: not another goal's rows")
                elif variant == "text":
                    slot = words(plan)
                    expect(ag.model.rows_in is None, f"{cname} game {gi} text: vectors were used")
                else:
                    slot = []
                    expect(ag.model.rows_in is None, f"{cname} game {gi} none: vectors were used")
                ref, _ = reference(conv, slot)
                expect(got == ref, f"{cname} game {gi} {variant}: first input differs from the training sequence")
                # the goal sentence must not reach the actor outside the slot
                i0 = got.index((0, bop))
                i1 = len(got) - 1 - got[::-1].index((0, eop))
                outside = tok_t.decode([v for k, v in got[:i0] + got[i1:] if k == 0])
                if hide:
                    hidden = ("Your task is to" not in outside) and (q["goal"] not in outside)
                else:   # goal visible: the task line is there once, with this game's goal
                    hidden = outside.count("Your task is to: ") == 1 and ("Your task is to: " + q["goal"]) in outside
                expect(hidden, f"{cname} game {gi} {variant}: the goal is " +
                       ("in the actor's prompt" if hide else "not once in the actor's prompt"))
                goals_hidden += hidden
                n_b += 1
        print(f"[check] part B {cname}: {n_games} of {n_tasks} games x {len(a.variants)} arms = {n_b} first inputs"
              + ("" if verify else f"; goal {'absent' if hide else 'present once'} outside the slot in {goals_hidden}"), flush=True)


def _stop_after_first(model):
    """Record the first call, then end the game (main.py turns the error into a finished game)."""
    gen = model.generate

    def once(*args, **kw):
        gen(*args, **kw)
        raise RuntimeError("prompt check: one call per game")
    return once


if __name__ == "__main__":
    main()
