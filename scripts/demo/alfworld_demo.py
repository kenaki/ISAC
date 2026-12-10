#!/usr/bin/env python
"""Live demo of the ISAC ALFWorld actors: pick a game, read or rewrite the sender's message, and watch the
latent actor and the text actor play it.

The setup is the paper's: Qwen3-4B sender, Qwen3-4B-Base actors at checkpoint 500, goal hidden from the actor
(the message is its only source of the goal), greedy decoding, 20 steps. The game loop reuses the rollout code
(eval_agent: AlfWorldTask, AlfWorldEnv, HiddenAgent and main.py's prompt edit), so an unedited saved message
replays the saved rollout. `check` tests that.

Messages:
  saved plan 0/1/2   the vectors and words saved for that game (data/alfworld/rollout, p1, p2): exact replay
  edited or new      the words go to the text actor as they are; for the latent actor the sender (Qwen3-4B,
                     float32) reads them under its own prompt and its last-layer states become the message
                     (teacher forcing, the same rows as the training export: h_1, then plan tokens 0..L-2)
  empty              no message at all

Modes: latent, text, both (side by side), switch (the readback gate of the paper: the latent actor writes its
first reply; if the frozen verifier says its first thought does not match the goal, the game is replayed by
the text actor from the start), and "tell the actor the goal" (the repair arm: the task line stays in).

Run in the container, from anywhere (it moves to interlat/):
  docker exec -d interlat bash -c "python /work/ISAC/scripts/demo/alfworld_demo.py serve > /work/ISAC/interlat/logs/demo.log 2>&1"
  then open http://<container ip>:7860  (docker inspect interlat --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}')
  docker exec -i interlat python /work/ISAC/scripts/demo/alfworld_demo.py check --games 3     replay = saved rollout?
  docker exec -i interlat python /work/ISAC/scripts/demo/alfworld_demo.py check-states --games 3   sender states = saved?
"""
import argparse
import csv
import glob
import importlib.util
import json
import os
import re
import sys
import threading
import time
import traceback
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # every model is in the local cache
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ISAC = HERE.parents[1]
INTERLAT = ISAC / "interlat"
EVAL = INTERLAT / "eval" / "alfworld" / "eval_agent"
ALF_SCRIPTS = ISAC / "scripts" / "alfworld"
GATE = ISAC / "results" / "alfworld-4b-gate"
RESULTS = INTERLAT / "results_alfworld"
ALFDATA = Path(os.environ.get("ALFWORLD_DATA", ISAC / "external" / "alfworld_data"))
RUNS = {"latent": "alfworld-4b-nogoal-latent-s1", "text": "alfworld-4b-nogoal-text-s1"}
SENDER = "Qwen/Qwen3-4B"
GAME_DIRS = {"unseen": "valid_unseen", "seen": "valid_seen",
             "blind0": "isac_blind/blind0", "blind1": "isac_blind/blind1", "blind2": "isac_blind/blind2"}
PLAN_DIRS = {0: "data/alfworld/rollout", 1: "data/alfworld/rollout/p1", 2: "data/alfworld/rollout/p2"}
MSG_FILES = {"full": ["full/test.parquet", "full/validation.parquet"],
             "blind": ["blind/blind0/validation.parquet", "blind/blind1/validation.parquet",
                       "blind/blind2/validation.parquet"]}
COLLECT = {"full": "data/alfworld/collect/full/questions.jsonl", "blind": "data/alfworld/collect/blind/questions.jsonl"}

os.chdir(INTERLAT)  # rollout_cfg paths are relative to interlat/, as in rollout.sh
for p in (EVAL, INTERLAT / "core_training", ALF_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import torch  # noqa: E402

_spec = importlib.util.spec_from_file_location("isac_rollout_main", EVAL / "main.py")
rollout_main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rollout_main)  # imports tasks, agents, envs the way the rollouts do
import agents  # noqa: E402
import envs  # noqa: E402
import tasks  # noqa: E402

ENV_CFG = json.load(open(ALF_SCRIPTS / "rollout_cfg" / "alfworld_train_inst.json"))["env_config"]
AGENT_CFG = json.load(open(EVAL / "configs" / "model" / "hidden_greedy.json"))["config"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---------------------------------------------------------------- games and messages

def load_catalog():
    """The 1,064 evaluation games with their paper outcomes (greedy, plan 0) and readback scores."""
    games = []
    for r in csv.DictReader(open(GATE / "readback_p1_flags.csv")):
        key = f"{r['set']}/{r['task_folder']}/{r['trial']}"
        gf = ALFDATA / "json_2.1.1" / GAME_DIRS[r["set"]] / r["task_folder"] / r["trial"] / "game.tw-pddl"
        games.append({"key": key, "set": r["set"], "group": r["group"], "type": r["type"], "goal": r["goal"],
                      "message": r["message"], "latent": int(r["latent0"]), "text": int(r["text0"]),
                      "score0": float(r["score0"]), "flag0": int(r["flag0"]),
                      "score1": float(r["score"]), "flag1": int(r["flag"]), "game_file": str(gf)})
    return games


class Messages:
    """Saved messages (vectors and words) by plan number and message key, read one row at a time."""

    def __init__(self):
        import pyarrow.parquet as pq
        self.pq = pq
        self.at, self.files = {}, {}
        for plan, base in PLAN_DIRS.items():
            for src, rels in MSG_FILES.items():
                for rel in rels:
                    path = INTERLAT / base / rel
                    if not path.exists():
                        continue
                    ids = pq.read_table(path, columns=["task_id"]).column("task_id").to_pylist()
                    for i, qid in enumerate(ids):
                        self.at[(plan, f"{src}:{qid}")] = (path, i)
        self.prompts, self.rooms = {}, {}
        for src, rel in COLLECT.items():
            path = INTERLAT / rel
            if path.exists():
                for line in open(path):
                    q = json.loads(line)
                    self.prompts[f"{src}:{q['qid']}"] = q["prompt"]
                    self.rooms[f"{src}:{q['qid']}"] = q["room"]
        log(f"[messages] {len(self.at)} saved messages, {len(self.prompts)} sender prompts")

    def _row(self, plan, key, columns):
        path, i = self.at[(plan, key)]
        f = self.files.get(path) or self.files.setdefault(path, self.pq.ParquetFile(path))
        for rg in range(f.num_row_groups):
            n = f.metadata.row_group(rg).num_rows
            if i < n:
                return f.read_row_group(rg, columns=columns), i
            i -= n
        raise KeyError((plan, key))

    def has(self, plan, key):
        return (plan, key) in self.at

    def plan_text(self, plan, key):
        t, i = self._row(plan, key, ["plan"])
        return t.column("plan")[i].as_py()

    def vectors(self, plan, key):
        t, i = self._row(plan, key, ["hidden_state"])
        rows = t.column("hidden_state").combine_chunks()[i].values   # list<float> per row
        return torch.from_numpy(rows.flatten().to_numpy(zero_copy_only=False).reshape(len(rows), -1).copy())


# ---------------------------------------------------------------- models

class Sender:
    """Qwen3-4B, float32 as in the collection: writes plans and turns any plan into message vectors."""

    def __init__(self):
        self.tok = self.model = None
        self.lock = threading.Lock()

    def load(self):
        with self.lock:
            if self.model is None:
                from transformers import AutoModelForCausalLM, AutoTokenizer
                log("[sender] loading", SENDER)
                self.tok = AutoTokenizer.from_pretrained(SENDER)
                self.model = AutoModelForCausalLM.from_pretrained(SENDER, dtype=torch.float32, device_map="cuda").eval()

    @torch.no_grad()
    def vectors(self, prompt, plan_text=None, plan_ids=None):
        """Rows h_1, then the states at plan tokens 0..L-2 (scripts/bird/common.py message_rows, mode paper)."""
        self.load()
        if plan_ids is None:
            plan_ids = self.tok(plan_text, add_special_tokens=False)["input_ids"]
        p = self.tok(prompt)["input_ids"]
        ids = torch.tensor([p + list(plan_ids)], device=self.model.device)
        hs = self.model.model(ids).last_hidden_state[0]
        return hs[len(p) - 1:len(p) + len(plan_ids) - 1].float().cpu()

    def write(self, prompt, emit):
        """Sample a new plan with the collection's settings, sending pieces to emit() as they come.
        If emit() fails (the page went away), generation stops at the next token."""
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
        self.load()
        stop = threading.Event()

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return torch.full((input_ids.shape[0],), stop.is_set(), dtype=torch.bool, device=input_ids.device)

        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.model.device)
        kw = dict(**ids, streamer=streamer, do_sample=True, temperature=0.7, top_p=0.9, top_k=50, max_new_tokens=1024,
                  stopping_criteria=StoppingCriteriaList([Stop()]))
        th = threading.Thread(target=self.model.generate, kwargs=kw, daemon=True)
        th.start()
        try:
            for piece in streamer:
                emit(piece)
        finally:
            stop.set()
            th.join()


class Verifier:
    """The frozen readback verifier (scripts/alfworld/readback_verifier.py, results/.../readback_verifier.npz)."""

    def __init__(self):
        import readback_verifier as V
        self.V, self.head = V, V.load()
        self.cut = float(self.head["cut"])

    def score(self, goal, reply):
        thought = reply.split("Action:")[0].strip()
        return float(self.V.mismatch(self.head, [goal], [thought])[0])


class Demo:
    def __init__(self, step=500, preload=True):
        self.games = load_catalog()
        self.by_key = {g["key"]: g for g in self.games}
        self.msgs = Messages()
        self.actors = {}
        for arm, run in RUNS.items():
            ckpt = INTERLAT / "runs" / run / f"checkpoint-{step}"
            log(f"[actor] {arm}: {ckpt}")
            self.actors[arm] = agents.HiddenAgent(dict(AGENT_CFG), str(ckpt))
        self.sender = Sender()
        self._verifier = None
        self.gpu = threading.Lock()
        if preload:
            self.sender.load()
            self.verifier()

    def verifier(self):
        if self._verifier is None:
            self._verifier = Verifier()
        return self._verifier

    def detail(self, key):
        g = self.by_key[key]
        plans = {p: self.msgs.plan_text(p, g["message"]) for p in PLAN_DIRS if self.msgs.has(p, g["message"])}
        return {**{k: v for k, v in g.items() if k != "game_file"}, "room": self.msgs.rooms.get(g["message"], ""),
                "plans": plans}

    def message(self, g, plan_text, saved_plan, need_vectors=True):
        """(vectors or None, words or None, description) for the actors."""
        if plan_text is None or not plan_text.strip():
            return None, None, "no message"
        n_words = len(self.actors["text"].tokenizer(plan_text, add_special_tokens=False)["input_ids"])
        if saved_plan is not None and self.msgs.has(saved_plan, g["message"]) \
                and plan_text == self.msgs.plan_text(saved_plan, g["message"]):
            vec = self.msgs.vectors(saved_plan, g["message"]) if need_vectors else None
            desc = f"saved sender plan {saved_plan}"
        else:
            vec = self.sender.vectors(self.msgs.prompts[g["message"]], plan_text) if need_vectors else None
            desc = "your text, read by the sender"
        return vec, plan_text, desc + f" · {n_words} tokens" + (f" → {vec.shape[0]} vectors" if vec is not None else "")


def msg_viz(vec, n_dims=28, n_cols=180):
    """A small picture of a latent message for the page: the n_dims most varied of its 2,560 dimensions,
    rows averaged into at most n_cols columns, each dimension standardised, as integers 0..99."""
    x = vec.float()[:, vec.float().var(0).topk(n_dims).indices.sort().values]
    if x.shape[0] > n_cols:
        e = torch.linspace(0, x.shape[0], n_cols + 1).long().tolist()
        x = torch.stack([x[e[i]:max(e[i + 1], e[i] + 1)].mean(0) for i in range(n_cols)])
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    return ((x.clamp(-2.5, 2.5) + 2.5) / 5 * 99).round().int().T.tolist()


def tw_env(game_file):
    """An ALFWorld text env holding one game, built the way AlfWorldTask.load_tasks builds the split's env."""
    import yaml
    from alfworld.agents.environment import get_environment
    cfg = yaml.safe_load(open(ALFDATA / "base_config.yaml"))
    cfg["dataset"]["data_path"] = str(Path(game_file).parent)
    env = get_environment(cfg["env"]["type"])(cfg, train_eval="train")
    assert len(env.game_files) == 1, f"{game_file}: {len(env.game_files)} games found"
    return env.init_env(batch_size=1)


def split_reply(reply):
    thought, _, action = reply.partition("Action:")
    return re.sub(r"^\s*Thought:\s*", "", thought).strip(), action.strip()


def play(agent, game_file, message, goal_shown=False, seed=0):
    """Yield one event per step of one game, as main.py's interactive_loop plays it."""
    tw = tw_env(game_file)
    try:
        obs, info = tw.reset()
        obs = "\n".join(obs[0].split("\n\n")[1:])
        task = tasks.AlfWorldTask(task_id=0, game_file=info["extra.gamefile"][0], env=tw, obs=obs)
        env = envs.AlfWorldEnv(task, **ENV_CFG)
        _, state = env.reset([game_file])
        task_text = state.history[2]["content"]
        state.history[0]["content"] += "\n" + rollout_main.actor_task_text(task_text, not goal_shown) + "\n"
        del state.history[1]
        del state.history[1]
        agent.embedded_messages = []
        rel = str(task.game_file).split("json_2.1.1/")[-1]
        game_seed = (zlib.crc32(rel.encode()) + 1000003 * seed) % (2 ** 32)
        np.random.seed(game_seed)
        torch.manual_seed(game_seed)
        yield {"t": "start", "prompt": state.history[0]["content"]}
        while not state.finished:
            t0 = time.time()
            try:
                reply = agent(state.history, message)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                yield {"t": "end", "won": False, "steps": state.steps, "reason": f"agent error: {e}"}
                return
            sec = time.time() - t0
            obs, state = env.step(reply)
            thought, action = split_reply(reply)
            yield {"t": "step", "n": state.steps, "reply": reply, "thought": thought, "action": action,
                   "obs": obs.removeprefix("Observation: "), "sec": round(sec, 1)}
        yield {"t": "end", "won": bool(state.success), "steps": state.steps, "reason": state.terminate_reason}
    finally:
        try:
            tw.close()
        except Exception:  # noqa: BLE001
            pass


def run_mode(demo, g, mode, vec, words, desc, goal_shown):
    """Events for one request; each carries the actor that produced it."""
    def tag(actor, it):
        for ev in it:
            yield {**ev, "actor": actor}

    wdesc = desc.split(" → ")[0]  # the text actor gets the tokens, not the vectors

    if mode in ("latent", "text"):
        msg = vec if mode == "latent" else words
        yield {"t": "begin", "actor": mode, "desc": desc if mode == "latent" else wdesc}
        yield from tag(mode, play(demo.actors[mode], g["game_file"], msg, goal_shown))
    elif mode == "both":
        yield {"t": "begin", "actor": "latent", "desc": desc}
        yield {"t": "begin", "actor": "text", "desc": wdesc}
        its =[tag("latent", play(demo.actors["latent"], g["game_file"], vec, goal_shown)),
               tag("text", play(demo.actors["text"], g["game_file"], words, goal_shown))]
        while its:
            for it in list(its):
                ev = next(it, None)
                if ev is None:
                    its.remove(it)
                else:
                    yield ev
    elif mode == "switch":
        ver = demo.verifier()
        yield {"t": "begin", "actor": "latent", "desc": desc}
        it = tag("latent", play(demo.actors["latent"], g["game_file"], vec, goal_shown))
        for ev in it:
            yield ev
            if ev["t"] == "step" and ev["n"] == 1:
                score = ver.score(g["goal"], ev["reply"])
                flag = score > ver.cut
                yield {"t": "gate", "score": score, "cut": ver.cut, "flag": flag, "goal": g["goal"],
                       "thought": ev["thought"]}
                if flag:
                    it.close()
                    yield {"t": "begin", "actor": "text", "desc": wdesc + " · switched to words"}
                    yield from tag("text", play(demo.actors["text"], g["game_file"], words, goal_shown))
                    return
    else:
        raise ValueError(mode)


# ---------------------------------------------------------------- web server

class Handler(BaseHTTPRequestHandler):
    demo: Demo = None

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            log("[http]", fmt % args)

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def _emit(self, obj):
        self.wfile.write((json.dumps(obj) + "\n").encode())
        self.wfile.flush()

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/games":
            keep = ("key", "set", "group", "type", "goal", "latent", "text", "score0", "flag0")
            self._json([{k: g[k] for k in keep} for g in self.demo.games])
        elif u.path == "/api/game":
            key = parse_qs(u.query).get("key", [""])[0]
            if key not in self.demo.by_key:
                return self._json({"error": "no such game"}, 404)
            self._json(self.demo.detail(key))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
        g = self.demo.by_key.get(req.get("key"))
        if g is None:
            return self._json({"error": "no such game"}, 404)
        if not self.demo.gpu.acquire(blocking=False):
            return self._json({"error": "a game is already running; stop it first"}, 409)
        try:
            self._stream_start()
            if u.path == "/api/write":
                self.demo.sender.write(self.demo.msgs.prompts[g["message"]], lambda s: self._emit({"t": "piece", "s": s}))
                self._emit({"t": "done"})
            elif u.path == "/api/play":
                mode = req.get("mode", "both")
                self._emit({"t": "status", "s": "preparing the message"})
                vec, words, desc = self.demo.message(g, req.get("plan", ""), req.get("saved_plan"),
                                                     need_vectors=mode != "text")
                log(f"[play] {g['key']} mode={mode} goal_shown={bool(req.get('goal_shown'))} {desc}")
                if vec is not None:
                    self._emit({"t": "viz", "rows": int(vec.shape[0]), "dims": int(vec.shape[1]), "m": msg_viz(vec)})
                events = run_mode(self.demo, g, mode, vec, words, desc, bool(req.get("goal_shown")))
                try:
                    for ev in events:
                        self._emit(ev)
                finally:
                    events.close()  # closes the game envs at once when the page stops the game
                self._emit({"t": "done"})
            else:
                self._emit({"t": "error", "s": f"unknown request {u.path}"})
        except (BrokenPipeError, ConnectionResetError):
            log("[http] client went away; game stopped")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            try:
                self._emit({"t": "error", "s": str(e)})
            except Exception:  # noqa: BLE001
                pass
        finally:
            self.demo.gpu.release()


def serve(a):
    Handler.demo = Demo(step=a.step, preload=not a.lazy)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    log(f"[serve] ready on http://{a.host}:{a.port}")
    srv.serve_forever()


# ---------------------------------------------------------------- checks

def saved_plays(arm, set_):
    """Saved greedy plays of one arm on one set: relative game path -> (won, actor replies)."""
    out = {}
    for f in glob.glob(str(RESULTS / f"{RUNS[arm]}-500" / set_ / arm / "**" / "*.json"), recursive=True):
        d = json.load(open(f))
        if not isinstance(d, dict) or "conversations" not in d:
            continue
        rel = str(d["meta"]["error"]).split("json_2.1.1/")[-1]
        out[rel] = (bool(d["meta"]["success"]), [t["value"] for t in d["conversations"] if t["from"] == "gpt"])
    return out


def check(a):
    demo = Demo(preload=False)
    games = [g for g in demo.games if g["set"] == a.set][a.skip:a.skip + a.games]
    bad = 0
    for arm in a.arms:
        saved = saved_plays(arm, a.set)
        for g in games:
            rel = g["game_file"].split("json_2.1.1/")[-1]
            if rel not in saved:
                log(f"[check] {arm} {g['key']}: no saved play")
                continue
            won0, replies0 = saved[rel]
            vec = demo.msgs.vectors(0, g["message"])
            words = demo.msgs.plan_text(0, g["message"])
            replies, won, t0 = [], None, time.time()
            for ev in play(demo.actors[arm], g["game_file"], vec if arm == "latent" else words):
                if ev["t"] == "step":
                    replies.append(ev["reply"])
                elif ev["t"] == "end":
                    won = ev["won"]
            same = sum(x == y for x, y in zip(replies, replies0))
            first = next((i for i, (x, y) in enumerate(zip(replies, replies0)) if x != y), None)
            ok = replies == replies0 and won == won0
            bad += not ok
            log(f"[check] {arm:6s} {g['key'][:90]}: {'SAME' if ok else 'DIFFERENT'} | won {won} (saved {won0}) | "
                f"{same}/{len(replies0)} replies identical" + (f", first difference at step {first + 1}" if first is not None else "")
                + f" | {time.time() - t0:.0f}s")
            if first is not None:
                log(f"    saved: {replies0[first]!r}\n    now:   {replies[first]!r}")
    log(f"[check] {'all replays match' if bad == 0 else f'{bad} replays differ'}")


def check_states(a):
    """Sender vectors by teacher forcing the saved plan tokens, against the saved message rows."""
    msgs, sender = Messages(), Sender()
    games = [g for g in load_catalog() if g["set"] == a.set][a.skip:a.skip + a.games]
    for g in games:
        src, qid = g["message"].split(":")
        run = INTERLAT / COLLECT[src].rsplit("/", 1)[0]
        note = next(json.loads(line) for f in sorted(glob.glob(str(run / "notes" / "*.jsonl"))) for line in open(f)
                    if f'"qid": "{qid}"' in line and json.loads(line)["j"] == 0)
        saved = msgs.vectors(0, g["message"])
        mine = sender.vectors(msgs.prompts[g["message"]], plan_ids=note["token_ids"])
        retok = sender.tok(note["text"], add_special_tokens=False)["input_ids"] == note["token_ids"]
        cos = torch.nn.functional.cosine_similarity(saved, mine, dim=1)
        rel = (saved - mine).norm(dim=1) / saved.norm(dim=1)
        log(f"[states] {g['message']}: rows {tuple(saved.shape)} vs {tuple(mine.shape)} | cosine min {cos.min():.6f} | "
            f"relative error max {rel.max():.2e} median {rel.median():.2e} | text re-tokenizes to the same ids: {retok}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--step", type=int, default=500)
    s.add_argument("--lazy", action="store_true", help="load the sender and the verifier on first use")
    for name in ("check", "check-states"):
        c = sub.add_parser(name)
        c.add_argument("--set", default="unseen", choices=list(GAME_DIRS))
        c.add_argument("--games", type=int, default=3)
        c.add_argument("--skip", type=int, default=0)
        if name == "check":
            c.add_argument("--arms", nargs="+", default=["latent", "text"], choices=list(RUNS))
    a = ap.parse_args()
    {"serve": serve, "check": check, "check-states": check_states}[a.cmd](a)


if __name__ == "__main__":
    main()
