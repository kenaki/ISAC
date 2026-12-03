"""Build the per-game table for the mock switch gate (ALFWorld 0.5B bench).

One row per game, with
  labels    how often each arm won that game over the sampled rollouts (logs/alfworld-0.5b/gate_labels_t03)
  features  only what the sender has BEFORE the actor plays, recomputed by feeding the stored
            prompt + plan through the sender once (no new plan is generated, so the features
            describe exactly the message the rollouts used)

Run from the Interlat root, in the container:
    python /work/ISAC/scripts/alfworld-0.5b/gate_build_table.py

Writes
    results/alfworld-0.5b-gate/label_table.csv          one row per game: labels and scalar features
    logs/alfworld-0.5b/gate_labels_t03/sender_states.npz              per game: h_prompt, h_plan (896 numbers each)

Things to know
  - Games are joined by the game path stored in each rollout file (meta.error). The file number is
    NOT used: the game order differs between machines.
  - Several games share one sender message: the sender only sees the room and the goal, and some
    games differ only in where the objects are hidden. The column message_id says which games share.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ("latent", "latent_wrong", "cot42", "cot43")
SEEDS = (1, 2, 3, 4)
MAX_ROWS = 1024  # the actor cuts every message to this many rows (prepended_length)

# The sender prompt, copied from data_collection/alfworld_collection.py (infer_chain + agent_generate).
ALFWORLD_TEMPLATE = '''
    Please provide a general plan to solve this task.\n

    The task is: {task}
    '''


def game_key(path):
    return path.split("json_2.1.1/")[-1]


def load_rollouts(root):
    """game -> {arm: [won? for seed 1..4], "first_turn": the actor's first input}"""
    games = {}
    for arm in ARMS:
        for seed in SEEDS:
            for f in glob.glob(f"{root}/{arm}/seed{seed}-*/[0-9]*.json"):
                j = json.load(open(f))
                g = games.setdefault(game_key(j["meta"]["error"]), {a: [None] * len(SEEDS) for a in ARMS})
                g[arm][seed - 1] = int(bool(j["meta"]["success"]))
                g["first_turn"] = j["conversations"][0]["value"]
    missing = [k for k, g in games.items() if any(v is None for a in ARMS for v in g[a])]
    assert not missing, f"{len(missing)} games lack some rollouts, e.g. {missing[:2]}"
    return games


def load_messages(folder):
    """(split, task text as the actor sees it) -> the sender's row. Mirrors the eval loader:
    dev/valid_seen reads test.parquet, valid_unseen reads validation.parquet, '\\n\\n' -> '\\n',
    and a later row with the same task text replaces an earlier one."""
    msgs = {}
    for fname, split in (("test.parquet", "valid_seen"), ("validation.parquet", "valid_unseen")):
        for r in pq.read_table(os.path.join(folder, fname), columns=["task", "task_id", "plan"]).to_pylist():
            msgs[(split, r["task"].replace("\n\n", "\n"))] = r
    return msgs


def match_message(game, first_turn, msgs):
    """The actor's first input ends with the task text; that text is the key of the message it was given."""
    split = game.split("/")[0]
    hits = [k for (s, k) in msgs if s == split and first_turn.rstrip().endswith(k.strip())]
    assert hits, f"no sender message found for {game}"
    return msgs[(split, max(hits, key=len))]


def n_receptacles(task):
    room = re.search(r"you see (.*?)\.\s*Your task", task, re.S)
    return room.group(1).count(", ") + 1 if room else 0


@torch.no_grad()
def sender_features(model, tok, task, plan, device):
    """Feed prompt + plan through the sender once. Position P-1 (the last prompt token) predicts plan
    token 1; position P+j-1 predicts plan token j+1."""
    prompt = "<|im_start|>user\n" + ALFWORLD_TEMPLATE.format(task=task) + "<|im_end|>\n<|im_start|>assistant\n"
    p_ids = tok(prompt, return_tensors="pt")["input_ids"]
    y_ids = tok(plan, add_special_tokens=False, return_tensors="pt")["input_ids"]
    P, T = p_ids.shape[1], y_ids.shape[1]
    ids = torch.cat([p_ids, y_ids], 1).to(device)
    out = model(ids, output_hidden_states=True)
    logp = F.log_softmax(out.logits[0].float(), -1)
    ent = -(logp.exp() * logp).sum(-1)                              # how unsure the sender is at each position
    nll = -logp[P - 1:P + T - 1].gather(1, ids[0, P:P + T, None])[:, 0]  # -log p of the tokens it actually wrote
    last = out.hidden_states[-1][0].float()
    plan_ent = ent[P - 1:P + T - 1]
    scalars = {
        "plan_len": T,
        "ent_first": ent[P - 1].item(),                 # the proposal's Gate B feature
        "ent_mean": plan_ent.mean().item(),
        "ent_max": plan_ent.max().item(),
        "ent_first32": plan_ent[:32].mean().item(),
        "nll_mean": nll.mean().item(),
    }
    h_prompt = last[P - 1].cpu().numpy()                             # the proposal's Gate C feature
    h_plan = last[P:P + min(T, MAX_ROWS)].mean(0).cpu().numpy()      # mean of the latent message's rows
    return scalars, h_prompt, h_plan, last[P:P + T].cpu()


def check_against_stored(model, tok, folder, device, n=3):
    """The stored latent message should equal the recomputed plan states. Returns the mean cosine."""
    rows = next(pq.ParquetFile(os.path.join(folder, "test.parquet")).iter_batches(batch_size=n)).to_pylist()
    cos = []
    for r in rows:
        stored = torch.tensor(np.array(r["hidden_state"], dtype=np.float32))
        _, _, _, states = sender_features(model, tok, r["task"], r["plan"], device)
        m = min(len(stored), len(states))
        cos.append(F.cosine_similarity(stored[:m], states[:m], dim=-1).mean().item())
    return float(np.mean(cos))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", default="logs/alfworld-0.5b/gate_labels_t03")
    ap.add_argument("--messages", default="/work/ISAC/_archive/2026-11-30/interlat/data/alfworld_eval")
    ap.add_argument("--sender", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out_csv", default="/work/ISAC/results/alfworld-0.5b-gate/label_table.csv")
    ap.add_argument("--out_states", default="logs/alfworld-0.5b/gate_labels_t03/sender_states.npz")
    args = ap.parse_args()

    games = load_rollouts(args.rollouts)
    msgs = load_messages(args.messages)
    print(f"{len(games)} games, {len(msgs)} distinct sender messages")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.sender)
    model = AutoModelForCausalLM.from_pretrained(args.sender, torch_dtype=torch.float32).to(device).eval()
    print(f"stored latent message vs recomputed plan states, mean cosine: "
          f"{check_against_stored(model, tok, args.messages, device):.4f} (should be about 1)")

    cache, rows, h_prompt, h_plan = {}, [], [], []
    for game in sorted(games):
        g = games[game]
        msg = match_message(game, g["first_turn"], msgs)
        mid = game.split("/")[0] + ":" + msg["task_id"]
        if mid not in cache:                       # games that share a message share its features
            cache[mid] = sender_features(model, tok, msg["task"], msg["plan"], device)[:3]
        scalars, hp, hl = cache[mid]
        row = {"game": game, "split": game.split("/")[0], "task_type": game.split("/")[1].split("-")[0],
               "message_id": mid, "n_recep": n_receptacles(msg["task"])}
        for arm in ARMS:
            row[f"{arm}_plays"] = "".join(str(v) for v in g[arm])       # e.g. 1011 = won with seeds 1, 3, 4
            row[f"{arm}_p"] = float(np.mean(g[arm]))
        row.update(scalars)
        rows.append(row); h_prompt.append(hp); h_plan.append(hl)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    np.savez_compressed(args.out_states, games=np.array([r["game"] for r in rows]),
                        h_prompt=np.stack(h_prompt).astype(np.float32), h_plan=np.stack(h_plan).astype(np.float32))
    print(f"wrote {len(rows)} rows to {args.out_csv} and states to {args.out_states}")
    print("win rate per arm:", {a: round(float(np.mean([r[f'{a}_p'] for r in rows])), 3) for a in ARMS})


if __name__ == "__main__":
    main()
