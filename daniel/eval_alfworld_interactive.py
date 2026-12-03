#!/usr/bin/env python3
"""Run the trained reasoning/actor pair through the live ALFWorld environment.

This is intentionally separate from the offline trajectory evaluator. It uses
the ALFWorld installation/cache and reports actual game success.
"""

import argparse, json, os, re, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "interlat" / "eval" / "alfworld" / "eval_agent"
sys.path.insert(0, str(AGENT_DIR))
from tasks.alfworld import AlfWorldTask  # noqa: E402
from train_latent_adapter import LatentAdapter  # noqa: E402


def load_model(path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(path, use_fast=False)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype,
        attn_implementation="sdpa" if device == "cuda" else None).to(device).eval()
    return model, tok, device, dtype


@torch.no_grad()
def generate(model, tok, messages, max_new_tokens):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def plan_and_hidden(reasoner, tok, observation, max_new_tokens):
    messages = [{"role": "user", "content": "Plan how to solve this ALFWorld task.\n\n" + observation}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(reasoner.device)
    out = reasoner.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id, return_dict_in_generate=True,
                            output_hidden_states=True)
    vectors = [step[-1][0, -1].float().cpu() for step in out.hidden_states]
    return tok.decode(out.sequences[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip(), vectors


@torch.no_grad()
def latent_action(actor, tok, adapter, hidden, observation, max_new_tokens):
    prompt = tok.apply_chat_template([{"role": "user", "content": observation}], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(actor.device)
    emb = actor.get_input_embeddings()
    z = adapter(torch.stack(hidden).to(actor.device, dtype=emb.weight.dtype).unsqueeze(0)).squeeze(0)
    b = emb(torch.tensor([[tok.convert_tokens_to_ids("<latent_begin>")]], device=actor.device))
    e = emb(torch.tensor([[tok.convert_tokens_to_ids("<latent_end>")]], device=actor.device))
    x = torch.cat([emb(ids), b, z.unsqueeze(0), e], dim=1)
    mask = torch.ones(x.shape[:2], dtype=torch.long, device=actor.device)
    out = actor.generate(inputs_embeds=x, attention_mask=mask, max_new_tokens=max_new_tokens,
                         do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0], skip_special_tokens=True).strip()


def action_only(text):
    text = text.strip()
    if "Action:" in text: text = text.split("Action:", 1)[1]
    return text.splitlines()[0].strip().strip("` ")


def normalize_alfworld_action(action):
    """Translate paper/demo put syntax to ALFWorld 0.4.x TextWorld syntax."""
    action = action.strip()
    # Demonstrations commonly use: put <object> in/on <receptacle>.
    # AlfredTWEnv's grammar uses: move <object> to <receptacle>.
    return re.sub(r"^put (.+?) (?:in|on) (.+)$", r"move \1 to \2", action, flags=re.IGNORECASE)


def command_context(observation, admissible):
    if not admissible:
        return observation
    commands = "\n".join(f"- {command}" for command in admissible)
    return observation + "\n\nValid actions for this state:\n" + commands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reasoning", required=True)
    ap.add_argument("--actor", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--mode", choices=["text", "latent"], required=True)
    ap.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    ap.add_argument("--max-games", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--plan-tokens", type=int, default=256)
    ap.add_argument("--action-tokens", type=int, default=64)
    ap.add_argument("--output", required=True)
    ap.add_argument("--alfworld-cache", default="/root/.cache/alfworld")
    ap.add_argument("--alfworld-root", default=None,
                    help="Local ALFWorld checkout containing configs/base_config.yaml and downloaded data")
    ap.add_argument("--alfworld-data", default=None,
                    help="Directory containing downloaded json_2.1.1 and logic data")
    ap.add_argument("--alfworld-config", default=None,
                    help="Official ALFWorld base_config.yaml")
    args = ap.parse_args()
    if args.alfworld_root:
        root = Path(args.alfworld_root).expanduser()
        args.alfworld_data = args.alfworld_data or str(root)
        args.alfworld_config = args.alfworld_config or str(root / "configs" / "base_config.yaml")
    args.alfworld_data = args.alfworld_data or "/workspace/alfworld-data"
    args.alfworld_config = args.alfworld_config or "/workspace/alfworld/configs/base_config.yaml"
    os.environ["ALFWORLD_CACHE_PATH"] = args.alfworld_cache
    os.environ["ALFWORLD_DATA"] = args.alfworld_data
    if Path(args.alfworld_config).is_file():
        os.environ["ALFWORLD_CONFIG"] = args.alfworld_config
    else:
        raise SystemExit(f"Missing ALFWorld config: {args.alfworld_config}")
    reasoner, rtok, device, dtype = load_model(args.reasoning)
    actor, atok, _, _ = load_model(args.actor)
    atok.add_special_tokens({"additional_special_tokens": ["<latent_begin>", "<latent_end>"]}); actor.resize_token_embeddings(len(atok))
    adapter = None
    if args.mode == "latent":
        if not args.adapter: raise SystemExit("latent mode requires --adapter")
        cfg = json.loads((Path(args.adapter) / "config.json").read_text())
        adapter = LatentAdapter(cfg["sender_dim"], cfg["actor_dim"], cfg["heads"]).to(device, dtype=dtype)
        adapter.load_state_dict(torch.load(Path(args.adapter) / "adapter.pt", map_location=device, weights_only=True)); adapter.eval()
    tasks, total = AlfWorldTask.load_tasks(args.split, 1, -1, batch_size=1)
    results = []
    for game_idx, task in enumerate(tasks):
        if game_idx >= args.max_games: break
        # Keep the original task instruction available after each environment
        # step. The raw TextWorld response only describes the new state and
        # otherwise causes the actor to forget its objective.
        task_context = task.observation
        observation = task.observation
        admissible = list(getattr(task, "admissible_commands", []))
        if game_idx == 0:
            print("Initial admissible actions:", admissible)
        plan, hidden = plan_and_hidden(reasoner, rtok, observation, args.plan_tokens)
        won = False; trace = []
        for step in range(args.max_steps):
            grounded_observation = command_context(
                "Task instruction:\n" + task_context +
                "\n\nCurrent observation:\n" + observation,
                admissible,
            )
            if args.mode == "text":
                prompt = grounded_observation + "\n\nPlanner plan:\n" + plan + "\n\nReturn exactly one valid ALFWorld action."
                generated = generate(actor, atok, [{"role": "user", "content": prompt}], args.action_tokens)
            else:
                generated = latent_action(actor, atok, adapter, hidden, grounded_observation, args.action_tokens)
            action = normalize_alfworld_action(action_only(generated))
            admissible_before = list(admissible)
            valid = action in admissible if admissible else None
            raw_obs, reward, done, info = task.env.step([action])
            observation = str(raw_obs[0])
            admissible = list(info.get("admissible_commands", [[]])[0]) if isinstance(info, dict) else []
            won = bool(info.get("won", [False])[0]) if isinstance(info, dict) else bool(reward[0])
            trace.append({"step": step, "generated": generated, "action": action,
                          "valid_action": valid, "admissible_before": admissible_before,
                          "observation": observation})
            if bool(done[0]) or won: break
        results.append({"game": game_idx, "task_id": str(task.task_id), "won": won, "steps": len(trace), "plan": plan, "trace": trace})
        print(f"game {game_idx+1}: won={won} steps={len(trace)}")
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text("\n".join(json.dumps(x) for x in results) + "\n")
    print(json.dumps({"mode": args.mode, "games": len(results), "success_rate": sum(x["won"] for x in results) / max(len(results), 1)}))


if __name__ == "__main__": main()
