#!/usr/bin/env python3
"""Create per-task text/latent oracle records from live ALFWorld rollouts.

This version supports the standard Llama/Qwen-style setup used in Daniel's
baseline: a reasoning model, an actor model, and an adapter checkpoint with
adapter.pt/config.json. It intentionally evaluates both modes on matching
task indices and stores full traces in addition to the four gate columns.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = ROOT / "interlat" / "eval" / "alfworld" / "eval_agent"
sys.path.insert(0, str(AGENT_DIR))
sys.path.insert(0, str(ROOT / "daniel"))

from tasks.alfworld import AlfWorldTask  # noqa: E402
from train_latent_adapter import LatentAdapter  # noqa: E402


def load_model(path: str, subfolder: str | None = None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    load_kwargs = {
        "use_fast": False,
        "trust_remote_code": True,
    }
    if subfolder:
        load_kwargs["subfolder"] = subfolder
    tokenizer = AutoTokenizer.from_pretrained(path, **load_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "attn_implementation": "sdpa" if device == "cuda" else None,
    }
    if subfolder:
        model_kwargs["subfolder"] = subfolder
    model = AutoModelForCausalLM.from_pretrained(path, **model_kwargs).to(device).eval()
    return model, tokenizer, device, dtype


def action_only(text: str) -> str:
    text = text.strip()
    if "Action:" in text:
        text = text.rsplit("Action:", 1)[1]
    return text.splitlines()[0].strip().strip("` ")


def normalize_action(action: str) -> str:
    # ALFWorld demonstrations commonly use put X in/on Y; TextWorld 0.4.x
    # exposes the equivalent command as move X to Y.
    return re.sub(
        r"^put (.+?) (?:in|on) (.+)$",
        r"move \1 to \2",
        action.strip(),
        flags=re.IGNORECASE,
    )


def command_context(task: str, observation: str, admissible: List[str]) -> str:
    commands = "\n".join(f"- {x}" for x in admissible)
    return (
        "Task instruction:\n" + task +
        "\n\nCurrent observation:\n" + observation +
        "\n\nValid actions for this state:\n" + commands +
        "\n\nReturn exactly one valid ALFWorld action and nothing else."
    )


@torch.no_grad()
def generate_text(model, tokenizer, prompt: str, max_tokens: int) -> str:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()


@torch.no_grad()
def generate_plan_and_hidden(model, tokenizer, observation: str, max_tokens: int):
    prompt = "Plan how to solve this ALFWorld task.\n\n" + observation
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=True,
        output_hidden_states=True,
        return_legacy_cache=True,
    )
    hidden = [step[-1][0, -1].float().cpu() for step in output.hidden_states]
    plan = tokenizer.decode(
        output.sequences[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()
    return plan, hidden


@torch.no_grad()
def generate_latent_action(
    actor, tokenizer, adapter, hidden, prompt: str, max_tokens: int
) -> str:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(actor.device)
    embeddings = actor.get_input_embeddings()
    begin_id = tokenizer.convert_tokens_to_ids("<latent_begin>")
    end_id = tokenizer.convert_tokens_to_ids("<latent_end>")
    if begin_id is None or end_id is None or begin_id == tokenizer.unk_token_id or end_id == tokenizer.unk_token_id:
        raise RuntimeError("Actor tokenizer is missing <latent_begin>/<latent_end> tokens")
    z = adapter(
        torch.stack(hidden).to(actor.device, dtype=embeddings.weight.dtype).unsqueeze(0)
    ).squeeze(0)
    begin = embeddings(torch.tensor([[begin_id]], device=actor.device))
    end = embeddings(torch.tensor([[end_id]], device=actor.device))
    inputs_embeds = torch.cat([embeddings(ids), begin, z.unsqueeze(0), end], dim=1)
    attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=actor.device)
    output = actor.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


def load_adapter(adapter_path: str, actor, tokenizer, device: str, dtype):
    tokenizer.add_special_tokens({"additional_special_tokens": ["<latent_begin>", "<latent_end>"]})
    actor.resize_token_embeddings(len(tokenizer))
    config = json.loads((Path(adapter_path) / "config.json").read_text())
    adapter = LatentAdapter(config["sender_dim"], config["actor_dim"], config["heads"])
    adapter = adapter.to(device, dtype=dtype)
    state = torch.load(Path(adapter_path) / "adapter.pt", map_location=device, weights_only=True)
    adapter.load_state_dict(state)
    return adapter.eval()


def run_mode(task, reasoning, rtok, actor, atok, adapter, mode, args) -> Dict[str, Any]:
    task_context = task.observation
    observation = task.observation
    admissible = list(getattr(task, "admissible_commands", []))
    plan, hidden = generate_plan_and_hidden(reasoning, rtok, observation, args.plan_tokens)
    trace = []
    won = False

    for step in range(args.max_steps):
        prompt = command_context(task_context, observation, admissible)
        if mode == "text":
            generated = generate_text(actor, atok, prompt, args.action_tokens)
        else:
            generated = generate_latent_action(actor, atok, adapter, hidden, prompt, args.action_tokens)
        action = normalize_action(action_only(generated))
        admissible_before = list(admissible)
        valid = action in admissible_before if admissible_before else None
        raw_obs, reward, done, info = task.env.step([action])
        observation = str(raw_obs[0])
        admissible = list(info.get("admissible_commands", [[]])[0]) if isinstance(info, dict) else []
        won = bool(info.get("won", [False])[0]) if isinstance(info, dict) else bool(reward[0])
        trace.append({
            "step": step,
            "generated": generated,
            "action": action,
            "valid_action": valid,
            "admissible_before": admissible_before,
            "observation": observation,
        })
        if bool(done[0]) or won:
            break

    return {
        "plan": plan,
        "actions": [x["action"] for x in trace],
        "trace": trace,
        "correct": won,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reasoning-model", required=True)
    parser.add_argument("--reasoning-subfolder", default=None)
    parser.add_argument("--actor-model", required=True)
    parser.add_argument("--actor-subfolder", default=None)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--max-games", type=int, default=0, help="0 means all games in the split")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--plan-tokens", type=int, default=256)
    parser.add_argument("--action-tokens", type=int, default=64)
    parser.add_argument("--alfworld-data", required=True)
    parser.add_argument("--alfworld-config", required=True)
    parser.add_argument("--alfworld-cache", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    os.environ["ALFWORLD_DATA"] = args.alfworld_data
    os.environ["ALFWORLD_CONFIG"] = args.alfworld_config
    os.environ["ALFWORLD_CACHE_PATH"] = args.alfworld_cache

    reasoning, rtok, device, dtype = load_model(args.reasoning_model, args.reasoning_subfolder)
    actor, atok, _, _ = load_model(args.actor_model, args.actor_subfolder)
    adapter = load_adapter(args.adapter, actor, atok, device, dtype)

    text_tasks, text_total = AlfWorldTask.load_tasks(args.split, 1, -1, batch_size=1)
    latent_tasks, latent_total = AlfWorldTask.load_tasks(args.split, 1, -1, batch_size=1)
    limit = args.max_games or min(text_total, latent_total)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as handle:
        for index, (text_task, latent_task) in enumerate(zip(text_tasks, latent_tasks)):
            if index >= limit:
                break
            if text_task.game_file != latent_task.game_file:
                raise RuntimeError(
                    f"Task mismatch at index {index}: {text_task.game_file} != {latent_task.game_file}"
                )
            text_result = run_mode(text_task, reasoning, rtok, actor, atok, None, "text", args)
            latent_result = run_mode(latent_task, reasoning, rtok, actor, atok, adapter, "latent", args)
            row = {
                "task_id": str(index),
                "game_file": str(text_task.game_file),
                "text_answer": json.dumps(text_result["actions"], ensure_ascii=False),
                "text_correctness": bool(text_result["correct"]),
                "latent_answer": json.dumps(latent_result["actions"], ensure_ascii=False),
                "latent_correctness": bool(latent_result["correct"]),
                "text_plan": text_result["plan"],
                "latent_plan": latent_result["plan"],
                "text_trace": text_result["trace"],
                "latent_trace": latent_result["trace"],
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(json.dumps({
                "task": index,
                "text_correct": row["text_correctness"],
                "latent_correct": row["latent_correctness"],
            }))

    print(f"Wrote oracle dataset to {output}")


if __name__ == "__main__":
    main()
