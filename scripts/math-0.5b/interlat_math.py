"""Interlat on MATH: build the training file and run a latent-aware evaluation.

Run from the root of an Interlat clone (github.com/XiaoDu-flying/Interlat), or pass --repo.

build-train
    The repo's collector saves task / plan / hidden_state but not the MATH reference
    solution, so quick_start.sh ends up training the actor to repeat the sender's plan.
    This joins each collected row back to its MATH solution (by problem text) and writes
    the 4-turn JSON that core_training/train.py expects, with the solution as the target.

eval
    The repo's eval/math/math_evaluator.py scores a plain HF model and never uses latents.
    This rebuilds the exact training prompt, splices a message between <bop> and <eop>,
    generates greedily, and scores with the repo's own \\boxed{} extractor.

    Message modes (same trained actor, only the slot contents change):
      latent     adapter(H): the sender's hidden states (paper's Interlat row)
      text       the sender's plan as token embeddings (same actor, text channel)
      crosstask  adapter(H) from a different problem (paper's CrossTask check)
      nocomm     empty message: <bop><eop>

    Writes <out>/<mode>.jsonl (one row per problem, resumable) and <out>/summary.json.
    With both latent and text, summary.json also has the per-problem oracle gate.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

SUBJECTS = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
]
INSTRUCTION = "Solve the following math problem. Show your work and put the final answer in \\boxed{}."
# Appended by core_training/data_processor.make_supervised_data_module; the latents go right after it.
PLAN_LEAD = "\nNow, you are given a step-by-step plan to complete this task as follow: "
MARKER = "<FIRST_HUMAN_END>"
MODES = ("latent", "text", "crosstask", "nocomm")


def load_hidden_dataset(path):
    """Same lookup order as core_training/hidden_state_loader.py."""
    from datasets import load_dataset, load_from_disk

    p = Path(path)
    if (p / "hf_dataset").is_dir():
        return load_from_disk(str(p / "hf_dataset"))
    if (p / "dataset_info.json").exists() or (p / "state.json").exists():
        return load_from_disk(str(p))
    for name in ("data.parquet", "data_full.parquet"):
        if (p / name).is_file():
            return load_dataset("parquet", data_files=str(p / name), split="train")
    raise SystemExit(f"No hidden-state dataset found under {p}")


def load_math_solutions(split):
    """problem text -> reference solution, across all seven MATH subjects."""
    from datasets import load_dataset

    out = {}
    for subject in SUBJECTS:
        for row in load_dataset("EleutherAI/hendrycks_math", subject, split=split):
            out[row["problem"]] = row["solution"]
    return out


def read_meta(ds):
    """Every column except hidden_state, so the latents stay on disk."""
    cols = [c for c in ("task_id", "task", "plan", "task_level", "task_type") if c in ds.column_names]
    return ds.select_columns(cols).to_list()


# ---------------------------------------------------------------- build-train

def build_train(args):
    ds = load_hidden_dataset(args.hidden_data)
    meta = read_meta(ds)
    solutions = load_math_solutions(args.split)

    rows, missing = [], 0
    for m in meta:
        solution = solutions.get(m["task"])
        if solution is None:
            missing += 1
            continue
        rows.append({
            "id": m["task_id"],
            "conversations": [
                {"from": "human", "value": INSTRUCTION},
                {"from": "gpt", "value": "OK."},
                {"from": "human", "value": m["task"]},
                {"from": "gpt", "value": solution},
            ],
        })
    if args.limit:
        random.Random(0).shuffle(rows)
        rows = rows[: args.limit]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"Wrote {len(rows)} examples to {args.out} ({missing} rows had no matching MATH problem)")


# ---------------------------------------------------------------- eval

def load_actor(ckpt, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core_training.hidden_model.custom_model import ModelWithInsertedHiddenState

    ckpt = Path(ckpt)
    cfg = json.loads((ckpt / "prepended_config.json").read_text())
    tok = AutoTokenizer.from_pretrained(str(ckpt), use_fast=False)
    for t in ("<bop>", "<eop>", MARKER):
        if t not in tok.get_vocab():
            raise SystemExit(f"{t} missing from the checkpoint tokenizer; is {ckpt} an Interlat run?")

    # tie_word_embeddings=False: the checkpoint stores a trained lm_head.weight that differs from
    # embed_tokens, but Qwen2.5-0.5B's config says tied, so a default load silently discards the
    # trained output layer and reuses the input embeddings (the actor then can't emit <|im_end|>).
    base = AutoModelForCausalLM.from_pretrained(
        str(ckpt), torch_dtype=torch.bfloat16, attn_implementation="sdpa", tie_word_embeddings=False
    )
    hidden = base.config.hidden_size
    model = ModelWithInsertedHiddenState(
        base, cfg["prepended_length"], hidden,
        num_heads=cfg["mha_num_heads"], prepended_input_dim=hidden,
    )
    state = torch.load(ckpt / "hidden_mha_state.pt", map_location="cpu")
    for name in ("hidden_mha", "pre_ln", "post_ln", "adaptive_proj"):
        getattr(model, name).load_state_dict(state[name])
    model.tokenizer = tok
    model.to(device=device, dtype=torch.bfloat16).eval()
    return model, tok, cfg["prepended_length"]


def prompt_halves(tok, template_model, task):
    """Token ids before and after the message slot, built with the same fastchat template as training."""
    from core_training.fastchat.model.model_adapter import get_model_adapter

    conv = get_model_adapter(template_model).get_default_conv_template(template_model)
    if getattr(conv, "system_message", None) in (None, ""):
        conv.set_system_message("You are a helpful assistant.")
    conv.append_message(conv.roles[0], INSTRUCTION + "\n" + task + PLAN_LEAD + MARKER)
    conv.append_message(conv.roles[1], None)
    before, after = conv.get_prompt().split(MARKER)
    return tok(before).input_ids, tok(after, add_special_tokens=False).input_ids


def hidden_of(ds, idx, max_len):
    h = torch.from_numpy(np.asarray(ds[idx]["hidden_state"], dtype=np.float32))
    return h[:max_len]  # training keeps the first prepended_length rows


@torch.no_grad()
def message(model, tok, mode, ds, idx, partner_idx, plan, max_len, mix_ratio=1.0):
    emb = model.get_input_embeddings()
    dev = emb.weight.device
    if mode == "nocomm":
        return emb.weight[:0]
    if mode == "text":
        ids = tok(plan, add_special_tokens=False).input_ids
        return emb(torch.tensor(ids, device=dev))
    h = hidden_of(ds, partner_idx if mode == "crosstask" else idx, max_len)
    if h.shape[-1] != model.hidden_size:
        raise SystemExit(
            f"Sender width {h.shape[-1]} != actor width {model.hidden_size}. "
            "The repo does not save input_projector, so mixed widths can't be evaluated from a checkpoint."
        )
    # Same call as _forward_with_hidden_states_curriculum (no clamp).
    lat = model.process_hidden_states(h.to(dev).unsqueeze(0)).squeeze(0)
    if mix_ratio >= 1.0:
        return lat
    # The repo's curriculum (custom_model.adaptive_mix_with_balanced_distribution): the first r*L latent
    # rows, then this problem's plan tokens from r*P onward. Training samples r from 0.1..0.9 only.
    ids = tok(plan, add_special_tokens=False).input_ids
    plan_emb = emb(torch.tensor(ids, device=dev)).to(lat.dtype)
    return torch.cat([lat[: int(round(lat.shape[0] * mix_ratio))], plan_emb[int(round(len(ids) * mix_ratio)):]])


@torch.no_grad()
def generate_batch(model, tok, seqs, max_new_tokens, bad_words_ids=None):
    """Left-pad a batch of [L_i, d] embedding sequences and decode greedily."""
    dev = model.get_input_embeddings().weight.device
    width = max(s.shape[0] for s in seqs)
    d = seqs[0].shape[1]
    embeds = torch.zeros(len(seqs), width, d, dtype=torch.bfloat16, device=dev)
    mask = torch.zeros(len(seqs), width, dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        embeds[i, width - s.shape[0]:] = s.to(torch.bfloat16)
        mask[i, width - s.shape[0]:] = 1

    stop = [i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if isinstance(i, int)]
    out = model.base_model.generate(
        inputs_embeds=embeds, attention_mask=mask, max_new_tokens=max_new_tokens,
        do_sample=False, eos_token_id=stop, pad_token_id=tok.pad_token_id, bad_words_ids=bad_words_ids,
    )
    return tok.batch_decode(out, skip_special_tokens=True)


def summarize(out_dir, modes):
    results = {}
    for mode in modes:
        path = out_dir / f"{mode}.jsonl"
        if path.exists():
            results[mode] = {r["task_id"]: r for r in map(json.loads, path.read_text().splitlines())}

    summary = {}
    for mode, rows in results.items():
        by_level = defaultdict(list)
        for r in rows.values():
            by_level[r["level"]].append(r["correct"])
        summary[mode] = {
            "n": len(rows),
            "accuracy": float(np.mean([r["correct"] for r in rows.values()])) if rows else None,
            "by_level": {k: {"n": len(v), "accuracy": float(np.mean(v))} for k, v in sorted(by_level.items())},
        }

    if "latent" in results and "text" in results:
        shared = results["latent"].keys() & results["text"].keys()
        cells = defaultdict(int)
        for tid in shared:
            lat, txt = results["latent"][tid]["correct"], results["text"][tid]["correct"]
            cells[("both" if lat and txt else "latent_only" if lat else "text_only" if txt else "neither")] += 1
        n = len(shared)
        summary["oracle_gate"] = {
            "n": n,
            **cells,
            "oracle_accuracy": (cells["both"] + cells["latent_only"] + cells["text_only"]) / n if n else None,
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def run_eval(args):
    from eval.math.math_evaluator import AnswerExtractor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, max_len = load_actor(args.ckpt, device)
    ds = load_hidden_dataset(args.hidden_data)
    meta = read_meta(ds)
    solutions = load_math_solutions("test")

    order = [i for i in range(len(meta)) if meta[i]["task"] in solutions]
    random.Random(0).shuffle(order)  # the collector concatenates subjects in order; mix them
    if args.limit:
        order = order[: args.limit]
    partner = {idx: order[(k + 1) % len(order)] for k, idx in enumerate(order)}
    print(f"Evaluating {len(order)} problems, modes={args.modes}, prepended_length={max_len}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bop = model.get_input_embeddings()(torch.tensor([tok.convert_tokens_to_ids("<bop>")], device=device))
    eop = model.get_input_embeddings()(torch.tensor([tok.convert_tokens_to_ids("<eop>")], device=device))

    # Diagnostic only: forbid listed words during generation (e.g. the junk tokens the actor emits with latents).
    bad = [tok(w, add_special_tokens=False).input_ids for w in args.ban_words] or None
    for mode in args.modes:
        path = out_dir / f"{mode}.jsonl"
        done = {json.loads(l)["task_id"] for l in path.read_text().splitlines()} if path.exists() else set()
        todo = [i for i in order if meta[i]["task_id"] not in done]
        print(f"[{mode}] {len(done)} done, {len(todo)} to go")

        with path.open("a") as f:
            for start in range(0, len(todo), args.batch_size):
                batch = todo[start:start + args.batch_size]
                seqs = []
                for idx in batch:
                    m = meta[idx]
                    before, after = prompt_halves(tok, args.template_model, m["task"])
                    emb = model.get_input_embeddings()
                    msg = message(model, tok, mode, ds, idx, partner[idx], m.get("plan", ""), max_len, args.mix_ratio)
                    seqs.append(torch.cat([
                        emb(torch.tensor(before, device=device)), bop, msg, eop,
                        emb(torch.tensor(after, device=device)),
                    ]))
                texts = generate_batch(model, tok, seqs, args.max_new_tokens, bad)
                for idx, text in zip(batch, texts):
                    m = meta[idx]
                    ok, pred, gold = AnswerExtractor.evaluate_answer(text, solutions[m["task"]])
                    f.write(json.dumps({
                        "task_id": m["task_id"], "level": m.get("task_level"), "type": m.get("task_type"),
                        "mode": mode, "correct": bool(ok), "pred": pred, "gold": gold, "output": text,
                    }) + "\n")
                f.flush()
                print(f"[{mode}] {min(start + args.batch_size, len(todo))}/{len(todo)}")

    summarize(out_dir, args.modes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".", help="Interlat clone root (for core_training/ and eval/)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-train", help="collected hidden states -> training JSON with MATH solutions")
    b.add_argument("--hidden_data", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--split", default="train")
    b.add_argument("--limit", type=int, default=0, help="keep a random N rows (smoke tests)")

    e = sub.add_parser("eval", help="score a trained actor on collected test-split latents")
    e.add_argument("--ckpt", required=True, help="train.py output dir or a checkpoint-N dir")
    e.add_argument("--hidden_data", required=True, help="collect_data.py math --mode test output")
    e.add_argument("--template_model", required=True,
                   help="the --model_name_or_path used in training, e.g. Qwen/Qwen2.5-0.5B (picks the chat template)")
    e.add_argument("--out", required=True)
    e.add_argument("--modes", nargs="+", default=["latent", "text"], choices=MODES)
    e.add_argument("--limit", type=int, default=0, help="evaluate a random N problems (0 = all)")
    e.add_argument("--batch_size", type=int, default=8)
    e.add_argument("--max_new_tokens", type=int, default=1024)
    e.add_argument("--ban_words", nargs="*", default=[],
                   help='diagnostic: words the actor may not generate, e.g. --ban_words " Iranian" "system"')
    e.add_argument("--mix_ratio", type=float, default=1.0,
                   help="latent/crosstask only: keep the first r of the latent rows, then the plan tail as text "
                        "(the training curriculum mix). 1.0 = pure latents")

    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    build_train(args) if args.cmd == "build-train" else run_eval(args)


if __name__ == "__main__":
    main()
