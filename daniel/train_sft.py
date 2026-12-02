#!/usr/bin/env python3
"""Train one ordinary Llama SFT model: --role reasoning or --role actor."""

import argparse
import sys
from pathlib import Path
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from alfworld_baseline_common import read_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--role", choices=["reasoning", "actor"], required=True)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    records = read_records(args.data)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def encode(row):
        prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
        p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        t = tokenizer(row["target"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        ids = (p + t)[:args.max_length]
        labels = ([-100] * len(p) + t)[:args.max_length]
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}

    ds = Dataset.from_list(records).map(encode, remove_columns=Dataset.from_list(records).column_names)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="sdpa" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False
    model.resize_token_embeddings(len(tokenizer))

    class Collator:
        def __call__(self, features):
            n = max(len(x["input_ids"]) for x in features)
            pad = tokenizer.pad_token_id
            return {
                "input_ids": torch.tensor([x["input_ids"] + [pad] * (n-len(x["input_ids"])) for x in features]),
                "attention_mask": torch.tensor([x["attention_mask"] + [0] * (n-len(x["attention_mask"])) for x in features]),
                "labels": torch.tensor([x["labels"] + [-100] * (n-len(x["labels"])) for x in features]),
            }

    split = ds.train_test_split(test_size=min(0.05, max(1/len(ds), 0.01)), seed=args.seed) if len(ds) > 1 else {"train": ds, "test": ds}
    ta = TrainingArguments(
        output_dir=args.output, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, logging_steps=10, save_strategy="steps",
        save_steps=250, eval_strategy="steps", eval_steps=250, save_total_limit=2,
        bf16=torch.cuda.is_available(), report_to="none", remove_unused_columns=False,
        gradient_checkpointing=True, seed=args.seed,
    )
    trainer = Trainer(model=model, args=ta, train_dataset=split["train"], eval_dataset=split["test"],
                      tokenizer=tokenizer, data_collator=Collator())
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved {args.role} model to {args.output}")


if __name__ == "__main__":
    main()
