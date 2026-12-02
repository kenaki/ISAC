"""Review check B (temporary): batch-dependent GPU memory of the real forward + backward (latent and text
actor) on the 2-layer stand-in model, for batches of chosen real games. Run from interlat/."""
import copy
import json
import os
import sys

sys.path.insert(0, "core_training")
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from data_processor import DataCollatorForSupervisedDataset, SupervisedDataset  # noqa: E402
from hidden_model.custom_model import ModelWithInsertedHiddenState  # noqa: E402

MODEL, D = "runs/_tiny/qwen3-2560-2layer", "data/alfworld/train/full"
R = {r["id"]: r for r in json.load(open("logs/alfworld/_smoke/review_A_data_nogoal.json"))["rows"]}
rows = sorted(R.values(), key=lambda r: -(1.8 * r["total"] + 3.9 * r["n_sup"]))
longest = [r["id"] for r in rows[:4]]
med = sorted(R.values(), key=lambda r: abs(r["used"] - 1034) + abs(r["n_sup"] - 344))
median = [r["id"] for r in med[:4]]
ids = longest + median
print("longest:", [(i, R[i]["used"], R[i]["slot"], R[i]["n_sup"]) for i in longest])
print("median :", [(i, R[i]["used"], R[i]["slot"], R[i]["n_sup"]) for i in median], flush=True)

t = pq.read_table(f"{D}/hidden/data.parquet", filters=[("task_id", "in", ids)])
H = {}
for r in t.to_pylist():
    H[r["task_id"]] = (torch.from_numpy(np.array(r["hidden_state"], dtype=np.float32)).to(torch.bfloat16), r["plan"])
del t
games = {g["id"]: g for g in json.load(open(f"{D}/data_nogoal.json")) if g["id"] in ids}

tok = transformers.AutoTokenizer.from_pretrained(MODEL, model_max_length=2880, padding_side="right", use_fast=False)
tok.unk_token = tok.pad_token
tok.add_special_tokens({"additional_special_tokens": ["<FIRST_HUMAN_END>", "<bop>", "<eop>"]})
cfg = transformers.AutoConfig.from_pretrained(MODEL)
cfg.use_cache = False
base = transformers.AutoModelForCausalLM.from_pretrained(MODEL, config=cfg, attn_implementation="sdpa", torch_dtype=torch.bfloat16)
model = ModelWithInsertedHiddenState(base, 1024, base.config.hidden_size, prepended_learnable=False,
                                     plan_similarity_weight=1.0, random_contrast_weight=2.0,
                                     prepended_input_dim=base.config.hidden_size, mix_order="paper")
model.resize_token_embeddings(len(tok))
model = model.to("cuda").to(torch.bfloat16)
model.tokenizer = tok
model.gradient_checkpointing_enable()
model.train()


def batch_of(game_ids, trim):
    items = copy.deepcopy([games[i] for i in game_ids])
    for item in items:  # the merge of make_supervised_data_module
        c = item["conversations"]
        c[0] = {"from": "human", "value": c[0]["value"] + "\n" + c[2]["value"] + "\n"
                + "Now, you are given a step-by-step plan to complete this task as follow: "}
        item["hidden_state"], item["plan"] = H[item["id"]][0][:1024], H[item["id"]][1]
        del c[1:3]
    ds = SupervisedDataset(items, tokenizer=tok, model_path="Qwen/Qwen3-4B-Base")
    os.environ["ISAC_TRIM_PAD"] = "1" if trim else "0"
    b = DataCollatorForSupervisedDataset(tokenizer=tok)([ds[i] for i in range(len(ds))])
    return {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in b.items()}


def measure(name, game_ids, trim=True, mode="none"):
    model.baseline_mode = mode
    b = batch_of(game_ids, trim)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**b)
    L = out.logits.shape[1]
    fwd = torch.cuda.max_memory_allocated() - base_mem
    out.loss.backward()
    peak = torch.cuda.max_memory_allocated() - base_mem
    model.zero_grad(set_to_none=True)
    sup = sum(R[i]["n_sup"] for i in game_ids)
    del out, b
    rec = {"name": name, "arm": "latent" if mode == "none" else "text", "B": len(game_ids), "L": L, "n_sup": sup,
           "fwd_GiB": round(fwd / 2**30, 2), "peak_GiB": round(peak / 2**30, 2)}
    print(json.dumps(rec), flush=True)
    return rec


lo, me = longest, median
out = []
for mode in ("none", "cot"):
    out.append(measure("4 median (cut to the longest of them)", me, True, mode))
    out.append(measure("4 median padded to 2,880", me, False, mode))
    out.append(measure("1 longest + 3 median", lo[:1] + me[:3], True, mode))
    out.append(measure("2 longest + 2 median", lo[:2] + me[:2], True, mode))
    out.append(measure("3 longest + 1 median", lo[:3] + me[:1], True, mode))
    out.append(measure("4 longest", lo, True, mode))
    out.append(measure("2 median", me[:2], True, mode))
    out.append(measure("1 longest + 1 median", lo[:1] + me[:1], True, mode))
    out.append(measure("2 longest", lo[:2], True, mode))
    out.append(measure("1 longest", lo[:1], True, mode))
json.dump(out, open("logs/alfworld/_smoke/review_mem.json", "w"))
for arm in ("latent", "text"):
    X = np.array([[1, r["B"] * r["L"], r["n_sup"]] for r in out if r["arm"] == arm], dtype=float)
    y = np.array([r["peak_GiB"] for r in out if r["arm"] == arm])
    coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    print(f"FIT {arm}: peak GiB = {coef[0]:.2f} + {coef[1] * 1024:.3f} MiB x (games x length) + {coef[2] * 1024:.3f} MiB x supervised tokens; "
          f"largest error {np.abs(pred - y).max():.2f} GiB")
