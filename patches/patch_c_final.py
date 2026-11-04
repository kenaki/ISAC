"""Patch C: the final-run objective, on top of patch A and the fixed patch B. Spec: docs/patch-c-spec.md.

Edits to core_training/hidden_model/custom_model.py:
  C1. L_align in the paper's form: KL(p_theta(.|H) || p_plan) per supervised position (the code had the
      reverse direction) and 1 - cos of the centred logit vectors per position (the code took the cosine of
      the probability vectors flattened across positions). Two static helpers, _align_kl and _align_cos.
  C2. lambda_align fixed at 1.0 (paper: annealed in [0.1, 0.2]). The lambda_sep rule is untouched.
  C3. CE margin on the mismatched pass: MARGIN_WEIGHT * max(0, MARGIN_M - (CE_mis - CE_match)), with the
      negative pass run under contextlib.nullcontext() instead of torch.no_grad() so the term has a
      gradient through it. The JS term still detaches the mismatched logits.
  C0. Per-term logging: the forward records ce_match, ce_mis, gap, align, sep, margin and the two weights
      per micro-batch; LossTermsCallback (core_training/callbacks.py, registered in train.py) averages
      them at every log and every eval into <output_dir>/loss_terms.csv.

    python patch_c_final.py             # apply (idempotent) and run the self-test
    python patch_c_final.py --check     # only verify the anchors exist (or the edits are present)
    python patch_c_final.py --selftest  # only run the self-test against the applied file

Run from the Interlat root. Every `new` string carries a "patch C" marker and is never a substring of its
`old` (that is how patch B's edit 5 became a silent no-op); the asserts below enforce it at import time.
"""

import math
import sys
from pathlib import Path

MODEL = Path("core_training/hidden_model/custom_model.py")
CALLBACKS = Path("core_training/callbacks.py")
TRAIN = Path("core_training/train.py")

# ----------------------------------------------------------------------------------------------------------
# C1. calculate_plan_similarity_loss, replaced as a block (same mechanism as patch B's mix function).
# ----------------------------------------------------------------------------------------------------------
OLD_ALIGN_START = "    def calculate_plan_similarity_loss(\n"
OLD_ALIGN_END = "        return final\n\n    def calculate_random_contrast_loss("
ALIGN_MARKER = "Paper §3.2 L_align (patch C)"

NEW_ALIGN = '''    @staticmethod
    def _align_kl(n_logits, p_logits):
        """patch C: KL(p_theta(.|H) || p_plan) per position, mean over positions. The paper's direction;
        the released code computed KL(p_plan || p_theta). p_logits is the detached teacher."""
        lq = F.log_softmax(n_logits.float(), dim=-1)
        lp = F.log_softmax(p_logits.detach().float(), dim=-1)
        return (lq.exp() * (lq - lp)).sum(dim=-1).mean()

    @staticmethod
    def _align_cos(n_logits, p_logits):
        """patch C: 1 - cos(z_theta, z_plan) per position, mean over positions, on centred logits (each
        logit vector minus its mean over the vocabulary). The released code took one cosine of the
        probability vectors flattened across all positions."""
        n = n_logits.float()
        p = p_logits.detach().float()
        n = n - n.mean(dim=-1, keepdim=True)
        p = p - p.mean(dim=-1, keepdim=True)
        return (1.0 - F.cosine_similarity(n, p, dim=-1)).mean()

    def calculate_plan_similarity_loss(
            self,
            normal_logits, plan_logits,
            attention_mask_n, attention_mask_p,
            labels_n, labels_p,
            margin_kl=0.7, margin_cos=0.3,
    ):
        """Paper §3.2 L_align (patch C): beta * KL(p_theta(.|H) || p_plan) + alpha * (1 - cos(z_theta, z_plan)),
        both per supervised position and averaged, beta = 0.7, alpha = 0.3 as in the released code (the
        paper leaves them unstated). The plan pass is the detached teacher."""
        losses = []
        B = normal_logits.size(0)

        for i in range(B):
            s_n = self._first_supervised_pos(labels_n[i], attention_mask_n[i])
            s_p = self._first_supervised_pos(labels_p[i], attention_mask_p[i])
            if s_n is None or s_p is None:
                continue

            max_len = min(normal_logits.size(1) - s_n,
                          plan_logits.size(1) - s_p)
            n_slice = normal_logits[i, s_n: s_n + max_len]
            p_slice = plan_logits[i, s_p: s_p + max_len].detach()

            joint = (attention_mask_n[i, s_n: s_n + max_len].bool() &
                     attention_mask_p[i, s_p: s_p + max_len].bool() &
                     labels_n[i, s_n: s_n + max_len].ne(IGNORE) &
                     labels_p[i, s_p: s_p + max_len].ne(IGNORE))
            if not joint.any():
                continue

            n_logits = n_slice[joint]
            p_logits = p_slice[joint]

            kl = self._align_kl(n_logits, p_logits)
            cos_loss = self._align_cos(n_logits, p_logits)

            cur_loss = margin_kl * kl + margin_cos * cos_loss
            losses.append(cur_loss)

        final = torch.stack(losses).mean() if losses else \\
            torch.tensor(0.0, device=normal_logits.device, requires_grad=True)

        return final

    def calculate_random_contrast_loss('''

# ----------------------------------------------------------------------------------------------------------
# C0 helper: the recording method, inserted before _first_supervised_pos.
# ----------------------------------------------------------------------------------------------------------
RECORD_ANCHOR = "    def _first_supervised_pos(self, labels, attn):\n"
RECORD_METHOD = '''    def _record_loss_terms(self, ce_match, ce_mis, align, sep, margin):
        """patch C: one dict of floats per micro-batch; LossTermsCallback averages and clears the buffers
        at every log (training) and every eval (the old printouts were the last eval batch only)."""
        if not hasattr(self, "_comp_buffer"):
            self._comp_buffer, self._eval_comp_buffer = [], []
        buf = self._comp_buffer if self.training else self._eval_comp_buffer
        buf.append({
            "ce_match": float(ce_match.detach()),
            "ce_mis": float(ce_mis.detach()),
            "gap": float((ce_mis - ce_match).detach()),
            "align": float(align.detach()),
            "sep": float(sep.detach()),
            "margin": float(margin.detach()),
            "plan_w": float(self.plan_similarity_weight),
            "random_w": float(self.random_contrast_weight),
        })

'''

MODEL_EDITS = [
    # C3a. contextlib for the negative pass
    (
        "import math\nimport random\n",
        "import math\nimport contextlib  # patch C\nimport random\n",
    ),
    # C3b. the margin constants
    (
        "IGNORE_TOKEN_ID = -100\nIGNORE = -100\n",
        "IGNORE_TOKEN_ID = -100\nIGNORE = -100\n"
        "MARGIN_M = 0.05  # patch C: CE margin on the mismatched pass, nats\n"
        "MARGIN_WEIGHT = 1.0  # patch C\n",
    ),
    # C2. lambda_align fixed
    (
        "        self.plan_similarity_weight = 0.1 + plan_normalized * 0.1  # paper: [0.1, 0.2] (patch B)\n",
        "        self.plan_similarity_weight = 1.0  # patch C: fixed (paper 0.1-0.2); the only live gradient at the JS saddle\n",
    ),
    # C3c. the negative pass keeps its graph
    (
        "        self.ratio_list = []  # patch B: both passes draw the same mix ratios\n"
        "        with torch.no_grad():\n",
        "        self.ratio_list = []  # patch B: both passes draw the same mix ratios\n"
        "        with contextlib.nullcontext():  # patch C: the negative pass keeps its graph (grad in training, none in eval)\n",
    ),
    # C3d + C0. the margin term in the total loss, and the per-term record
    (
        "            self.adjust_weights_dynamically(random_contrast_loss, plan_similarity_loss)\n"
        "\n"
        "            total_loss = normal_outputs.loss \\\n"
        "                         + self.plan_similarity_weight * plan_similarity_loss \\\n"
        "                         + self.random_contrast_weight * random_contrast_loss\n"
        "\n"
        "            self._current_loss = total_loss\n",
        "            self.adjust_weights_dynamically(random_contrast_loss, plan_similarity_loss)\n"
        "\n"
        "            # patch C: with gradient accumulation the Trainer (transformers >= 4.46) passes num_items_in_batch and\n"
        "            # the base model returns CE as token_sum / N_window instead of its own mean, i.e. this micro-batch's\n"
        "            # mean CE times scale = n_items / N_window (about 1/8 here). The regularizers are plain means, so in\n"
        "            # the released code and in every run before this one they were effectively weighted 1/scale times\n"
        "            # their nominal lambda. Scale them the same way so lambda means what it says, and undo the scale on\n"
        "            # the two CEs so the margin and the log are in nats.\n"
        "            num_items = kwargs.get(\"num_items_in_batch\", None)\n"
        "            if num_items is not None:\n"
        "                n_items = labels_n.ne(IGNORE).sum().to(normal_outputs.loss.dtype)\n"
        "                scale = n_items / torch.as_tensor(num_items, device=n_items.device, dtype=n_items.dtype)\n"
        "            else:\n"
        "                scale = torch.ones((), device=normal_outputs.loss.device, dtype=normal_outputs.loss.dtype)\n"
        "            ce_match = normal_outputs.loss / scale\n"
        "            ce_mis = random_outputs.loss / scale\n"
        "\n"
        "            # patch C: CE margin on the mismatched pass, max(0, m - (CE_mis - CE_match)). The negative pass keeps\n"
        "            # its graph, so at CE_mis == CE_match the gradient is dCE_match - dCE_mis: the shared path cancels and\n"
        "            # what is left flows through the latent rows only. Both passes supervise the same positions (same mix\n"
        "            # ratios, same message length); if they ever differ, skip the term for that batch and count it.\n"
        "            if labels_r is not None and labels_r.shape == labels_n.shape and torch.equal(labels_r, labels_n):\n"
        "                margin_loss = torch.clamp(MARGIN_M - (ce_mis - ce_match), min=0.0)\n"
        "            else:\n"
        "                margin_loss = torch.zeros((), device=normal_outputs.loss.device)\n"
        "                self._margin_skipped = getattr(self, \"_margin_skipped\", 0) + 1\n"
        "\n"
        "            total_loss = normal_outputs.loss \\\n"
        "                         + scale * (self.plan_similarity_weight * plan_similarity_loss\n"
        "                                    + self.random_contrast_weight * random_contrast_loss\n"
        "                                    + MARGIN_WEIGHT * margin_loss)  # patch C\n"
        "\n"
        "            self._record_loss_terms(ce_match, ce_mis, plan_similarity_loss, random_contrast_loss, margin_loss)  # patch C\n"
        "\n"
        "            self._current_loss = total_loss\n",
    ),
    # C0. the recording method
    (
        RECORD_ANCHOR,
        RECORD_METHOD + RECORD_ANCHOR,
    ),
]

# ----------------------------------------------------------------------------------------------------------
# C0. The callback (appended to callbacks.py) and its registration in train.py.
# ----------------------------------------------------------------------------------------------------------
CALLBACK_MARKER = "class LossTermsCallback("
NEW_CALLBACK = '''

class LossTermsCallback(TrainerCallback):
    """patch C: average the per-micro-batch loss terms the model records (_record_loss_terms) and append
    one row per log (phase=train) and per eval (phase=eval) to loss_terms.csv. `gap` = CE_mis - CE_match
    on the data just seen: the live monitor of the crosstask gap the gate check measures on held-out data."""
    KEYS = ["ce_match", "ce_mis", "gap", "align", "sep", "margin", "plan_w", "random_w"]
    HEADER = "step,phase,n," + ",".join(KEYS) + ",margin_skipped,peak_alloc_gb\\n"

    def __init__(self, log_path="loss_terms.csv"):
        self.log_path = log_path

    def _flush(self, model, state, phase, attr):
        buf = getattr(model, attr, None)
        if not buf:
            return
        means = {k: sum(d[k] for d in buf) / len(buf) for k in self.KEYS}
        skipped = getattr(model, "_margin_skipped", 0)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else float("nan")
        header_needed = not os.path.exists(self.log_path)
        with open(self.log_path, "a") as f:
            if header_needed:
                f.write(self.HEADER)
            f.write(f"{state.global_step},{phase},{len(buf)},"
                    + ",".join(f"{means[k]:.5f}" for k in self.KEYS) + f",{skipped},{peak:.1f}\\n")
        print(f"[loss terms] step {state.global_step} {phase} n={len(buf)} "
              + " ".join(f"{k}={means[k]:.4f}" for k in self.KEYS)
              + f" margin_skipped={skipped} peak_alloc_gb={peak:.1f}", flush=True)
        buf.clear()

    def on_log(self, args, state, control, model=None, **kwargs):
        if model is not None:
            self._flush(model, state, "train", "_comp_buffer")

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        if model is not None:
            self._flush(model, state, "eval", "_eval_comp_buffer")
'''

TRAIN_EDITS = [
    (
        "        LossRecorderCallback,\n    )\n    from .hidden_model.custom_model import ModelWithInsertedHiddenState\n",
        "        LossRecorderCallback,\n        LossTermsCallback,  # patch C\n    )\n"
        "    from .hidden_model.custom_model import ModelWithInsertedHiddenState\n",
    ),
    (
        "        LossRecorderCallback,\n    )\n    from hidden_model.custom_model import ModelWithInsertedHiddenState\n",
        "        LossRecorderCallback,\n        LossTermsCallback,  # patch C\n    )\n"
        "    from hidden_model.custom_model import ModelWithInsertedHiddenState\n",
    ),
    (
        "        callbacks=[\n            loss_recorder,\n",
        "        callbacks=[\n            loss_recorder,\n"
        "            LossTermsCallback(log_path=os.path.join(training_args.output_dir, \"loss_terms.csv\")),  # patch C\n",
    ),
]

for _old, _new in MODEL_EDITS + TRAIN_EDITS:
    assert "patch C" in _new, _new[:60]
    assert _new not in _old, "a `new` that is a substring of its `old` makes the edit a silent no-op: " + _new[:60]


def apply_edits(src, edits, check, missing, applied):
    for old, new in edits:
        if new in src:
            applied.append(new.strip().splitlines()[0][:60])
        elif old in src:
            if not check:
                src = src.replace(old, new, 1)
            applied.append(new.strip().splitlines()[0][:60])
        else:
            missing.append(old.strip().splitlines()[0][:70])
    return src


def main():
    check = "--check" in sys.argv
    if "--selftest" in sys.argv:
        selftest()
        return

    missing, applied = [], []

    # custom_model.py: the block replacement, then the line edits
    src = MODEL.read_text()
    if ALIGN_MARKER in src:
        applied.append("C1 calculate_plan_similarity_loss")
    elif OLD_ALIGN_START in src and OLD_ALIGN_END in src:
        if not check:
            a = src.index(OLD_ALIGN_START)
            b = src.index(OLD_ALIGN_END, a) + len(OLD_ALIGN_END)
            src = src[:a] + NEW_ALIGN + src[b:]
        applied.append("C1 calculate_plan_similarity_loss")
    else:
        missing.append("calculate_plan_similarity_loss block")
    src = apply_edits(src, MODEL_EDITS, check, missing, applied)
    if missing:
        sys.exit(f"patch C: anchors not found in {MODEL} (is patch B applied?): {missing}")
    if not check:
        MODEL.write_text(src)

    # callbacks.py: append the callback
    cb = CALLBACKS.read_text()
    if CALLBACK_MARKER not in cb and not check:
        CALLBACKS.write_text(cb.rstrip("\n") + "\n" + NEW_CALLBACK)
    applied.append("C0 LossTermsCallback")

    # train.py: import and register it
    tr = TRAIN.read_text()
    tr = apply_edits(tr, TRAIN_EDITS, check, missing, applied)
    if missing:
        sys.exit(f"patch C: anchors not found in {TRAIN}: {missing}")
    if not check:
        TRAIN.write_text(tr)

    print(f"patch C: {len(applied)} edits {'present/ready' if check else 'applied'}:")
    for a in applied:
        print("  -", a)

    if not check:
        selftest()


def selftest():
    """Toy-tensor checks of every edit, against the applied file. Expected values: docs/patch-c-spec.md."""
    import importlib
    import torch
    sys.path.insert(0, ".")
    mod = importlib.import_module("core_training.hidden_model.custom_model")
    cls = mod.ModelWithInsertedHiddenState
    for name in ("_align_kl", "_align_cos", "_record_loss_terms"):
        assert hasattr(cls, name), f"patch C not applied: {name} missing"
    t = torch.tensor
    close = lambda x, y, tol=1e-3: abs(float(x.detach() if torch.is_tensor(x) else x) - y) < tol

    # C1 helpers
    n0, p0 = t([[0.0, 0.0]]), t([[math.log(9.0), 0.0]])            # q = [.5 .5], p = [.9 .1]
    kl = cls._align_kl(n0, p0)
    assert close(kl, 0.5108), f"KL(q||p) should be 0.5108, got {float(kl):.4f}"
    assert not close(kl, 0.3681, 0.05), "that is the forward direction KL(p||q)"
    assert close(cls._align_kl(p0, p0), 0.0) and close(cls._align_cos(p0, p0), 0.0)
    n_g = t([[0.0, 0.0]], requires_grad=True)
    p_g = t([[math.log(9.0), 0.0]], requires_grad=True)
    cls._align_kl(n_g, p_g).backward()
    assert n_g.grad is not None and p_g.grad is None, "the plan pass must be a detached teacher"
    n_i = t([[math.log(9.0), 0.0]], requires_grad=True)
    cls._align_kl(n_i, p0).backward()
    assert n_i.grad.abs().max() < 1e-6, "zero gradient at p == q"
    a = t([[1.0, 2.0, 3.0]])
    assert close(cls._align_cos(a, t([[3.0, 2.0, 1.0]])), 2.0)
    assert close(cls._align_cos(a, t([[11.0, 12.0, 13.0]])), 0.0), "shift invariance"
    assert close(cls._align_cos(a, t([[2.0, 4.0, 6.0]])), 0.0), "scale invariance"
    assert close(cls._align_cos(t([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]), t([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])), 1.0), \
        "per-position mean of 2 and 0"

    # C1 whole function, through a stub self
    class Stub:
        _first_supervised_pos = cls._first_supervised_pos
        _align_kl = staticmethod(cls._align_kl)
        _align_cos = staticmethod(cls._align_cos)
        ratio_list = []
        training = True
        plan_similarity_weight = 0.0
        random_contrast_weight = 0.0
    stub = Stub()
    ones = t([[1]])
    loss = cls.calculate_plan_similarity_loss(stub, t([[[1.0, 0.0]]]), t([[[math.log(9.0), 0.0]]]),
                                              ones, ones, t([[0]]), t([[0]]))
    assert close(loss, 0.0799), f"0.7*0.1141 + 0.3*0 = 0.0799, got {float(loss):.4f}"
    loss2 = cls.calculate_plan_similarity_loss(
        stub, t([[[1.0, 0.0]], [[5.0, 5.0]]]), t([[[math.log(9.0), 0.0]], [[0.0, 0.0]]]),
        t([[1], [1]]), t([[1], [1]]), t([[0], [mod.IGNORE]]), t([[0], [mod.IGNORE]]))
    assert close(loss2, 0.0799), "a sample with no supervised position is skipped"

    # C2
    cls.adjust_weights_dynamically(stub, 0.69, 0.3)
    assert stub.plan_similarity_weight == 1.0 and close(stub.random_contrast_weight, 1.0)
    cls.adjust_weights_dynamically(stub, 0.345, 3.9)
    assert stub.plan_similarity_weight == 1.0 and close(stub.random_contrast_weight, 0.55)

    # C3 the margin expression and its gradients
    assert mod.MARGIN_M == 0.05 and mod.MARGIN_WEIGHT == 1.0
    for ce_r_val, expect, g in ((0.50, 0.05, 1.0), (0.60, 0.0, 0.0), (0.53, 0.02, 1.0)):
        ce_n = t(0.50, requires_grad=True)
        ce_r = t(ce_r_val, requires_grad=True)
        m = torch.clamp(mod.MARGIN_M - (ce_r - ce_n), min=0.0)
        assert close(m, expect)
        m.backward()
        assert close(ce_n.grad, g) and close(ce_r.grad, -g), (ce_r_val, ce_n.grad, ce_r.grad)
    src = MODEL.read_text()
    assert "with torch.no_grad():\n            random_outputs" not in src, "the negative pass is still under no_grad"
    assert "with contextlib.nullcontext():  # patch C" in src
    assert "r_slice = random_logits[i, s: s + max_len].detach()" in src, "the JS term must still detach the mismatched pass"
    assert "import contextlib" in src
    assert 'kwargs.get("num_items_in_batch", None)' in src and "+ scale * (self.plan_similarity_weight" in src, \
        "the regularizers must be scaled like the Trainer scales the CE (n_items / N_window)"
    assert "margin_loss = torch.clamp(MARGIN_M - (ce_mis - ce_match), min=0.0)" in src, "the margin must use unscaled CEs"

    # C0 the record and the callback
    cls._record_loss_terms(stub, t(0.5), t(0.53), t(0.2), t(0.69), t(0.02))
    assert len(stub._comp_buffer) == 1 and not stub._eval_comp_buffer
    assert close(stub._comp_buffer[0]["gap"], 0.03) and stub._comp_buffer[0]["plan_w"] == 1.0
    cb = importlib.import_module("core_training.callbacks")
    assert hasattr(cb, "LossTermsCallback")
    assert "LossTermsCallback(log_path=" in TRAIN.read_text() and "LossTermsCallback,  # patch C" in TRAIN.read_text()
    print("patch C self-test passed: paper-direction KL, per-position centred cosine, lambda_align 1.0, "
          "margin hinge and gradients, negative pass with graph, loss-term record and callback")


if __name__ == "__main__":
    main()
