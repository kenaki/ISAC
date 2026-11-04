"""Run B patch: make core_training/hidden_model/custom_model.py follow the paper's §3.2.

Apply on top of patch A. Edits:
  1. Curriculum: r in {0.0, 0.1, ..., 1.0}; mixed message = plan tokens [:k] + latents [k:] with
     k = round((1 - latent_fraction) * L), plan tokens aligned to the latent length L.
     (Code had latents first, then the plan tail, and r in 0.1..0.9 only.)
  2. Loss weights: lambda_sep in [0.1, 1.0], lambda_align in [0.1, 0.2]  (code: [0.01, 0.5], [0.01, 0.05]).
  3. Positive and negative passes share the same mix ratios (code: the negative pass reused the
     previous step's ratios because ratio_list was reset between the two passes).
  4. L_sep is skipped for pure-text samples (latent fraction 0): both passes are identical there.

    python patch_b_paper.py            # apply (idempotent)
    python patch_b_paper.py --check    # only verify the anchors exist
"""

import sys
from pathlib import Path

PATH = Path("core_training/hidden_model/custom_model.py")

OLD_MIX_START = "    def adaptive_mix_with_balanced_distribution(self, hidden_state, plan_embeds, mix_ratio):\n"
OLD_MIX_END = "        return result\n\n    def process_hidden_states_list"

NEW_MIX = '''    def adaptive_mix_with_balanced_distribution(self, hidden_state, plan_embeds, mix_ratio):
        """Paper §3.2 curriculum (patch B). mix_ratio = fraction of the message kept as latents.

        H(r) = [e_1 .. e_k, h_{k+1} .. h_L] with k = round((1 - mix_ratio) * L): plan token
        embeddings first, the sender's latents last (next to <eop>). Plan tokens are aligned to the
        latent length L, since latent row i is the hidden state at plan token i.
        """
        hidden_len = hidden_state.size(0)
        plan_embeds = plan_embeds[:hidden_len]
        if mix_ratio >= 1.0:
            return hidden_state
        k = int(round(hidden_len * (1.0 - mix_ratio)))
        k = min(k, plan_embeds.size(0))
        if mix_ratio <= 0.0:
            return plan_embeds
        return torch.cat([plan_embeds[:k], hidden_state[k:]], dim=0)

    def process_hidden_states_list'''

EDITS = [
    (
        "        self.plan_similarity_weight = 0.01 + plan_normalized * 0.04\n",
        "        self.plan_similarity_weight = 0.1 + plan_normalized * 0.1  # paper: [0.1, 0.2] (patch B)\n",
    ),
    (
        "        self.random_contrast_weight = 0.01 + contrast_normalized * 0.49\n",
        "        self.random_contrast_weight = 0.1 + contrast_normalized * 0.9  # paper: [0.1, 1.0] (patch B)\n",
    ),
    (
        "                random_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]\n",
        "                random_list = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # paper (patch B)\n",
    ),
    # 3. same ratios for both passes: reset before the negative pass, not between the passes
    (
        "        with torch.no_grad():\n"
        "            random_outputs, attention_mask_r, labels_r = self._forward_with_hidden_states_curriculum(\n",
        "        self.ratio_list = []  # patch B: both passes draw the same mix ratios\n"
        "        with torch.no_grad():\n"
        "            random_outputs, attention_mask_r, labels_r = self._forward_with_hidden_states_curriculum(\n",
    ),
    (
        "        self.ratio_list = []\n        normal_outputs, attention_mask_n, labels_n = self._forward_with_hidden_states_curriculum(\n",
        "        # patch B: reuse the ratios drawn in the negative pass (no reset here)\n"
        "        normal_outputs, attention_mask_n, labels_n = self._forward_with_hidden_states_curriculum(\n",
    ),
    # 4. no separation loss for pure-text samples
    (
        "        for i in range(B):\n            s = self._first_supervised_pos(labels_n[i], attention_mask_n[i])\n",
        "        for i in range(B):\n"
        "            if i < len(self.ratio_list) and self.ratio_list[i] <= 0.0:\n"
        "                continue  # patch B: pure-text message, both passes identical\n"
        "            s = self._first_supervised_pos(labels_n[i], attention_mask_n[i])\n",
    ),
]


def main():
    check = "--check" in sys.argv
    src = PATH.read_text()
    applied, missing = 0, []

    if "Paper §3.2 curriculum (patch B)" in src:
        applied += 1
    elif OLD_MIX_START in src and OLD_MIX_END in src:
        if not check:
            a = src.index(OLD_MIX_START)
            b = src.index(OLD_MIX_END, a) + len(OLD_MIX_END)
            src = src[:a] + NEW_MIX + src[b:]
        applied += 1
    else:
        missing.append("adaptive_mix_with_balanced_distribution block")

    for old, new in EDITS:
        if new in src:
            applied += 1
        elif old in src:
            if not check:
                src = src.replace(old, new, 1)
            applied += 1
        else:
            missing.append(old.splitlines()[0].strip())
    if missing:
        sys.exit(f"anchors not found in {PATH}: {missing}")
    if not check:
        PATH.write_text(src)
    print(f"patch B: {applied}/{len(EDITS) + 1} edits {'present/ready' if check else 'applied'} in {PATH}")

    if not check:
        selftest()


def selftest():
    """The mix function on toy tensors: r=0 -> tokens, r=1 -> latents, r=0.5 -> tokens then latents."""
    import torch
    import importlib
    sys.path.insert(0, ".")
    mod = importlib.import_module("core_training.hidden_model.custom_model")
    cls = mod.ModelWithInsertedHiddenState
    h = torch.arange(10.0).unsqueeze(1).repeat(1, 2)        # latents: rows 0..9
    e = -torch.arange(12.0).unsqueeze(1).repeat(1, 2)       # plan tokens: rows 0..-11 (longer than L)
    mix = cls.adaptive_mix_with_balanced_distribution
    assert torch.equal(mix(None, h, e, 1.0), h)
    assert torch.equal(mix(None, h, e, 0.0), e[:10])
    r = mix(None, h, e, 0.6)                                  # k = 4 tokens, then latents 4..9
    assert r.shape[0] == 10 and torch.equal(r[:4], e[:4]) and torch.equal(r[4:], h[4:]), r
    print("patch B self-test passed: tokens first, latents last, aligned to L")


if __name__ == "__main__":
    main()
