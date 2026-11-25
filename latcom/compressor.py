"""LatCom compressor: a copy of the backbone (no LM head) that reads the question and the senders'
latent trajectories and fills K learned slot vectors in one pass.

Input sequence per row (paper Eq. 3, slots appended; left padding so the slots end every row):
    [pad, E_C(q), rho_1, Z_1, delta, ..., rho_N, Z_N, slot_1 .. slot_K]
Output M[B, K, d] = last hidden state at the K slot positions -> realign (the frozen receiver's W and
target norm, as LatentMAS does for its latent steps) -> vectors at input-embedding scale.

Precision: frozen weights bf16, every trainable tensor fp32, backbone forward under bf16 autocast,
realignment in fp32.
"""
import torch
from torch import nn
from transformers import AutoConfig, AutoModel

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_DEFAULTS = dict(r=64, lora_alpha=128, lora_dropout=0.05, target_modules=LORA_TARGETS)  # Decision 13


@torch.no_grad()
def realign_matrix(w_in, w_out):
    """LatentMAS models.py:158 `_build_latent_realign_matrix`: W = solve(Wo^T Wo + 1e-5 I, Wo^T Wi),
    target norm = mean row norm of the input embedding. Returns fp32 (W [d, d], target_norm scalar)."""
    w_in, w_out = w_in.float(), w_out.float()
    gram = w_out.T @ w_out + 1e-5 * torch.eye(w_out.shape[1], device=w_out.device)
    return torch.linalg.solve(gram, w_out.T @ w_in), w_in.norm(dim=1).mean()


def realign_from_lm(model):
    """(W, target_norm) from a CausalLM (e.g. the frozen receiver's model)."""
    return realign_matrix(model.get_input_embeddings().weight, model.get_output_embeddings().weight)


def _no_torchao():
    """The container has torchao 0.13; peft 0.21 raises ImportError on torchao < 0.16 when it checks
    whether a Linear is a torchao-quantised one (we never quantise). Make that check say 'absent'."""
    import peft.import_utils
    import peft.tuners.lora.torchao as lora_torchao
    import peft.utils.quantization_utils as qu
    for m in (peft.import_utils, lora_torchao, qu):
        m.is_torchao_available = lambda: False


class Compressor(nn.Module):
    def __init__(self, model_name, K=64, max_senders=8, lora=None, realign=None, device="cuda"):
        """lora: dict of LoraConfig overrides (use {} for Decision 13's values) or None for a fully
        trainable fp32 backbone. realign: (W, target_norm), a CausalLM to build them from, or None
        (only for tied-embedding models: W is built from this backbone's embedding before training)."""
        super().__init__()
        self.K = K
        backbone = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
        emb = backbone.get_input_embeddings().weight.detach().float()

        if realign is None:
            if not AutoConfig.from_pretrained(model_name).tie_word_embeddings:
                raise ValueError("untied model: pass realign=(W, norm) or the receiver's CausalLM")
            realign = realign_matrix(emb, emb)
        elif isinstance(realign, nn.Module):
            realign = realign_from_lm(realign)
        W, norm = realign
        self.register_buffer("W", W.float().to(device), persistent=False)
        self.register_buffer("target_norm", torch.as_tensor(norm, dtype=torch.float32, device=device),
                             persistent=False)

        if lora is not None:
            from peft import LoraConfig, get_peft_model
            _no_torchao()
            backbone = get_peft_model(backbone, LoraConfig(**{**LORA_DEFAULTS, **lora}))  # base frozen
        else:
            backbone.float()  # cloud path: whole backbone trainable in fp32
        backbone.get_input_embeddings().weight.requires_grad_(False)  # E_C stays frozen in both paths
        for p in backbone.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        self.backbone = backbone

        d = emb.shape[1]
        mean, scale = emb.mean(0), 0.02 * emb.norm(dim=1).mean()

        def init(*shape):  # mean input embedding + noise whose norm is about 0.02 x mean embedding norm
            return nn.Parameter(mean + torch.randn(*shape, d, device=device) * scale / d ** 0.5)
        self.slots = init(K)
        self.sender_marks = init(max_senders)
        self.sep = init(1)  # [1, d]

    @property
    def embed(self):
        return self.backbone.get_input_embeddings()

    def forward(self, question_ids, question_mask, Z, sender_mask=None):
        """question_ids/mask [B, Lq] (any padding side); Z [B, N, m, d] at input-embedding scale;
        sender_mask [B, N] bool (False = sender absent, omitted from the row). Returns M [B, K, d] fp32."""
        B, N, m, d = Z.shape
        if sender_mask is None:
            sender_mask = torch.ones(B, N, dtype=torch.bool, device=Z.device)
        with torch.no_grad():
            q_emb = self.embed(question_ids).float()
        rows = []
        for b in range(B):
            parts = [q_emb[b][question_mask[b].bool()]]
            for j, n in enumerate(sender_mask[b].nonzero().flatten().tolist()):
                if j:
                    parts.append(self.sep)
                parts += [self.sender_marks[n:n + 1], Z[b, n].float()]
            parts.append(self.slots)
            rows.append(torch.cat(parts))
        L = max(len(r) for r in rows)
        x = torch.stack([nn.functional.pad(r, (0, 0, L - len(r), 0)) for r in rows])
        mask = torch.stack([torch.arange(L, device=x.device) >= L - len(r) for r in rows]).long()
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.backbone(inputs_embeds=x.to(self.embed.weight.dtype), attention_mask=mask,
                              position_ids=pos).last_hidden_state
        return self.realign(h[:, -self.K:].float())

    def realign(self, h):
        a = h.float() @ self.W
        return a * (self.target_norm / a.norm(dim=-1, keepdim=True).clamp_min(1e-6))

    # -- checkpoints: only the trainable tensors (LoRA + slots, sender_marks, sep; whole backbone if lora=None)
    def trainable_state(self):
        return {n: p.detach().contiguous().cpu() for n, p in self.named_parameters() if p.requires_grad}

    def save_trainable(self, path):
        from safetensors.torch import save_file
        save_file(self.trainable_state(), str(path))

    def load_trainable(self, path):
        from safetensors.torch import load_file
        sd = load_file(str(path))
        expected = {n for n, p in self.named_parameters() if p.requires_grad}
        if set(sd) != expected:
            raise KeyError(f"checkpoint keys differ: missing {sorted(expected - set(sd))[:5]}, "
                           f"unexpected {sorted(set(sd) - expected)[:5]}")
        params = dict(self.named_parameters())
        with torch.no_grad():
            for n, t in sd.items():
                params[n].copy_(t)
