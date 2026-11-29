"""LatCom compressor: a copy of the backbone (no LM head) that reads the question and the senders'
latent trajectories and fills K learned slot vectors in one pass.

Input sequence per row (paper Eq. 3, slots appended; left padding so the slots end every row):
    [pad, E_C(q), rho_1, Z_1, delta, ..., rho_N, Z_N, slot_1 .. slot_K]
Z_n is the sender's m latent steps, or with `sender_ids` its prompt embeddings followed by those steps.
Output M[B, K, d] = last hidden state at the K slot positions -> read-out.
Read-outs (`readout`). Only `raw` is the paper; the other three are ours and off by default:
  raw      (default, the paper) the last hidden state itself, no alignment and no rescale: Eq. 4 is
           M = C(U, B), Eq. 5 prepends M to the receiver prompt, Figure 2 puts the alignment at the senders
           only, and the compressor is the backbone "with the language modeling head removed". The slots keep
           the hidden-state scale (norm about 135 on Qwen3-4B-Base against 1.13 for a token embedding).
  realign  x W, rescaled to the mean input-embedding norm: the frozen receiver's W and target norm, as
           LatentMAS does for its latent steps.
  mix      the expected input embedding under the next-token distribution the slot's hidden state gives
           through the frozen LM head: softmax(h E_out^T / mix_tau) E_in. A slot is then a soft token.
  linear   a fixed affine map fitted on the frozen model's own hidden states, (h - mu_h) A + mu_y: a ridge
           regression from the last hidden state to the expected input embedding (`readout_map`, a file
           with mu_h [d], mu_y [d], A [d, d]). Like realign it is linear in h; unlike realign it maps a
           hidden state that predicts a token close to that token's input embedding.

Training (`lora`, `train_embedding`). The paper updates the whole compressor: `lora=None` (default) makes the
backbone trainable in fp32, including its input embedding E_C when `train_embedding` is true. `lora={...}` is
ours (a cheaper adapter; the final norm, which sets the slot scale under `raw`, is then frozen).

Precision: frozen weights bf16, every trainable tensor fp32, backbone forward under bf16 autocast,
realignment in fp32.
"""
import torch
from torch import nn
from transformers import AutoConfig, AutoModel

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_DEFAULTS = dict(r=64, lora_alpha=128, lora_dropout=0.05, target_modules=LORA_TARGETS)  # Decision 13
READOUTS = ("realign", "mix", "linear", "raw")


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
    def __init__(self, model_name, K=64, max_senders=8, lora=None, realign=None, device="cuda",
                 readout="raw", mix_tau=1.0, readout_map=None, train_embedding=True):
        """lora: None for a fully trainable fp32 backbone (the paper), or a dict of LoraConfig overrides
        ({} for LORA_DEFAULTS). train_embedding: with lora=None, whether the input embedding E_C is trained
        too (the paper freezes no part of the compressor). realign: (W, target_norm), a CausalLM to build them from, or None
        (only for tied-embedding models: W is built from this backbone's embedding before training).
        readout: see the module docstring; "mix" takes the LM head and input embedding from the CausalLM
        passed as `realign`, or from this backbone's embedding when the model ties them; "linear" needs
        readout_map, a path or a dict with mu_h, mu_y, A."""
        super().__init__()
        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")
        self.K, self.readout, self.mix_tau = K, readout, float(mix_tau)
        backbone = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
        emb = backbone.get_input_embeddings().weight.detach().float()
        tied = AutoConfig.from_pretrained(model_name).tie_word_embeddings

        self._vocab = None  # (E_out, E_in) of the frozen receiver for readout "mix"; a tuple, so not registered
        if readout == "mix":
            if isinstance(realign, nn.Module):
                self._vocab = (realign.get_output_embeddings().weight.detach(),
                               realign.get_input_embeddings().weight.detach())
            elif not tied:
                raise ValueError("readout 'mix' on an untied model: pass the receiver's CausalLM as realign")
        if readout == "linear":
            if readout_map is None:
                raise ValueError("readout 'linear' needs readout_map (mu_h, mu_y, A)")
            m = readout_map if isinstance(readout_map, dict) else torch.load(str(readout_map), map_location="cpu")
            if tuple(m["A"].shape) != (emb.shape[1], emb.shape[1]):
                raise ValueError(f"readout_map A is {tuple(m['A'].shape)}, the model needs {(emb.shape[1],) * 2}")
            for k in ("A", "mu_h", "mu_y"):
                self.register_buffer(f"lin_{k}", m[k].float().to(device), persistent=False)
        if realign is None:
            if not tied:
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
            backbone.float()  # the paper: whole backbone trainable, fp32 master weights
        backbone.get_input_embeddings().weight.requires_grad_(bool(train_embedding) and lora is None)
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

    @torch.no_grad()
    def embed_ids(self, ids):
        """Frozen input embeddings of a 1-D id tensor, fp32 [L, d]."""
        return self.embed(ids.to(self.slots.device)).float()

    def forward(self, question_ids, question_mask, Z, sender_mask=None, sender_ids=None):
        """question_ids/mask [B, Lq] (any padding side); Z [B, N, m, d] at input-embedding scale;
        sender_mask [B, N] bool (False = sender absent, omitted from the row). sender_ids: None, or per
        row a list of N 1-D id tensors (each sender's prompt tokens); their frozen input embeddings are
        then placed before that sender's latent steps, i.e. Z_n becomes LatentMAS's hidden-state relay
        [E(prompt), z_1..z_m] (`relay: prompt+latent`). Returns M [B, K, d] fp32."""
        B, N, m, d = Z.shape
        if sender_mask is None:
            sender_mask = torch.ones(B, N, dtype=torch.bool, device=Z.device)
        with torch.set_grad_enabled(self.embed.weight.requires_grad and torch.is_grad_enabled()):
            q_emb = self.embed(question_ids).float()
        rows = []
        for b in range(B):
            parts = [q_emb[b][question_mask[b].bool()]]
            for j, n in enumerate(sender_mask[b].nonzero().flatten().tolist()):
                if j:
                    parts.append(self.sep)
                parts.append(self.sender_marks[n:n + 1])
                if sender_ids is not None:
                    parts.append(self.embed_ids(sender_ids[b][n]))
                parts.append(Z[b, n].float())
            parts.append(self.slots)
            rows.append(torch.cat(parts))
        L = max(len(r) for r in rows)
        x = torch.stack([nn.functional.pad(r, (0, 0, L - len(r), 0)) for r in rows])
        mask = torch.stack([torch.arange(L, device=x.device) >= L - len(r) for r in rows]).long()
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.backbone(inputs_embeds=x.to(self.embed.weight.dtype), attention_mask=mask,
                              position_ids=pos).last_hidden_state
        return self.read_out(h[:, -self.K:])

    def read_out(self, h):
        """Last hidden states at the slots [B, K, d] -> M [B, K, d] fp32. "raw" (the paper) returns them
        unchanged; the other read-outs map them to input-embedding scale."""
        if self.readout == "raw":
            return h.float()
        if self.readout == "realign":
            return self.realign(h)
        if self.readout == "linear":
            return (h.float() - self.lin_mu_h) @ self.lin_A + self.lin_mu_y
        w_out, w_in = self._vocab or (self.embed.weight, self.embed.weight)
        with torch.autocast("cuda", dtype=torch.bfloat16):  # logits as the LM head computes them
            logits = h.to(w_out.dtype) @ w_out.T
        p = torch.softmax(logits.float() / self.mix_tau, -1)
        return (p.to(w_in.dtype) @ w_in).float()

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
