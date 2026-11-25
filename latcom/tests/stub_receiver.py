"""Minimal frozen receiver with the interface latcom/losses.py documents (chunk 3 builds the real one).
Row layout: [pad, prefix, prompt, target], left-padded; prompt is plain text, no chat template."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class StubReceiver:
    def __init__(self, model_name, device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()
        self.model.requires_grad_(False)
        self.device = device

    def _ids(self, text):
        return torch.tensor(self.tok(text, add_special_tokens=False).input_ids, device=self.device)

    def token_logprobs(self, prefix, questions, targets):
        emb = self.model.get_input_embeddings()
        rows, tgts = [], []
        for b, (q, t) in enumerate(zip(questions, targets)):
            p_ids, t_ids = self._ids(f"Question: {q}\nAnswer:"), self._ids(" " + t)
            parts = [] if prefix is None else [prefix[b].to(emb.weight.dtype)]
            rows.append(torch.cat(parts + [emb(torch.cat([p_ids, t_ids]))]))
            tgts.append(t_ids)
        L, T = max(len(r) for r in rows), max(len(t) for t in tgts)
        x = torch.stack([torch.nn.functional.pad(r, (0, 0, L - len(r), 0)) for r in rows])
        am = torch.stack([torch.arange(L, device=self.device) >= L - len(r) for r in rows]).long()
        pos = (am.cumsum(-1) - 1).clamp_min(0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.model.model(inputs_embeds=x, attention_mask=am, position_ids=pos).last_hidden_state
        # hidden state that predicts target token t of row b sits at L - len_b - 1 + t
        mask = torch.zeros(len(rows), T, dtype=torch.bool, device=self.device)
        ids = torch.zeros(len(rows), T, dtype=torch.long, device=self.device)
        at = torch.zeros(len(rows), T, dtype=torch.long, device=self.device)
        for b, t_ids in enumerate(tgts):
            n = len(t_ids)
            mask[b, :n], ids[b, :n] = True, t_ids
            at[b, :n] = torch.arange(L - n - 1, L - 1, device=self.device)
        hs = h.gather(1, at.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model.lm_head(hs)
        return torch.log_softmax(logits.float(), -1), mask, ids

    def loss(self, prefix, questions, targets):
        from latcom.losses import j_from_logprobs
        return j_from_logprobs(*self.token_logprobs(prefix, questions, targets))
