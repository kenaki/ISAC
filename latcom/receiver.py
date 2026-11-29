"""Frozen receiver: reads an optional prefix of vectors (raw trajectory Z or compressor slots M), then
its chat prompt, then (for scoring) the target.

Row layout, left padded:  [pad, prefix, prompt, target]
  prefix  Tensor[B, P, d] at input-embedding scale, placed before the whole chat-templated prompt.
  prompt  prompt_fn(question) -> chat messages, rendered with the tokenizer's template and the generation
          prompt; default = the QA receiver prompt (data_qa.receiver_messages). Chunk 6 passes GSM8K's judger.
  target  tokenised on its own (add_special_tokens=False), so its ids do not depend on the prefix.
Positions come from the attention mask (cumsum), as lmas.GreedyWrapper(pad_fix=True) does.
Weights are frozen (requires_grad=False); gradient flows to the prefix. Forwards under bf16 autocast,
log-probabilities in fp32.
"""
import torch
import torch.nn.functional as F

from latcom import data_qa
from latcom.losses import j_from_logprobs


class Receiver:
    def __init__(self, wrapper, prompt_fn=data_qa.receiver_messages):
        self.wrapper, self.prompt_fn = wrapper, prompt_fn
        self.model, self.tok, self.device = wrapper.model, wrapper.tokenizer, wrapper.device
        self.model.requires_grad_(False)
        self.model.eval()
        self.eos_ids = getattr(wrapper, "eos_ids", [self.tok.eos_token_id])

    def _ids(self, text):
        return torch.tensor(self.tok(text, add_special_tokens=False).input_ids, dtype=torch.long,
                            device=self.device)

    def prompt_ids(self, question):
        return self._ids(self.wrapper.render_chat(self.prompt_fn(question), add_generation_prompt=True))

    def build(self, prefix, questions, targets=None):
        """-> inputs_embeds [B, L, d] (model dtype), attention_mask [B, L] long, labels [B, L] long
        (target ids at target positions, -100 elsewhere)."""
        emb = self.model.get_input_embeddings()
        rows, labs = [], []
        for b, q in enumerate(questions):
            p = self.prompt_ids(q)
            t = self._ids(targets[b]) if targets is not None else p[:0]
            e = emb(torch.cat([p, t]))
            if prefix is not None:
                e = torch.cat([prefix[b].to(device=e.device, dtype=e.dtype), e])
            lab = torch.full((len(e),), -100, dtype=torch.long, device=self.device)
            if len(t):
                lab[-len(t):] = t
            rows.append(e)
            labs.append(lab)
        L = max(len(r) for r in rows)
        x = torch.stack([F.pad(r, (0, 0, L - len(r), 0)) for r in rows])
        labels = torch.stack([F.pad(lb, (L - len(lb), 0), value=-100) for lb in labs])
        mask = torch.stack([torch.arange(L, device=self.device) >= L - len(r) for r in rows]).long()
        return x, mask, labels

    def token_logprobs(self, prefix, questions, targets):
        """-> logp [B, T, V] fp32 (log_softmax of the logits predicting target token t), mask [B, T] bool,
        ids [B, T] long. The LM head runs only on the gathered positions."""
        x, am, labels = self.build(prefix, questions, targets)
        pos = (am.cumsum(-1) - 1).clamp_min(0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.model.model(inputs_embeds=x, attention_mask=am, position_ids=pos).last_hidden_state
        n = (labels != -100).sum(1)  # target length per row; the target ends every row
        B, L = labels.shape
        T = int(n.max())
        t = torch.arange(T, device=self.device)
        mask = t[None] < n[:, None]
        at = (L - n[:, None] + t[None]).clamp(max=L - 1)       # position of target token t
        ids = torch.where(mask, labels.gather(1, at), torch.zeros_like(at))
        hs = h.gather(1, (at - 1).clamp_min(0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))  # predicts it
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model.get_output_embeddings()(hs)
        return torch.log_softmax(logits.float(), -1), mask, ids

    def loss(self, prefix, questions, targets):
        """Mean cross-entropy over target tokens per row (the paper's J): Tensor[B] fp32."""
        return j_from_logprobs(*self.token_logprobs(prefix, questions, targets))

    @torch.no_grad()
    def generate(self, prefix, questions, max_new_tokens=64):
        """Greedy continuation of [prefix, prompt] via inputs_embeds; stops on <|endoftext|> / <|im_end|>.
        Sets self.last_out_tokens (new tokens per row, stop token counted, as lmas.GreedyWrapper)."""
        x, am, _ = self.build(prefix, questions)
        out = self.model.generate(inputs_embeds=x, attention_mask=am, max_new_tokens=max_new_tokens,
                                  do_sample=False, temperature=None, top_p=None, top_k=None,
                                  pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos_ids)
        is_eos = torch.isin(out, torch.tensor(self.eos_ids, device=out.device))  # out = new tokens only
        self.last_out_tokens = [int(r.nonzero()[0]) + 1 if r.any() else out.shape[1] for r in is_eos]
        return [self.tok.decode(r, skip_special_tokens=True).strip() for r in out]
