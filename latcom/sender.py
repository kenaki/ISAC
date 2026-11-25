"""Frozen sender: LatentMAS's latent rollout, returning the trajectory instead of a KV cache.

rollout() is the loop of LatentMAS `models.py::generate_latent_batch` (forward the prompt, take the last
layer at the last real token, realign + rescale, feed it back as the next input embedding) with left
padding and the real mask / mask-based positions carried through, as `lmas.GreedyWrapper(pad_fix=True)`
does. It returns the `steps` aligned vectors, i.e. the embeddings that are fed back (the last one is
returned without its forward, which would only fill the KV cache). It runs the decoder without the LM
head: its last_hidden_state equals LatentMAS's `hidden_states[-1]` (both after the final norm; checked
bit-exact on 0.6B) and skips the vocab projection over the whole prompt.
"""
import torch


def _encode(wrapper, prompts):
    """prompts: rendered strings or chat message lists -> left-padded ids, mask on the wrapper's device."""
    texts = [p if isinstance(p, str) else wrapper.render_chat(p, add_generation_prompt=True) for p in prompts]
    tok = wrapper.tokenizer
    assert tok.padding_side == "left", "rollout reads the last position as the last real token"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    return enc.input_ids.to(wrapper.device), enc.attention_mask.to(wrapper.device)


@torch.no_grad()
def rollout(wrapper, prompts, steps=40):
    """Latent trajectory per prompt: Tensor[B, steps, d] in the model dtype (bf16), at input-embedding scale."""
    ids, mask = _encode(wrapper, prompts)
    model, body = wrapper.model, wrapper.model.model  # body = decoder without the LM head (not needed here)
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    out = body(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
    past, last = out.past_key_values, out.last_hidden_state[:, -1, :]
    vecs = []
    for step in range(steps):
        emb = wrapper._apply_latent_realignment(last, model)  # [B, d], fp32 matmul, back to bf16
        vecs.append(emb)
        if step == steps - 1:
            break
        mask = torch.cat([mask, mask.new_ones(mask.shape[0], 1)], 1)
        pos = mask.sum(-1, keepdim=True) - 1
        out = body(inputs_embeds=emb.unsqueeze(1), attention_mask=mask, position_ids=pos,
                   past_key_values=past, use_cache=True)
        past, last = out.past_key_values, out.last_hidden_state[:, -1, :]
    return torch.stack(vecs, 1)


@torch.no_grad()
def sender_text(wrapper, prompts, max_new_tokens=128):
    """The sender's text message (greedy), for the text arm."""
    ids, mask = _encode(wrapper, prompts)
    texts, _ = wrapper.generate_text_batch(ids, mask, max_new_tokens=max_new_tokens)
    return texts
