# Departures from the paper

LatCom (arXiv 2609.37017v1) is the spec where it speaks. Every value it leaves open, and every place
we differ from it or from the LatentMAS code it follows, gets one row here when the code first uses it.

| Date | What | Paper / LatentMAS says | Ours | Why |
|---|---|---|---|---|
| 2026-11-25 | Decoding | Paper: greedy. LatentMAS code: `do_sample=True`, T 0.6, top-p 0.95 | Greedy (`lmas.GreedyWrapper`) | The paper states greedy; the clone is not edited, the shim overrides `generate_text_batch` |
| 2026-11-25 | Model name check | LatentMAS `run.py` accepts only `Qwen/Qwen3-4B`, `Qwen/Qwen3-14B` | `Qwen/Qwen3-4B-Base` via `lmas.make_args` (run.py not used) | The paper says it used the Base model |
| 2026-11-25 | vllm | LatentMAS `methods/latent_mas.py` imports vllm unconditionally | Stub module when vllm is missing; HF backend only | vllm is not installed in the aarch64 container |
| 2026-11-25 | Stop token | LatentMAS stops on the generation_config eos only (`<\|endoftext\|>` on Base) | Also stop on `<\|im_end\|>` (151645) | Guard against the Base model writing further chat turns. Measured on 80 4B GSM8K generations: Base never emitted `<\|im_end\|>`, so it changes nothing there |
| 2026-11-25 | Batch padding in LatentMAS | Right padding; after the first forward the latent loop and the judger use an all-ones mask, so pad positions are attended and short rows start their rollout at a pad | Left padding; the real mask and mask-based positions carried through the latent loop and the judger's KV cache (`pad_fix=True`) | Batch results must not depend on batch makeup. 0.6B, batch 4 vs batch 1, last-layer latent keys: relative error 0.61 as published, 0.04 fixed (bf16 noise) |
| 2026-11-25 | Slot placement and read-out (chunk 4) | Silent | K learned slots appended after the sender sequence, left padding so they end every row; last hidden state (after final norm) at the slots, then LatentMAS realignment (frozen W) and rescale to the mean input-embedding norm | Decision 10; same map LatentMAS uses from hidden states to input embeddings |
| 2026-11-25 | Markers, separator, slot init (chunk 4) | Silent | Learned fp32 `sender_marks [8,d]`, `sep [d]`, `slots [K,d]`, init = mean input embedding + Gaussian noise of vector norm ≈ 0.02 × mean embedding norm; one marker per sender index; δ only between senders | Plan default |
| 2026-11-25 | Question embedding in the compressor (chunk 4) | Silent | The compressor's own frozen input embedding of the plain question tokens, no chat template | Plan Reconciliation |
| 2026-11-25 | Negatives (chunk 4) | Silent | 1 negative: the batch rolled by one, same-id pairs skipped, contrast averaged over valid pairs | Plan default |
| 2026-11-25 | JS and anchor reduction (chunk 4) | Equation only | JS in fp32 over the full vocab, mean over target positions present in both the Z and M passes, then over the batch; anchor = squared L2 (summed over d) between the mean of the K slots and the mean of all trajectory vectors; alignment on the right arm only | Literal reading of the paper's equation |
| 2026-11-25 | E_C on the full-fine-tune path (chunk 4) | Whole compressor trained | `lora=None` trains the whole backbone except the input embedding | Chunk spec keeps E_C frozen; affects only the deferred cloud path |
| 2026-11-25 | QA prompts (chunk 2) | Silent | The three plan prompt constants in ChatML with the LatentMAS system message | Paper gives no HotpotQA prompts |
| 2026-11-25 | Match rule (chunk 2) | Silent | `normalize(answer) in normalize(prediction)` (lower-case, no punctuation or articles) on the text after the last `Answer:`, else the whole output | Lenient on purpose: Base often writes no `Answer:` line |
| 2026-11-25 | Training data (chunk 2) | HotpotQA + MuSiQue, filtered, model-written rationales | HotpotQA `distractor` only, yes/no dropped, first 10,000 of a seed-0 shuffle, **unfiltered**, template rationale (gold supporting sentences) | Filter measured at 37–39 s per batch of 20 → ≈6.2 h for 12k, over the 2 h limit (Decision 8); weekend cut |
| 2026-11-25 | Held-out eval set (chunk 2) | No such set | First 300 validation candidates (seed-0 shuffle) where the 4B-Base receiver is wrong alone and right with gold text; 300 of the first 540 passed | Content control needs questions the receiver cannot answer alone |
