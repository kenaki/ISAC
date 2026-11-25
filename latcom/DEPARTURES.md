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
