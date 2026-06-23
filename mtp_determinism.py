#!/usr/bin/env python
"""Does the 8-bit target give bit-identical greedy tokens under different but
mathematically-equivalent cache schedules? If NOT, token-for-token equality
between spec-decode and streaming baseline is unattainable on this quantized
target for reasons unrelated to the MTP plumbing.

Schedule A: standard streaming decode (generate_step) — incremental 1-tok cache.
Schedule B: re-prefill the whole growing prefix every step, take last logit.
Both are the SAME math; any difference is fp/quant accumulation order."""
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models import cache as cachemod

TARGET = "unsloth/gemma-4-31b-it-MLX-8bit"
TEXT = (
    "Summarize the causes of the fall of the Western Roman Empire, then "
    "list three lessons a modern state might draw from them. Be specific "
    "and use concrete historical detail throughout your answer."
)
N = 100
model, tok = load(TARGET)
ids = tok.apply_chat_template([{"role": "user", "content": TEXT}], add_generation_prompt=True)
prompt = mx.array(ids, dtype=mx.uint32)

# Schedule A: streaming
A = []
for (t, _), _ in zip(generate_step(prompt, model, max_tokens=N), range(N)):
    A.append(t)

# Schedule B: full re-prefill each step (greedy)
B = []
seq = prompt
for _ in range(N):
    c = cachemod.make_prompt_cache(model)
    logits = model(seq[None], cache=c)[0, -1]
    t = int(mx.argmax(logits))
    mx.eval(t)
    B.append(t)
    seq = mx.concatenate([seq, mx.array([t], dtype=mx.uint32)])

first = next((i for i in range(N) if A[i] != B[i]), None)
print("schedule A (streaming) vs B (full re-prefill each step)")
print("first divergence:", first)
if first is not None:
    lo = max(0, first - 2)
    print("A:", A[lo:first+3])
    print("B:", B[lo:first+3])
print("identical:" , A == B)
