#!/usr/bin/env python
"""Is token 97 a near-tie? Compare target logits for the prefix ref[:97]
evaluated (a) one-token-at-a-time and (b) as a multi-token block, to see if
batched-vs-sequential fp differences flip the argmax. This isolates whether
the divergence is a plumbing bug or inherent batched-eval nondeterminism."""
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

ref = []
for (t, _), _ in zip(generate_step(prompt, model, max_tokens=N), range(N)):
    ref.append(t)

# Full token sequence whose position-97 prediction we probe: prompt + ref[:97].
full = mx.concatenate([prompt, mx.array(ref[:97], dtype=mx.uint32)])
P = full.size

# (a) single-token sequential eval (mirrors baseline decode).
c = cachemod.make_prompt_cache(model)
# prefill all but last
model(full[:-1][None], cache=c)
logits_seq = model(full[-1:][None], cache=c)[0, -1]
logits_seq = logits_seq - mx.logsumexp(logits_seq)
mx.eval(logits_seq)

# (b) block eval: process the last K tokens in one forward (mirrors verify).
K = 4
c2 = cachemod.make_prompt_cache(model)
model(full[:-K][None], cache=c2)
block_logits = model(full[-K:][None], cache=c2)[0]  # (K, V)
logits_blk = block_logits[-1]
logits_blk = logits_blk - mx.logsumexp(logits_blk)
mx.eval(logits_blk)

am_seq = int(mx.argmax(logits_seq))
am_blk = int(mx.argmax(logits_blk))
print("baseline ref[97] =", ref[97])
print("seq argmax =", am_seq, " blk argmax =", am_blk)
top2_seq = mx.argpartition(-logits_seq, 1)[:2].tolist()
print("seq top tokens:", [(t, round(float(logits_seq[t]), 5)) for t in [532, 236764]])
print("blk top tokens:", [(t, round(float(logits_blk[t]), 5)) for t in [532, 236764]])
print("seq logit gap |532 - 236764| =", abs(float(logits_seq[532]) - float(logits_seq[236764])))
print("blk logit gap |532 - 236764| =", abs(float(logits_blk[532]) - float(logits_blk[236764])))
