#!/usr/bin/env python
"""Focused debug of the prompt-2 divergence at token 97."""
import os
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step, speculative_generate_step
import mlx_lm.generate as g

TARGET = "unsloth/gemma-4-31b-it-MLX-8bit"
DRAFT = "mlx-community/gemma-4-31B-it-assistant-bf16"
TEXT = (
    "Summarize the causes of the fall of the Western Roman Empire, then "
    "list three lessons a modern state might draw from them. Be specific "
    "and use concrete historical detail throughout your answer."
)
N = 160

model, tok = load(TARGET)
draft, _ = load(DRAFT)
ids = tok.apply_chat_template([{"role": "user", "content": TEXT}], add_generation_prompt=True)
prompt = mx.array(ids, dtype=mx.uint32)

# baseline
ref = []
for (t, _), _ in zip(generate_step(prompt, model, max_tokens=N), range(N)):
    ref.append(t)

# also capture baseline logits-argmax certainty around 97 by re-running and
# recording top-2 gap at each step is overkill; instead just trace spec path.
g._MTP_HIDDEN_VARIANT = "pre_norm"
os.environ["MLX_LM_MTP_HIDDEN"] = "pre_norm"

mtp = []
flags = []
for i, (t, lp, fd) in enumerate(speculative_generate_step(
    prompt, model, draft, num_draft_tokens=3, max_tokens=N)):
    mtp.append(t)
    flags.append(fd)
    if i >= N:
        break

lo, hi = 90, 105
print("idx  ref     mtp     from_draft  match")
for i in range(lo, hi):
    r = ref[i] if i < len(ref) else None
    m = mtp[i] if i < len(mtp) else None
    f = flags[i] if i < len(flags) else None
    print(f"{i:3d}  {str(r):7s} {str(m):7s} {str(f):10s} {'OK' if r==m else 'XXX'}")

# Now: was 236764 (the wrong mtp[97]) a draft token? Check if target greedy at
# the position with the SAME prefix as mtp would have produced 532. The spec
# output prefix up to 96 == ref up to 96 (both 236771 at 96). So at step 97 the
# target, given prefix ref[:97], greedily wants ref[97]=532. If the spec path
# yielded 236764 with from_draft True, accept logic wrongly accepted; if False,
# the target forward itself produced a different token (=> cache/position bug).
print("\nmtp[97] from_draft =", flags[97], " ref[97]=", ref[97], " mtp[97]=", mtp[97])
