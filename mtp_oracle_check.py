#!/usr/bin/env python
"""Airtight spec-decode correctness oracle.

The ONLY correctness property that matters for greedy speculative decoding:
every emitted token equals the token the TARGET produces under the spec-decode
verification cache schedule. (Token-for-token equality to the streaming
baseline is unattainable here because the 8-bit target is not bit-deterministic
across cache schedules — two equivalent pure-target greedy schedules already
diverge at near-ties with no drafter; see mtp_determinism.py.)

We build the oracle by running the SAME spec-decode loop with a stub drafter
whose proposals are always rejected (it proposes an impossible token id). Then
every yielded token comes from the target's verify forward under the identical
block schedule and rewind arithmetic. If the real MTP path equals this
target-only-under-spec-schedule reference token-for-token, the plumbing (K/V
harvest, hidden harvest, positions, cache trim) is provably lossless: the head
only ever shortcuts work the target then confirms.
"""
import os
import sys

import mlx.core as mx

from mlx_lm import load
from mlx_lm.generate import speculative_generate_step
from mlx_lm.models import cache as cachemod

# NB: `import mlx_lm.generate as g` would bind g to the `generate` *function*,
# not this submodule -- mlx_lm/__init__.py does `from .generate import generate`,
# shadowing the submodule attribute, so `import a.b as c` (compiled to
# getattr(a,'b')) yields the function. Grab the real module from sys.modules
# (registered by the from-import above) so g._MTP_HIDDEN_VARIANT below actually
# sets the module global the generate loop reads at line 640.
g = sys.modules["mlx_lm.generate"]

TARGET = "unsloth/gemma-4-31b-it-MLX-8bit"
DRAFT = "mlx-community/gemma-4-31B-it-assistant-bf16"
PROMPTS = [
    "Explain why the sky appears blue during the day and red at sunset, "
    "in terms a curious ten-year-old could follow.",
    "Write a short Python function that returns the n-th Fibonacci number "
    "using memoization, then explain its time complexity.",
    "Summarize the causes of the fall of the Western Roman Empire, then "
    "list three lessons a modern state might draw from them. Be specific "
    "and use concrete historical detail throughout your answer.",
]
# N must exceed the target's sliding window (gemma-4: 1024) so the gate
# exercises the rotating-cache wrap. Under the window the MTP path speculates and
# trims every round; past it the cache can no longer be trimmed, so the path
# falls back to single-token target steps. A gate that stayed under the window
# (the old N=160) passed even while real >1024-token generations degenerated
# into repetition loops -- a false green. Default crosses the window with
# margin; override down via MTP_ORACLE_N for a quick smoke run.
N = int(os.environ.get("MTP_ORACLE_N", "1300"))
ND = 3


class RejectStub:
    """Stands in for the MTP head; always proposes an impossible token so every
    draft is rejected, forcing all output through the target verify forward —
    while exercising the identical loop, schedule and rewind logic."""

    model_type = "gemma4_assistant"

    def __init__(self, vocab, hidden_size):
        self.vocab = vocab
        self.hidden_size = hidden_size

    def __call__(self, inputs_embeds, shared_kv, position_ids=None, mask=None):
        B, L, _ = inputs_embeds.shape
        H = self.hidden_size  # = draft.args.backbone_hidden_size
        last_hidden = mx.zeros((B, L, H))
        logits = mx.zeros((B, L, self.vocab))
        # impossible token id 0 forced to win → guaranteed mismatch w/ target.
        logits[:, :, 0] = 1e9
        return last_hidden, logits


def run(model, draft, prompt):
    toks = []
    for i, (t, _, fd) in enumerate(
        speculative_generate_step(prompt, model, draft, num_draft_tokens=ND, max_tokens=N)
    ):
        toks.append(t)
        if i + 1 >= N:
            break
    return toks


def main():
    model, tok = load(TARGET)
    draft, _ = load(DRAFT)
    g._MTP_HIDDEN_VARIANT = "pre_norm"
    os.environ["MLX_LM_MTP_HIDDEN"] = "pre_norm"
    vocab = draft.args.text_config["vocab_size"]
    stub = RejectStub(vocab, draft.args.backbone_hidden_size)

    all_ok = True
    for i, text in enumerate(PROMPTS):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True
        )
        prompt = mx.array(ids, dtype=mx.uint32)
        oracle = run(model, stub, prompt)        # target-only under spec schedule
        mtp = run(model, draft, prompt)          # real MTP head
        m = min(len(oracle), len(mtp))
        d = next((k for k in range(m) if oracle[k] != mtp[k]), None)
        ok = d is None and len(oracle) == len(mtp)
        all_ok = all_ok and ok
        print(
            f"prompt {i}: {'LOSSLESS' if ok else f'DIVERGE@{d}'} "
            f"(oracle={len(oracle)} mtp={len(mtp)} tokens)",
            flush=True,
        )
        if d is not None:
            lo = max(0, d - 2)
            print(f"  oracle[{lo}:{d+3}]={oracle[lo:d+3]}")
            print(f"  mtp   [{lo}:{d+3}]={mtp[lo:d+3]}")
    print(f"\nORACLE GATE: {'PASS' if all_ok else 'FAIL'}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
