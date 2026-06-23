#!/usr/bin/env python
"""Adversarial sweep of the MTP cache-rewind arithmetic.

Reuses the airtight oracle (target-under-spec-schedule via a reject-stub
drafter) but sweeps num_draft_tokens in {1,2,3,4} and max_tokens chosen to land
the loop on each early-break branch (max_tokens a multiple of the burst, one
less, mid-burst). If the trim (num_draft - n) is off by one in any of the
all-accepted / first-rejected / max-hit branches, the real MTP output will
diverge from the reject-stub reference under some (width, max) combo.

Also exercises the REAL head (not just the stub) at each width to confirm
acceptance-path losslessness, and a degenerate width=1 (no speculation beyond a
single draft) to isolate the simplest schedule.
"""
import os
import sys

import mlx.core as mx

from mlx_lm import load
from mlx_lm.generate import speculative_generate_step
import mlx_lm.generate as g

TARGET = "unsloth/gemma-4-31b-it-MLX-8bit"
DRAFT = "mlx-community/gemma-4-31B-it-assistant-bf16"
PROMPTS = [
    "List the planets of the solar system in order from the sun, with one "
    "distinguishing fact about each.",
    "Write a haiku about autumn, then explain the 5-7-5 structure you used "
    "and why each line fits.",
]


class RejectStub:
    model_type = "gemma4_assistant"

    def __init__(self, vocab, hidden_size):
        self.vocab = vocab
        self.hidden_size = hidden_size

    def __call__(self, inputs_embeds, shared_kv, position_ids=None, mask=None):
        B, L, _ = inputs_embeds.shape
        last_hidden = mx.zeros((B, L, self.hidden_size))
        logits = mx.zeros((B, L, self.vocab))
        logits[:, :, 0] = 1e9
        return last_hidden, logits


def run(model, draft, prompt, nd, mx_tok):
    toks = []
    for i, (t, _, _) in enumerate(
        speculative_generate_step(prompt, model, draft, num_draft_tokens=nd, max_tokens=mx_tok)
    ):
        toks.append(t)
        if i + 1 >= mx_tok:
            break
    return toks


def main():
    model, tok = load(TARGET)
    draft, _ = load(DRAFT)
    g._MTP_HIDDEN_VARIANT = "pre_norm"
    os.environ["MLX_LM_MTP_HIDDEN"] = "pre_norm"
    stub = RejectStub(
        draft.args.text_config["vocab_size"], draft.args.backbone_hidden_size
    )

    prompts = [
        mx.array(
            tok.apply_chat_template(
                [{"role": "user", "content": p}], add_generation_prompt=True
            ),
            dtype=mx.uint32,
        )
        for p in PROMPTS
    ]

    all_ok = True
    for nd in (1, 2, 3, 4):
        # max_tokens picked to hit each branch relative to burst size (nd+1):
        for mxt in (nd + 1, 2 * (nd + 1), 2 * (nd + 1) - 1, 47):
            for pi, prompt in enumerate(prompts):
                ref = run(model, stub, prompt, nd, mxt)
                got = run(model, draft, prompt, nd, mxt)
                m = min(len(ref), len(got))
                d = next((k for k in range(m) if ref[k] != got[k]), None)
                ok = d is None and len(ref) == len(got)
                all_ok = all_ok and ok
                tag = "ok" if ok else f"DIV@{d}(len {len(ref)}vs{len(got)})"
                print(f"nd={nd} max={mxt:3d} prompt{pi}: {tag}", flush=True)
                if not ok:
                    lo = max(0, (d or 0) - 2)
                    print(f"   ref={ref[lo:(d or 0)+3]}\n   got={got[lo:(d or 0)+3]}")
    print(f"\nSWEEP: {'PASS' if all_ok else 'FAIL'}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
