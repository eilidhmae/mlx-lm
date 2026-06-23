#!/usr/bin/env python
"""F2 regression test: the MTP speculative path must rewind the prompt cache
when its generator is ABANDONED early (caller breaks / ``gen.close()``), so a
reused external prompt_cache is left containing ONLY genuinely-emitted tokens
and no stale speculative draft K/V.

Runs entirely on a tiny synthetic gemma4_text target + gemma4_assistant-shaped
drafter (no network, no 31B).

The dangerous abandonment point is a ``gen.close()`` while the generator is
suspended *mid accept-loop* (yield at generate.py:~709): there the verify
forward has appended ``num_draft + 1`` positions to the cache but only ``n`` of
the ``num_draft`` speculative drafts are genuinely accepted, so ``num_draft - n``
stale draft K/V positions are sitting in the cache, untrimmed. To reach that
point we force EVERY draft to be accepted: the target is biased so its greedy
token is a fixed id ACCEPT_TOK, and the drafter proposes ACCEPT_TOK.

Decisive invariant after ``gen.close()``:

    model_cache[0].offset == prompt_len + emitted - 1

The ``- 1`` is legitimate and present on BOTH the broken and fixed paths: the
most-recently-yielded token is the next seed/correction whose K/V is only
committed to the cache by the NEXT verify forward, which never runs because the
generator was abandoned. That single uncommitted token is correct resumable
state, not a leak.

What the fix removes is the STALE speculative draft K/V. Measured before/after
on this harness (prompt_len=5, num_draft=4):

    consume  old offset  fixed offset  genuine(=prompt+emitted-1)  stale removed
       2        10            6                 6                       4
       3        10            7                 7                       3
       5        10            9                 9                       1
       7        15           11                11                       4

On the old ``finally: pass`` the stale ``num_draft - n`` draft positions are
NOT trimmed, so offset == genuine + (num_draft - n) and the assertion FAILS.
With the F2 finally offset == genuine and it PASSES.

Run: ~/.pi/agent/venv/bin/python ~/src/mlx-lm/mtp_finally_rewind.py
"""

import sys

import mlx.core as mx

from mlx_lm.generate import speculative_generate_step
from mlx_lm.models import cache as cache_mod
from mlx_lm.models import gemma4_text


# hidden_size MUST equal the drafter's backbone_hidden_size so the MTP step's
# inputs_embeds = concat(target_emb (H), head_hidden (BH)) has width 2*BH.
BH = 8
VOCAB = 16
ACCEPT_TOK = 3

TARGET_CFG = {
    "model_type": "gemma4_text",
    "hidden_size": BH,
    "intermediate_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 4,
    "vocab_size": VOCAB,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 256,
    "sliding_window": 64,
    "layer_types": ["full_attention", "sliding_attention"],
    "num_kv_shared_layers": 0,
    "rope_parameters": {
        lt: {
            "rope_theta": 10000.0,
            "rope_type": "default",
            "partial_rotary_factor": 1.0,
        }
        for lt in ("full_attention", "sliding_attention")
    },
}
TARGET_ARGS = gemma4_text.ModelArgs.from_dict(TARGET_CFG)


class ForcedTarget(gemma4_text.Model):
    """gemma4_text target whose greedy next-token is ALWAYS ACCEPT_TOK.

    Subclassing (not instance monkeypatching) is required: ``model(...)`` looks
    up ``__call__`` on the type, so an instance-level override is ignored.
    """

    def __call__(self, inputs, *args, return_hidden=False, **kwargs):
        out = super().__call__(
            inputs, *args, return_hidden=return_hidden, **kwargs
        )
        bias = mx.zeros((VOCAB,)).at[ACCEPT_TOK].add(1e9)
        if return_hidden:
            logits, hidden = out
            return logits + bias, hidden
        return out + bias


class DraftStub:
    """gemma4_assistant-shaped MTP head. ``model_type`` routes into the MTP
    path. Always proposes ACCEPT_TOK so every draft is accepted -> abandonment
    can land mid accept-loop with stale draft K/V in the cache."""

    model_type = "gemma4_assistant"

    def __init__(self, vocab, hidden_size):
        self.vocab = vocab
        self.hidden_size = hidden_size

    def __call__(self, inputs_embeds, shared_kv, position_ids=None, mask=None):
        B, L, _ = inputs_embeds.shape
        last_hidden = mx.zeros((B, L, self.hidden_size))
        logits = mx.zeros((B, L, self.vocab))
        logits[:, :, ACCEPT_TOK] = 1e9
        return last_hidden, logits


def _make_target():
    model = ForcedTarget(TARGET_ARGS)
    mx.eval(model.parameters())
    return model


def run_case(n_consume, prompt_len=5, num_draft=4):
    """Drive the MTP generator with an external prompt_cache, consume
    ``n_consume`` tokens, ``gen.close()`` mid-burst, return
    (offset, expected, all_from_draft)."""
    target = _make_target()
    draft = DraftStub(VOCAB, BH)
    prompt = mx.arange(1, prompt_len + 1, dtype=mx.uint32)
    model_cache = cache_mod.make_prompt_cache(target)

    gen = speculative_generate_step(
        prompt,
        target,
        draft,
        num_draft_tokens=num_draft,
        max_tokens=64,
        prompt_cache=model_cache,
    )
    emitted = 0
    from_draft_after_first = []
    for i in range(n_consume):
        _, _, fd = next(gen)
        emitted += 1
        if i > 0:  # token 0 is never a draft token (it's the seeded token)
            from_draft_after_first.append(fd)
    gen.close()  # ABANDON — GeneratorExit raised at the suspended yield

    off = model_cache[0].offset
    # The just-yielded token is the next seed/correction; its K/V is committed
    # only by the next (never-run) verify forward -> legitimate -1, on both
    # paths. A leak shows up as offset ABOVE this.
    expected = prompt_len + emitted - 1
    # Confirm we actually exercised the accept path (drafts accepted), else the
    # test would not reach the stale-K/V mid-accept abandonment point.
    accepted_some = any(from_draft_after_first)
    return off, expected, accepted_some


def main():
    print("F2 finally-rewind regression (mid-accept abandonment)")
    # consume>=2 lands the suspension at the accept-loop yield (709) where stale
    # draft K/V is present on the old behaviour.
    cases = [2, 3, 5, 7]
    all_ok = True
    for n in cases:
        off, expected, accepted = run_case(n)
        ok = off == expected
        all_ok = all_ok and ok and accepted
        flag = "PASS" if ok else f"FAIL (stale draft K/V: +{off - expected})"
        acc = "" if accepted else "  [WARN: no draft accepted — test not exercising accept path]"
        print(
            f"  consume={n}: offset={off} expected={expected} -> {flag}{acc}"
        )
    print(
        "ASSERTION: model_cache[0].offset == prompt_len + emitted - 1 after "
        "gen.close() (no stale draft K/V; -1 = uncommitted next-seed token)"
    )
    print("F2 GATE:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
