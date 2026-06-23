#!/usr/bin/env python
"""Lossless gate + throughput bench for the Gemma-4 MTP speculative-decode path.

Run with the patched venv python:

  ~/.pi/agent/venv/bin/python ~/src/mlx-lm/mtp_lossless_gate.py

CORRECTNESS ORACLE (decisive). Speculative decoding must never emit a token the
target would not have produced under the verification schedule: an accepted
draft token must equal the target's greedy verify token, and corrected/bonus
tokens come straight from the target. The natural plumbing oracle is therefore
the target's own greedy output under the SAME block-prefill schedule the verify
forwards use ("schedule B": re-evaluate the growing prefix, take the last
logit). MTP spec-decode MUST match schedule B token-for-token; that proves the
K/V harvest, hidden harvest, position ids and cache rewind are correct,
independent of draft quality.

We additionally report agreement vs the streaming baseline (generate_step's
incremental-cache decode, "schedule A"). NOTE: on this 8-bit target, A and B
are NOT bit-identical to each other at near-tie logits (pure fp/quant
accumulation-order nondeterminism — verified: two equivalent pure-target greedy
schedules diverge with no drafter involved). So A-agreement is a quality signal,
not a plumbing-correctness criterion; B-agreement is the plumbing gate.

If MTP matches schedule B exactly, the plumbing is lossless. We try both hidden
variants (pre_norm / post_norm) and report which match B and their A-agreement.

Then: mean acceptance rate and decode tok/s vs the streaming baseline.
"""
import os
import sys
import time

import mlx.core as mx

from mlx_lm import load
from mlx_lm.generate import generate_step, speculative_generate_step
from mlx_lm.models import cache as cachemod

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

N_TOKENS = 160  # >= 128 as required
NUM_DRAFT = 3


def build_prompt(tokenizer, text):
    msgs = [{"role": "user", "content": text}]
    ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
    return mx.array(ids, dtype=mx.uint32)


def streaming_baseline(model, prompt, n):
    toks = []
    t0 = time.perf_counter()
    for (tok, _), _ in zip(generate_step(prompt, model, max_tokens=n), range(n)):
        toks.append(tok)
    dt = time.perf_counter() - t0
    return toks, dt


def block_prefill_reference(model, prompt, n):
    """Schedule B: greedy, re-prefill the growing prefix each step. This matches
    the cache schedule the spec-decode verify forwards use, so it is the correct
    plumbing oracle for spec-decode token equality."""
    toks = []
    seq = prompt
    for _ in range(n):
        c = cachemod.make_prompt_cache(model)
        logits = model(seq[None], cache=c)[0, -1]
        t = int(mx.argmax(logits))
        mx.eval(t)
        toks.append(t)
        seq = mx.concatenate([seq, mx.array([t], dtype=mx.uint32)])
    return toks


def mtp_spec(model, draft, prompt, n, variant):
    import mlx_lm.generate as g

    os.environ["MLX_LM_MTP_HIDDEN"] = variant
    g._MTP_HIDDEN_VARIANT = variant
    toks = []
    n_accepted = 0
    t0 = time.perf_counter()
    count = 0
    for tok, _, from_draft in speculative_generate_step(
        prompt, model, draft, num_draft_tokens=NUM_DRAFT, max_tokens=n
    ):
        toks.append(tok)
        if from_draft:
            n_accepted += 1
        count += 1
        if count >= n:
            break
    dt = time.perf_counter() - t0
    return toks, dt, n_accepted


def first_div(a, b):
    m = min(len(a), len(b))
    d = next((k for k in range(m) if a[k] != b[k]), None)
    if d is None and len(a) != len(b):
        return m
    return d


def main():
    print(f"loading target {TARGET} ...", flush=True)
    model, tokenizer = load(TARGET)
    print(f"loading draft head {DRAFT} ...", flush=True)
    draft, _ = load(DRAFT)
    print(f"draft model_type={getattr(draft, 'model_type', '?')}", flush=True)

    prompts = [build_prompt(tokenizer, p) for p in PROMPTS]

    stream_ref, block_ref, base_tps = [], [], []
    for i, p in enumerate(prompts):
        s, dt = streaming_baseline(model, p, N_TOKENS)
        b = block_prefill_reference(model, p, N_TOKENS)
        stream_ref.append(s)
        block_ref.append(b)
        tps = len(s) / dt
        base_tps.append(tps)
        ab = first_div(s, b)
        print(
            f"[ref] prompt {i}: baseline {tps:.2f} tok/s | "
            f"streamingA vs blockB first-div={ab}",
            flush=True,
        )

    results = {}
    for variant in ("pre_norm", "post_norm"):
        print(f"\n=== variant={variant} ===", flush=True)
        match_block_all = True
        per = []
        for i, p in enumerate(prompts):
            toks, dt, acc = mtp_spec(model, draft, p, N_TOKENS, variant)
            dB = first_div(toks, block_ref[i])
            dA = first_div(toks, stream_ref[i])
            mB = dB is None
            match_block_all = match_block_all and mB
            tps = len(toks) / dt
            acc_rate = acc / max(len(toks), 1)
            per.append((mB, dA, tps, acc_rate))
            print(
                f"[{variant}] prompt {i}: vsBlockB={'MATCH' if mB else f'DIV@{dB}'}  "
                f"vsStreamA={'match' if dA is None else f'div@{dA}'}  "
                f"{tps:.2f} tok/s accept={acc_rate:.1%}",
                flush=True,
            )
            if not mB:
                lo = max(0, dB - 2)
                print(
                    f"    blockB[{lo}:{dB+3}]={block_ref[i][lo:dB+3]}\n"
                    f"    mtp   [{lo}:{dB+3}]={toks[lo:dB+3]}",
                    flush=True,
                )
        results[variant] = (match_block_all, per)

    print("\n===== SUMMARY =====", flush=True)
    print(f"baseline (streaming) mean tok/s: {sum(base_tps)/len(base_tps):.2f}", flush=True)
    gate_pass = None
    for variant, (all_b, per) in results.items():
        mtps = sum(x[2] for x in per) / len(per)
        macc = sum(x[3] for x in per) / len(per)
        a_agree = sum(1 for x in per if x[1] is None)
        print(
            f"variant {variant}: PLUMBING-LOSSLESS(vs blockB)={'PASS' if all_b else 'FAIL'}  "
            f"A-agreement={a_agree}/{len(per)}  mean tok/s={mtps:.2f}  "
            f"speedup={mtps/(sum(base_tps)/len(base_tps)):.2f}x  mean accept={macc:.1%}",
            flush=True,
        )
        if all_b and gate_pass is None:
            gate_pass = variant
    print(f"\nGATE: plumbing-lossless variant = {gate_pass or 'NONE (FAILED)'}", flush=True)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    sys.exit(main())
