# crosscircuit

A gated mechanistic interpretability framework for vision-language
models. Given a model and a task, it discovers the circuit driving
a behaviour, evaluates how faithful that circuit is, and only then
lets you act on it (prune, quantize, edit, steer, ablate, LoRA)
and export a reloadable HuggingFace checkpoint with provenance.
Evaluation gates action: a circuit that does not pass cannot be
acted on or exported. Diagnostic steering/ablation is allowed on
a non-PASS circuit, export stays blocked.

## It rejects its own first result

Our first real circuit, five SAE features at mlp_out18 in
Qwen2.5-VL-7B (batch8: 15589, 6606, 2071, 15056, 7044), is refused
by this framework:

- Norm ratios top vs matched: 145x, 207x, 3x, 13x, 218x.
  Matching failed, so effect comparison does not identify
  feature relevance.
- Gap-closed faithfulness 0.011, completeness 0.008,
  minimality not measured.
- Verdict INCONCLUSIVE. Action and export refused, exit code 3.

A framework that passes its author's first claim is a rubber stamp.
This one does not.

## Quickstart

    pip install git+https://github.com/jeff/crosscircuit.git
    crosscircuit demo --out /tmp/crosscircuit-demo
    crosscircuit verify --path /tmp/crosscircuit-demo

The demo runs the full loop on a synthetic fake VLM:
discover, evaluate (PASS), steer (RER 0.6 to 0.8), export an
AUDITED checkpoint, verify its provenance.

Real data, and the refusal:

    crosscircuit evaluate --records fixtures/causal_records_7b.json
    crosscircuit act --verdict INCONCLUSIVE --action steer; echo exit=$?
    crosscircuit act --verdict INCONCLUSIVE --action steer --diagnostic
    crosscircuit discover --model Qwen/Qwen2.5-VL-7B-Instruct; echo exit=$?

Discovery on a real model currently returns NOT_EVALUABLE, exit 3:
the AtP+SAE producer is not wired yet, and the framework refuses
to fabricate a circuit.

Tests:

    PYTHONPATH=src python3 -m unittest discover -s tests/crosscircuit -v

## SDK

    from crosscircuit import Pipeline
    p = Pipeline("fake-vlm", task="rest")
    p.discover()
    verdict = p.evaluate(norm_ratios={"10": 1.0, "11": 1.1},
                         explained_variance=0.9)
    result = p.act("steer")        # raises GateRefused unless PASS
    p.export("./ckpt")             # provenance in crosscircuit_provenance.json

## Status, honestly

- Done: gated pipeline, gap-closed faithfulness/completeness
  scoring, norm-matching and SAE-quality caps on verdicts,
  synthetic ground-truth validation, Qwen2.5-VL hook adapter,
  steer/ablate/prune/quantize/edit/LoRA actions with maturity
  tiers, audited export and verify, CLI discover/demo/verify.
- Not done: real discovery producer (cross-modal attribution
  patching plus SAE selection with norm-matched randoms) wired
  into discover; held-out RER/CFR validation of steering on the
  real 7B; circuit-restricted LoRA validation; fresh-process
  reload of an audited real checkpoint.
- SAE quality metrics (EV, L0, dead fraction) are NOT MEASURED
  until checkpoints are local; see docs/sae_quality.md.
  Unreported EV caps the verdict at INCONCLUSIVE by design.

Definitions: docs/THEORY.md. Synthetic validation:
docs/day1_synthetic_and_scoring.md.

## Action maturity tiers

| Action | Tier |
|---|---|
| ablate | real: hook ablation (zero or mean) at named site; diagnostic-only unless PASS |
| edit | experimental: rank-one edit applied+tested on tiny model; ROME/MEMIT parity is roadmap |
| lora | experimental: circuit-restricted LoRA wrap+train step built+tested on tiny model; not trained on VLM |
| prune | experimental: structural zeroing built+tested on tiny model; not validated on VLM |
| quantize | experimental: dynamic int8 built+tested on tiny model; protect-tier spec; no VLM backend exercised |
| steer | real: hook steering at named site; diagnostic-only unless verdict PASS |
