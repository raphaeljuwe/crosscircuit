# crosscircuit

A gated mechanistic interpretability framework. Given a model and a
task, it discovers the circuit driving a behaviour, evaluates how
faithful that circuit is, and only then lets you act on it (prune,
quantize, edit, steer, fine-tune) and export a reloadable
HuggingFace checkpoint. Evaluation gates action: a circuit that
does not pass cannot be acted on or exported.

## It rejects its own first result

Our first real circuit, five SAE features at mlp_out18 in
Qwen2.5-VL-7B (batch8), is refused by this framework:

- Norm ratios top vs matched: 145x, 207x, 3x, 13x, 218x.
  Matching failed, so effect comparison does not identify
  feature relevance.
- Gap-closed faithfulness 0.011, completeness 0.008,
  minimality not measured.
- Verdict INCONCLUSIVE. Steering and export refused, exit code 3.

A framework that passes its author's first claim is a rubber stamp.
This one does not.

## Quickstart

    PYTHONPATH=src python3 -m unittest discover -s tests/crosscircuit -v
    PYTHONPATH=src python3 -m crosscircuit evaluate --records /tmp/causal_records_7b.json
    PYTHONPATH=src python3 -m crosscircuit act --verdict INCONCLUSIVE --action steer; echo exit=$?

## SDK

    from crosscircuit import Pipeline
    p = Pipeline("fake-vlm", task="rest")
    p.discover()
    verdict = p.evaluate(norm_ratios={"10": 1.0}, explained_variance=0.9)
    p.act("steer", alpha=1.0)   # raises GateRefused unless PASS
    p.export("./ckpt")

## Status, honestly

Discovery currently wraps existing artifacts and a fake adapter;
real discovery against Qwen2.5-VL (cross-modal attribution
patching plus SAE selection with norm-matched randoms) is next.
SAE quality metrics (EV, L0, dead fraction) are NOT MEASURED
until checkpoints are local; see docs/sae_quality.md.
Definitions: docs/THEORY.md. Day 1 validation:
docs/day1_synthetic_and_scoring.md.
