# Day 1: Synthetic ground truth and circuit scoring

## What was built
A synthetic record-generating process with a known true feature set,
matched random controls, and three planted false claims:
magnitude-confounded (norm ratio ~100x, as in batch8),
selection-circular (features selected on evaluation items),
and null (zero effect).

Circuit scoring computes faithfulness, completeness, and minimality
from per-item full / circuit-only / circuit-removed records.

## What the validation shows
The true claim passes. Each planted claim is rejected or downgraded
for the stated reason: norm matching, selection overlap, or scores
below threshold. A circuit missing a component fails completeness;
a circuit with a spurious component fails minimality.

## Correction: gap-closed scoring
Ratio scoring (circuit_only / full) is invalid for logprob metrics.
On batch8 it produced faithfulness 1.035. It was replaced with
gap-closed excess-over-random scoring: sufficiency and necessity
deltas minus random-k deltas, divided by the full-minus-baseline
gap floored at 0.5. Batch8 then scores faithfulness 0.0114,
completeness 0.0082, minimality not measured. Verdict INCONCLUSIVE;
action and export refused.

## What it does not show
Synthetic records validate the evaluator, not discovery on a real
model. Minimality is unmeasured for batch8 because no
leave-one-out records exist; it is reported as None, not zero.
Norm matching failed for all five batch8 features, so no causal
claim about those features is supported yet.
