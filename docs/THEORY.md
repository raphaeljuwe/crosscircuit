# Theory: definitions

## D1. Sufficiency estimand
For item i, sufficiency delta is the change in target logprob when
only the circuit features are restored into the corrupted run,
relative to the corrupted run. It estimates the interventional
effect of the circuit alone, holding all else corrupted.

## D2. Necessity estimand
Necessity delta is the change in target logprob when circuit
features are removed from the clean run, relative to clean.
It estimates the interventional effect of removing the circuit,
holding all else clean.

## D3. Gap-closed score
Gap-closed faithfulness is the mean over items of
(sufficiency delta - random-k sufficiency delta) / gap_i,
where gap_i = full_i - baseline_i, magnitude floored at 0.5.
Completeness is the same form with necessity deltas.
It is a mediation proportion: fraction of the behaviour gap
closed by the circuit beyond a random-feature control.
Per-item denominators need a floor because items with near-zero
gap produce arbitrarily large ratios from noise; the floor bounds
their influence. Ratio scoring on raw logprobs is invalid: on
batch8 it produced faithfulness 1.035 where gap-closed gives 0.011.

## D4. Norm-ratio confound
If injected magnitude differs between top and matched features,
effect comparison across arms does not identify feature relevance:
larger effects may reflect larger perturbations, not the feature.
Norm ratio outside 0.5x-2x caps sufficiency at INCONCLUSIVE.
Unreported explained variance does the same.

## D5. Minimality
Minimality is the minimum score drop when each component is
removed from the circuit. Without leave-one-out records it is
unmeasured and reported as None, never zero.

## D6. Selection independence
Features selected on evaluation items make the claim
NOT_EVALUABLE. Selection and evaluation item sets must be disjoint.

## Assumptions
A1. No interference between items.
A2. Items cluster in families; inference must cluster by family
    when family_id is known, otherwise item-level only with warning.
A3. Selection independence (D6).
A4. Random-k controls are exchangeable with top features except
    for relevance; violated when norm matching fails (D4).

## Code mapping
- D1, D2: evaluate/from_causal_records.py
- D3: evaluate/faithfulness.py score_gap_closed
- D4: evaluate/sae_quality.py cap_verdict, discovery norm gate
- D5: evaluate/pillars.py minimality reason
- D6: evaluate/pillars.py overlap check
