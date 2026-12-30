# Day 3 freeze

Verdict: **INCONCLUSIVE**  
Scores: {'faithfulness': 0.011390463741725426, 'completeness': 0.0082183731772911, 'minimality': None, 'gap_floor': 0.5, 'scoring': 'gap_closed_excess_over_random'}  
Verdict sha256: `d1b9a604e829f0dc4817c1ac04713c878112d8de086425f8d398d89d90827c91`

## Frozen artifacts

- `fixtures/batch8_7b_tf.json` sha256 `6fec3f748110e8cd393c96aa9ff0876b85fa8306b3e073f5ae2dbacaf0f8a136` (83104 bytes)
- `fixtures/causal_records_7b.json` sha256 `cfca8cacf7e5949596679ea414f7b75ccfdb7a55b58626dd8bf03bd420ddea18` (641766 bytes)
- `fixtures/ledger_entry.json` sha256 `ee995f06c5a4089617e9b540a43b044e469b02a4e7b425a1dd2127302a4d39cc` (264 bytes)
- `sae_quality.json` sha256 `f4cac139cf80a83310830c1e159dd6fdff6c159ba5ff47cb8529d22afa752c36` (783 bytes)
- `docs/sae_quality.md` sha256 `f89f17af0e4f8436ae3488469784f56f5bc174daf747255410a20690ee9c23a6` (579 bytes)
- `docs/THEORY.md` sha256 `9f1d2a1e2c2ffb20f22b213575c52dc6408021b889de6dd36437843e52e99fa2` (2422 bytes)
- `tools/synthetic_gt/results.json` sha256 `76c2def53ecae477cab1ae727e4d03cf87f14ce640ae550f73eee7e369e88d2f` (1034 bytes)
- `tools/batch8_7b/ledger_entry.json` sha256 `ee995f06c5a4089617e9b540a43b044e469b02a4e7b425a1dd2127302a4d39cc` (264 bytes)

## Missing artifacts

- none

## Collateral audit

```json
{
  "norm_ratios": {
    "15589": 145.4,
    "6606": 207.0,
    "2071": 3.0,
    "15056": 13.4,
    "7044": 217.8
  },
  "norm_matching": "FAILED",
  "explained_variance": "NOT MEASURED: no local SAE checkpoint",
  "minimality": null,
  "selection_item_ids_known": false,
  "selection_evaluation_overlap": [],
  "n_evaluation_items": 46,
  "act_export": "REFUSED: verdict not PASS"
}
```

## Reasons

- minimality not measured: no leave-one-out records
- norm matching failed: {'15589': 145.4, '6606': 207.0, '2071': 3.0, '15056': 13.4, '7044': 217.8}
- norm ratio outside 0.5x-2x or unreported
- explained variance unreported
