# ATP + SAE report
Model Qwen/Qwen2.5-VL-7B-Instruct rev cc594898137f460bfe9f0759e9844b3ce807cfb5
Verdict **INCONCLUSIVE**; diagnostic steer/ablate only
## AtP localisation
7B mlp_out18 Spearman 0.833 recall@10 0.545; layer profile NOT_MEASURED; edges []
3B mlp_out27 pilot Spearman 0.98
## SAE
Features [15589, 6606, 2071, 15056, 7044]; norm ratios {'15589': 145.4, '6606': 207.0, '2071': 3.0, '15056': 13.4, '7044': 217.8}; norm gate FAILED
## Causal
- Sufficiency set-top (flip): +0.0748 CI [+0.0247,+0.1331] n=16
- Sufficiency set-top (consistent): +0.1324 CI [-0.0060,+0.2918] n=16
- Sufficiency wrong-item (flip): +0.0733 CI [+0.0162,+0.1373] n=16
- Necessity (flip): +0.0103 CI [-0.0269,+0.0525] n=16
- Sufficiency set $-$ wrong-item: +0.0015 CI [-0.0177,+0.0212] n=16
- Sufficiency set $-$ norm-random: +0.1088 CI [-0.0057,+0.2490] n=16
- Sufficiency set $-$ sign-flip: +0.1506 CI [+0.0479,+0.2714] n=16
Generation RER 0.0625 (n=16) CFR 0.0 (n=16, baseline-correct n=4, conditional CFR 0.0 (0/4))

## Project status
Framework goal: given model+task discover circuit, evaluate faithfulness, act prune/quantize/edit/steer/fine-tune, export reloadable HF checkpoint.
Discover: AtP candidate site + SAE top-5, edges [] not complete graph. Evaluate: held-out causal INCONCLUSIVE. Act/export: blocked except diagnostic steer/ablate.
## Three failure points
Unlocalized routing: mlp_out18 candidate, layer/head profile NOT_MEASURED.
Unfalsifiable correctness: sufficiency positive, wrong-item equal, necessity null, RER 0.0625 CFR 0.
Theory-practice: action blocking tested; provenance hashes recorded, full audit pending, computational graph not validated. GLM-5.3-Flash NOT_EVALUABLE.
## SAE quality
| Site | EV heldout | L0 | Dead | Never-active | Recon MSE | Quality gate |
|---|---|---|---|---|---|---|
| 7B mlp_out18 | 0.8814 | 64.0 | 0.0043 | 71 | 0.0383 | PASS; norm FAILED |
| 3B mlp_out27 | 0.8819 | 32.0 | 0.2563 | 4200 | 0.0518 | quality FAILED pilot |
## Modality / LOO
All features active text+vision flip+consistent; DiD flip-minus-consistent CIs all include 0, values in report.json sae.modality_did.
LOO only 6606 CI excludes 0: {'n': 16, 'mean': 0.07916348153958097, 'ci95': [0.035459986072964966, 0.12871742679271847]}
## Limitations / Nebius next
Full AtP layer/head scan, exact patching, SAE capture, causal rerun, stability/robustness/generalization NOT_MEASURED.
