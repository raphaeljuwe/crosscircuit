from .faithfulness import score_circuit, score_gap_closed
from .sae_quality import cap_verdict
from ..discovery.sae_features import norm_gate

PILLARS = [
    "causal_patching",
    "ablation",
    "stability",
    "robustness",
    "baselines",
    "generalization",
]

def evaluate_circuit(circuit, records, norm_ratios=None,
                     explained_variance=None):
    scores = score_gap_closed(records) if records and "sufficiency_delta" in records[0] else score_circuit(records)
    reasons = []

    overlap = set(circuit.selection_item_ids) & set(circuit.evaluation_item_ids)
    if scores.get("minimality") is None:
        reasons.append("minimality not measured: no leave-one-out records")

    if overlap:
        reasons.append(f"selection/evaluation overlap on {len(overlap)} items")

    ok, bad = norm_gate(norm_ratios or {})
    if bad:
        reasons.append(f"norm matching failed: {bad}")

    if overlap:
        verdict = "NOT_EVALUABLE"
    elif bad or scores.get("minimality") is None:
        verdict = "INCONCLUSIVE"
    elif (
        scores["faithfulness"] >= 0.9
        and scores["completeness"] >= 0.9
        and scores["minimality"] > 0.1
    ):
        verdict = "PASS"
    else:
        verdict = "FAIL"
        reasons.append(f"scores below threshold: {scores}")

    verdict, cap_reasons = cap_verdict(
        verdict, norm_ratios, explained_variance)
    reasons.extend(cap_reasons)

    return {
        "verdict": verdict,
        "reasons": reasons,
        "scores": scores,
        "circuit_id": circuit.circuit_id,
        "norm_ratios": norm_ratios or {},
        "pillars": {
            p: {
                "verdict": verdict,
                "reason": "; ".join(reasons) or "criteria met",
            }
            for p in PILLARS
        },
    }