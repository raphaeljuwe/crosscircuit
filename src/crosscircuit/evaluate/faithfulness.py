def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0

def score_circuit(records):
    """
    records: per-item dicts with
      full, circuit_only, circuit_removed, baseline,
      without_component: {component_id: metric}
    """
    faithfulness = _mean([
        r["circuit_only"] / r["full"] if r["full"] else 0.0
        for r in records
    ])

    completeness = _mean([
        1 - abs(r["circuit_removed"] - r["baseline"]) /
            abs(r["full"] - r["baseline"])
        if r["full"] != r["baseline"] else 0.0
        for r in records
    ])

    drops = []
    for r in records:
        for value in r.get("without_component", {}).values():
            drops.append(
                (r["circuit_only"] - value) / r["full"] if r["full"] else 0.0
            )

    # Minimality is governed by the least necessary component.
    # A spurious component produces approximately zero drop.
    minimality = min(drops) if drops else 0.0

    return {
        "faithfulness": faithfulness,
        "completeness": completeness,
        "minimality": minimality,
    }

def score_gap_closed(records, floor=0.5):
    faith, comp = [], []
    for r in records:
        gap = r["full"] - r["baseline"]
        denom = gap if abs(gap) >= floor else (floor if gap >= 0 else -floor)
        faith.append((r["sufficiency_delta"] - r.get("random_sufficiency_delta", 0.0)) / denom)
        comp.append((r["necessity_delta"] - r.get("random_necessity_delta", 0.0)) / denom)
    return {
        "faithfulness": _mean(faith),
        "completeness": _mean(comp),
        "minimality": None,
        "gap_floor": floor,
        "scoring": "gap_closed_excess_over_random",
    }
