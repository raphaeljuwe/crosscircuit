import json
from collections import defaultdict

def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0

def load_causal_records(path=None):
    if path is None:
        for cand in ("fixtures/causal_records_7b.json",
                     "/tmp/causal_records_7b.json"):
            import os
            if os.path.exists(cand):
                path = cand
                break
        else:
            path = "fixtures/causal_records_7b.json"
    with open(path) as f:
        data = json.load(f)
    records=[]
    for r in data["records"]:
        r=dict(r)
        if r.get("condition")=="set_top":
            r["condition"]="feature_set"
        records.append(r)
    return records, data

def to_scoring_records(records, features=(15589, 6606, 2071, 15056, 7044)):
    """Convert producer causal records to scoring records."""
    by = {}
    for r in records:
        by[(r["item_id"], r["arm"], r["condition"])] = r

    item_ids = sorted({r["item_id"] for r in records},
                      key=lambda x: int(x))
    scoring = []

    for item_id in item_ids:
        suff_set = by[(item_id, "sufficiency", "feature_set")]
        nec_set = by[(item_id, "necessity", "feature_set")]

        scoring.append({
            "item_id": item_id,
            "family_id": suff_set.get("family_id"),
            "baseline": suff_set["metric_before"],
            "circuit_only": suff_set["metric_after"],
            "full": nec_set["metric_before"],
            "circuit_removed": nec_set["metric_after"],
            "without_component": {},
            "baseline_gap": suff_set.get("baseline_gap"),
            "sufficiency_delta": suff_set["delta"],
            "necessity_delta": nec_set["delta"],
            "random_sufficiency_delta": by[
                (item_id, "sufficiency", "random_k")
            ]["delta"],
            "random_necessity_delta": by[
                (item_id, "necessity", "random_k")
            ]["delta"],
        })

    return scoring

def summarise(records):
    """Mean delta by arm x condition, plus random-control comparison."""
    groups = defaultdict(list)
    for r in records:
        groups[(r["arm"], r["condition"])].append(r["delta"])

    summary = {
        f"{arm}/{cond}": {
            "n": len(vals),
            "mean_delta": _mean(vals),
        }
        for (arm, cond), vals in sorted(groups.items())
    }

    for arm in ("sufficiency", "necessity"):
        top = summary.get(f"{arm}/feature_set", {}).get("mean_delta")
        rand = summary.get(f"{arm}/random_k", {}).get("mean_delta")
        if top is not None and rand is not None:
            summary[f"{arm}/feature_set_minus_random_k"] = top - rand

    return summary
