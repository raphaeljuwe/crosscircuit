import json, math, os, random
def clustered_ci(rows, value="delta", cluster="family_id", seed=0, n=1000):
    groups = {}
    for r in rows:
        groups.setdefault(r.get(cluster) or r["item_id"], []).append(float(r[value]))
    keys = list(groups)
    if not keys:
        return {"mean": None, "ci95": None, "status": "NOT MEASURED"}
    means = [sum(groups[k]) / len(groups[k]) for k in keys]
    rng = random.Random(seed); boots = []
    for _ in range(n):
        sample = [rng.choice(means) for _ in keys]
        boots.append(sum(sample) / len(sample))
    boots.sort()
    return {"mean": sum(means) / len(means),
            "ci95": [boots[int(0.025 * n)], boots[int(0.975 * n)]],
            "n_clusters": len(keys)}
def six_pillars(records, ev=None, norm_ok=None, minimality=None):
    def status(ok):
        return "NOT MEASURED" if ok is None else ("PASS" if ok else "FAIL")
    conds = {r["condition"] for r in records}
    return {
        "causal_patching": status("feature_set" in conds),
        "ablation": status(any(c.startswith("without_") for c in conds)),
        "stability": "NOT MEASURED", "robustness": "NOT MEASURED",
        "baselines": status(norm_ok), "generalization": "NOT MEASURED",
        "sae_ev": status(None if ev is None else ev >= 0.5),
        "minimality": status(None if minimality is None else minimality > 0)}
def recover_selection_ids(paths, evaluation_ids):
    for path in paths:
        if os.path.exists(path):
            data = json.load(open(path))
            ids = data.get("discovery_ids") or data.get("selection_ids")
            if ids:
                return {"status": "NEW_MANIFEST_NOT_HISTORICAL", "source": path, "selection_ids": ids,
                        "overlap": sorted(set(map(str, ids)) & set(map(str, evaluation_ids)))}
    return {"status": "NOT RECOVERED", "selection_ids": None, "overlap": None}
def audit(causal_records, manifest_path, sae_quality_path=None):
    records = json.load(open(causal_records))["records"]
    manifest = json.load(open(manifest_path))
    ev = None
    if sae_quality_path and os.path.exists(sae_quality_path):
        q = json.load(open(sae_quality_path))
        ev = q[0].get("explained_variance") if isinstance(q, list) else q.get("explained_variance")
    suff = [r for r in records if r["arm"] == "sufficiency" and r["condition"] == "feature_set"]
    return {"n_items": len({r["item_id"] for r in records}),
            "sufficiency_ci": clustered_ci(suff),
            "pillars": six_pillars(records, ev=ev, norm_ok=False),
            "selection": recover_selection_ids([manifest_path], manifest["evaluation_ids"]),
            "verdict": "INCONCLUSIVE" if ev is None else "CHECK_GATE"}
