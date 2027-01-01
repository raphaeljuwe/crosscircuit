import hashlib, json
from collections import defaultdict
from ..circuit import CircuitArtifact, Component

def load_atp_records(path):
    return [json.loads(l) for l in open(path) if l.strip()]

def split_items(item_ids, heldout_frac=0.3, seed="day3"):
    """Deterministic disjoint selection/heldout split by hashed id."""
    sel, held = [], []
    for i in sorted(set(map(str, item_ids))):
        h = int(hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        (held if h < heldout_frac else sel).append(i)
    assert not (set(sel) & set(held)), "split overlap"
    return sel, held

def discover_from_atp(records, model, top_sites=5, heldout_frac=0.3,
                      sae_features=None, sae_site=None):
    """Aggregate real cross-modal AtP over selection items only.
    Held-out items never influence site ranking."""
    all_ids = [r["item_id"] for r in records]
    sel, held = split_items(all_ids, heldout_frac)
    sel_set = set(sel)
    agg = defaultdict(list)
    for r in records:
        if str(r["item_id"]) in sel_set:
            agg[(r["kind"], int(r["layer_idx"]))].append(abs(float(r["atp_score"])))
    if not agg:
        raise ValueError("no AtP records on selection items")
    ranked = sorted(agg.items(), key=lambda kv: sum(kv[1])/len(kv[1]), reverse=True)
    components, scores = [], {}
    for (kind, layer), vals in ranked[:top_sites]:
        c = Component(kind, layer=layer, site=kind)
        components.append(c); scores[c.key()] = sum(vals)/len(vals)
    if sae_features and sae_site:
        kind, layer = sae_site
        for idx in sae_features:
            c = Component("sae_feature", layer=layer, site=kind, index=int(idx))
            components.append(c); scores[c.key()] = scores.get(f"{kind}:{kind}:{layer}:None", 0.0)
    return CircuitArtifact(
        model=model, task="rest", method="cross-modal-atp+sae",
        components=components, scores=scores,
        selection_item_ids=sel, evaluation_item_ids=held,
        provenance={"source": "per_item.jsonl", "n_records": len(records),
                    "selection_item_ids_known": True,
                    "heldout_frac": heldout_frac,
                    "ranked_sites": [[k, l, sum(v)/len(v)] for (k, l), v in ranked]})
