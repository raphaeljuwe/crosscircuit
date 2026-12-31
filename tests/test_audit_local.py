import sys; sys.path.insert(0, "src")
from crosscircuit.evaluate.audit import clustered_ci, six_pillars, recover_selection_ids
from crosscircuit.tasks.rest_real import make_manifest, validate_manifest
def test_ci():
    r = clustered_ci([{"item_id": i, "family_id": i // 2, "delta": 1.0} for i in range(10)])
    assert r["mean"] == 1.0 and r["n_clusters"] == 5
def test_pillars_not_measured():
    p = six_pillars([{"condition": "feature_set"}])
    assert p["sae_ev"] == "NOT MEASURED" and p["ablation"] == "FAIL"
def test_recover_missing():
    assert recover_selection_ids(["nope.json"], [1])["overlap"] is None
def test_manifest_disjoint():
    items = [{"item_id": str(i), "group": "flip" if i < 4 else "consistent"} for i in range(8)]
    m = make_manifest(items); assert validate_manifest(m, items)["overlap"] == 0
