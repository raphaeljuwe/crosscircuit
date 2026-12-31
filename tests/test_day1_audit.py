import sys
sys.path.insert(0, "src"); sys.path.insert(0, "tools/collateral_fix")
from crosscircuit.tasks.rest import RestTask
from solve import norm_matched_controls, minimality_from_records
def test_mock_cannot_export(): assert not RestTask().can_export("PASS")
def test_real_not_measured(): assert RestTask(mode="real").metrics()["RER"] is None
def test_overlap_unknown(): assert RestTask(mode="real").overlap() is None
def test_disjoint():
    t = RestTask(mode="real", manifest={"discovery_ids": [1, 2], "evaluation_ids": [3, 4]})
    assert t.overlap() == []
def test_norm_dict():
    r = norm_matched_controls({15589:10,6606:10,2071:10,15056:10,7044:10,1:9,2:11,3:10,4:10,5:10})
    assert all(0.5 <= v <= 2 for v in r["norm_ratios"].values())
def test_minimality_missing():
    r = minimality_from_records([{"arm":"sufficiency","condition":"feature_set","delta":1.0}])
    assert r["minimality"] is None and len(r["missing_arms"]) == 5
