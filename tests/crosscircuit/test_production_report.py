import json,pathlib,pytest
from crosscircuit.report import build_report
A="../rest-mechinterp/heldout_bundle"; P="../rest-mechinterp/research_paper/data"
def test_report(tmp_path):
 r=build_report(A,P,tmp_path); assert r["verdict"]=="INCONCLUSIVE"
 assert r["sae"]["norm_gate_passed"] is False and r["atp"]["layer_profile"]=="NOT_MEASURED"
 assert (tmp_path/"report.md").exists()
def test_missing(tmp_path):
 with pytest.raises(ValueError): build_report(tmp_path,P,tmp_path/"o")

def test_figures_and_gates(tmp_path):
 r=build_report(A,P,tmp_path)
 assert len(list((tmp_path/"figures").glob("*.png")))>=6
 assert r["sae"]["gates"]["7B"]["passed"] and not r["sae"]["gates"]["3B"]["passed"]
 assert all(v["flip_minus_consistent"]["ci95"][0]<=0<=v["flip_minus_consistent"]["ci95"][1] for v in r["sae"]["modality_did"].values())
