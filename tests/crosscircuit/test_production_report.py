import json,pathlib,pytest
from crosscircuit.report import build_report
A="../rest-mechinterp/heldout_bundle"; P="../rest-mechinterp/research_paper/data"
def test_report(tmp_path):
 r=build_report(A,P,tmp_path); assert r["verdict"]=="INCONCLUSIVE"
 assert r["sae"]["norm_gate_passed"] is False and r["atp"]["layer_profile"]=="NOT_MEASURED"
 assert (tmp_path/"report.md").exists()
def test_missing(tmp_path):
 with pytest.raises(ValueError): build_report(tmp_path,P,tmp_path/"o")
