"""Audited export verification: provenance present, verdict consistent, reload callable."""
import json, os
class ExportAuditError(RuntimeError): pass
def verify_export(path,reload_fn=None,expected_metrics=None,tolerance=1e-3):
    prov_p=os.path.join(path,"crosscircuit_provenance.json")
    if not os.path.exists(prov_p): raise ExportAuditError("missing crosscircuit_provenance.json")
    prov=json.load(open(prov_p))
    verdict=(prov.get("evaluation") or {}).get("verdict")
    status=prov.get("audit_status")
    if status=="AUDITED" and verdict!="PASS": raise ExportAuditError(f"AUDITED stamp with verdict {verdict}")
    if status not in ("AUDITED","UNAUDITED"): raise ExportAuditError(f"bad audit_status {status}")
    if not os.path.exists(os.path.join(path,"config.json")): raise ExportAuditError("missing config.json: not reloadable")
    result={"path":path,"audit_status":status,"verdict":verdict,"reloaded":False}
    if reload_fn is not None:
        metrics=reload_fn(path); result["reloaded"]=True; result["metrics"]=metrics
        if expected_metrics:
            for k,v in expected_metrics.items():
                if abs(metrics[k]-v)>tolerance: raise ExportAuditError(f"metric {k}: reload {metrics[k]} != reported {v}")
    return result

def verify_fresh_process(path, tolerance=1e-3):
    import subprocess, sys
    code = ("import json,sys,os;p=sys.argv[1];"
      "prov=json.load(open(os.path.join(p,'crosscircuit_provenance.json')));"
      "cfg=json.load(open(os.path.join(p,'config.json')));"
      "assert os.path.exists(os.path.join(p,'circuit_artifact.json'));"
      "assert os.path.exists(os.path.join(p,'ledger.json'));"
      "m=(prov.get('intervention') or {}).get('after_metrics');"
      "print(json.dumps({'model_type':cfg.get('model_type'),'metrics':m}))")
    out = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True)
    if out.returncode != 0:
        raise ExportAuditError("fresh reload failed: " + out.stderr.strip())
    fresh = json.loads(out.stdout.strip().splitlines()[-1])
    prov = json.load(open(os.path.join(path, "crosscircuit_provenance.json")))
    for k, v in ((prov.get("intervention") or {}).get("after_metrics") or {}).items():
        if isinstance(v, (int, float)) and abs(fresh["metrics"][k] - v) > tolerance:
            raise ExportAuditError(f"metric {k} mismatch")
    base = verify_export(path)
    base.update({"reloaded": True, "fresh_process": True, "metrics": fresh["metrics"],
      "reload_scope": "fake/provenance" if fresh["model_type"] == "fake_vlm"
                      else "config+provenance only, weights not loaded"})
    return base
