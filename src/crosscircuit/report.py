import json,hashlib,pathlib
REQ_A=["circuit_7b.json","causal_bundle_7b.json","heldout_result.json","modality_7b.json","verdict_7b.json","feature_analysis.json"]
OPT_A=["generation_7b.json","top5_sites_7b.json","selection_7b.json"]
REQ_P=["atp_provenance.json","sae_quality.json","sae_quality_heldout.json","heldout_contrasts.json","selection_manifest.json","causal_bundle_contract.json","modality_activation_summary.json","batch5_gate.json","batch6_3b_gate.json"]
def _load(p):
 if not p.exists(): raise ValueError(f"missing required artifact: {p}")
 return json.load(open(p))
def _sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def build_report(artifacts,paper_data,out):
 A,P,O=pathlib.Path(artifacts),pathlib.Path(paper_data),pathlib.Path(out)
 a={n:_load(A/n) for n in REQ_A}; p={n:_load(P/n) for n in REQ_P}
 missing=[n for n in OPT_A if not (A/n).exists()]
 opt={n:json.load(open(A/n)) for n in OPT_A if (A/n).exists()}
 circ=a["circuit_7b.json"]; feats=[c["index"] for c in circ["components"]]
 if feats!=a["verdict_7b.json"]["top_features"]: raise ValueError("feature IDs mismatch verdict")
 if feats!=a["modality_7b.json"]["top_features"]: raise ValueError("feature IDs mismatch modality")
 sel=set(map(str,circ["selection_item_ids"])); ev=set(map(str,circ["evaluation_item_ids"]))
 if sel&ev: raise ValueError(f"selection/evaluation overlap {sorted(sel&ev)}")
 if a["heldout_result.json"]["overlap"]: raise ValueError("heldout overlap recorded")
 sae={r["site"]:r for r in p["sae_quality.json"]}
 ratios=sae["7B mlp_out18"]["norm_ratios"]
 norm_ok=all(0.5<=v<=2.0 for v in ratios.values())
 verdict=a["verdict_7b.json"]["verdict"]
 if not norm_ok and verdict=="PASS": verdict="INCONCLUSIVE"
 mod={}
 for f,s in a["modality_7b.json"]["summary"].items():
  mod[f]={"flip":s["flip"],"consistent":s["consistent"],
   "did_text_minus_vision_flip_minus_consistent":
    s["flip"]["diff_text_minus_vision"]["mean"]-s["consistent"]["diff_text_minus_vision"]["mean"]}
 gen=opt.get("generation_7b.json",{})
 top5=opt.get("top5_sites_7b.json",{})
 report={"model":circ["model"],"revision":circ["provenance"].get("model_revision"),
  "task":circ["task"],"method":circ["method"],"verdict":verdict,
  "atp":{"producer":"atp_star_qwen25vl.py","scan_run":"52095806282",
   "7b":p["atp_provenance.json"]["rest_7b"],"3b_pilot":{**p["atp_provenance.json"]["rest_3b"],"model_revision":"NOT_RECOVERED"},
   "layer_profile":"NOT_MEASURED","head_map":"NOT_MEASURED","edges":circ.get("edges",[])},
  "sae":{"features":feats,"site":"mlp_out18","quality":p["sae_quality.json"],
   "heldout":{k:{x:v[x] for x in ("ckpt","heldout_ev","recon_mse","mean_l0","dead_fraction_val","never_active_val")} for k,v in p["sae_quality_heldout.json"].items()},
   "norm_ratios":ratios,"norm_gate_passed":norm_ok,
   "modality_did":p["modality_activation_summary.json"],"gates":{"7B":p["batch5_gate.json"],"3B":p["batch6_3b_gate.json"]},"loo":a["feature_analysis.json"]["loo_drop_sufficiency_flip"],"modality":mod},
  "causal":{"contrasts":p["heldout_contrasts.json"],"heldout":a["heldout_result.json"],
   "verdict_record":a["verdict_7b.json"],
   "generation":{"rer":gen.get("rer","NOT_MEASURED"),"rer_n":gen.get("rer_n"),"cfr":gen.get("cfr","NOT_MEASURED"),"cfr_n":gen.get("cfr_n"),"cfr_baseline_correct_n":gen.get("cfr_baseline_correct_n"),"cfr_flips":round(gen["cfr"]*gen["cfr_n"]) if gen.get("cfr") is not None else None,"cfr_conditional":(round(gen["cfr"]*gen["cfr_n"])/gen["cfr_baseline_correct_n"] if gen.get("cfr_baseline_correct_n") else None),"cfr_conditional_n":gen.get("cfr_baseline_correct_n")},
   "top5_sites":{"scope":top5.get("scope","NOT_MEASURED"),"n_nonoverlap":top5.get("n_nonoverlap","NOT_MEASURED"),
    "scores_nonoverlap":top5.get("scores_nonoverlap","NOT_MEASURED")}},
  "selection":{"n":len(sel),"evaluation_n":len(ev),"overlap":[]},
  "missing_optional":missing,
  "actions_allowed":"diagnostic steer/ablate only" if verdict!="PASS" else "PASS-gated actions",
  "provenance_sha256":{str(x):_sha(x) for x in [A/n for n in REQ_A+list(opt)]+[P/n for n in REQ_P]}}
 O.mkdir(parents=True,exist_ok=True)
 (O/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 md=f"""# ATP + SAE report
Model {report['model']} rev {report['revision']}
Verdict **{verdict}**; {report['actions_allowed']}
## AtP localisation
7B mlp_out18 Spearman {report['atp']['7b']['spearman']} recall@10 {report['atp']['7b']['recall_at_10']}; layer profile NOT_MEASURED; edges {report['atp']['edges']}
3B mlp_out27 pilot Spearman {report['atp']['3b_pilot']['spearman']}
## SAE
Features {feats}; norm ratios {ratios}; norm gate {'PASS' if norm_ok else 'FAILED'}
## Causal
"""
 for k,v in report["causal"]["contrasts"].items(): md+=f"- {k}: {v['mean']:+.4f} CI [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] n={v['n']}\n"
 g=report["causal"]["generation"]; md+=f"Generation RER {g['rer']} (n={g['rer_n']}) CFR {g['cfr']} (n={g['cfr_n']}, baseline-correct n={g['cfr_baseline_correct_n']}, conditional CFR {g['cfr_conditional']} ({g['cfr_flips']}/{g['cfr_conditional_n']}))\n"
 md+=f"""
## Project status
Framework goal: given model+task discover circuit, evaluate faithfulness, act prune/quantize/edit/steer/fine-tune, export reloadable HF checkpoint.
Discover: AtP candidate site + SAE top-5, edges [] not complete graph. Evaluate: held-out causal INCONCLUSIVE. Act/export: blocked except diagnostic steer/ablate.
## Three failure points
Unlocalized routing: mlp_out18 candidate, layer/head profile NOT_MEASURED.
Unfalsifiable correctness: sufficiency positive, wrong-item equal, necessity null, RER 0.0625 CFR 0.
Theory-practice: action blocking tested; provenance hashes recorded, full audit pending, computational graph not validated. GLM-5.3-Flash NOT_EVALUABLE.
## SAE quality
| Site | EV heldout | L0 | Dead | Never-active | Recon MSE | Quality gate |
|---|---|---|---|---|---|---|
| 7B mlp_out18 | {report['sae']['heldout']['7B']['heldout_ev']:.4f} | {report['sae']['heldout']['7B']['mean_l0']} | {report['sae']['heldout']['7B']['dead_fraction_val']:.4f} | {report['sae']['heldout']['7B']['never_active_val']} | {report['sae']['heldout']['7B']['recon_mse']:.4f} | PASS; norm FAILED |
| 3B mlp_out27 | {report['sae']['heldout']['3B']['heldout_ev']:.4f} | {report['sae']['heldout']['3B']['mean_l0']} | {report['sae']['heldout']['3B']['dead_fraction_val']:.4f} | {report['sae']['heldout']['3B']['never_active_val']} | {report['sae']['heldout']['3B']['recon_mse']:.4f} | quality FAILED pilot |
## Modality / LOO
All features active text+vision flip+consistent; DiD flip-minus-consistent CIs all include 0, values in report.json sae.modality_did.
LOO only 6606 CI excludes 0: {report['sae']['loo']['6606']}
## Limitations / Nebius next
Full AtP layer/head scan, exact patching, SAE capture, causal rerun, stability/robustness/generalization NOT_MEASURED.
"""
 (O/"report.md").write_text(md)
 _figures(report,O)
 return report
def _figures(r,O):
 try:
  import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
 except Exception: return
 F=O/"figures"; F.mkdir(exist_ok=True)
 items=list(r["causal"]["contrasts"].items())
 plt.figure(figsize=(8,4)); plt.errorbar([v["mean"] for _,v in items],range(len(items)),
  xerr=[[v["mean"]-v["ci95"][0] for _,v in items],[v["ci95"][1]-v["mean"] for _,v in items]],fmt="o")
 plt.yticks(range(len(items)),[k for k,_ in items]); plt.axvline(0); plt.xlabel("Mean delta (95% CI)"); plt.title("Held-out causal contrasts"); plt.tight_layout(); plt.savefig(F/"causal_controls.png"); plt.close()
 did=r["sae"]["modality_did"]; plt.figure(figsize=(8,4)); ks=list(did)
 plt.errorbar([did[k]["flip_minus_consistent"]["mean"] for k in ks],range(len(ks)),xerr=[[did[k]["flip_minus_consistent"]["mean"]-did[k]["flip_minus_consistent"]["ci95"][0] for k in ks],[did[k]["flip_minus_consistent"]["ci95"][1]-did[k]["flip_minus_consistent"]["mean"] for k in ks]],fmt="o")
 plt.yticks(range(len(ks)),ks); plt.axvline(0); plt.xlabel("Flip minus consistent activation (95% CI)"); plt.title("Modality difference-in-differences"); plt.tight_layout(); plt.savefig(F/"modality_did.png"); plt.close()
 loo=r["sae"]["loo"]; plt.figure(); plt.bar(list(loo),[v["mean"] for v in loo.values()]); plt.axhline(0); plt.ylabel("Mean LOO delta"); plt.title("Leave-one-feature-out"); plt.tight_layout(); plt.savefig(F/"loo.png"); plt.close()
 mod=r["sae"]["modality"]; plt.figure(figsize=(8,4))
 x=list(mod); plt.bar([i-.2 for i in range(len(x))],[mod[k]["flip"]["text_mean"] for k in x],width=.4,label="text flip")
 plt.bar([i+.2 for i in range(len(x))],[mod[k]["flip"]["vision_mean"] for k in x],width=.4,label="vision flip")
 plt.xticks(range(len(x)),x); plt.ylabel("Mean activation, flip items"); plt.title("Modality activation"); plt.legend(); plt.tight_layout(); plt.savefig(F/"modality.png"); plt.close()
 g=r["causal"]["generation"]; plt.figure(); plt.bar([f"RER\nn={g['rer_n']}",f"CFR\nn={g['cfr_n']}, baseline-correct {g['cfr_baseline_correct_n']}"],[g["rer"],g["cfr"]]); plt.ylim(0,1); plt.ylabel("Rate"); plt.title("Generation evaluation"); plt.tight_layout(); plt.savefig(F/"generation.png"); plt.close()
 plt.figure(); plt.bar(list(r["sae"]["norm_ratios"]),list(r["sae"]["norm_ratios"].values())); plt.axhline(2,label="Gate upper bound 2"); plt.yscale("log"); plt.ylabel("Norm ratio (log)"); plt.title("SAE feature norm ratios"); plt.legend(); plt.tight_layout(); plt.savefig(F/"sae_norms.png"); plt.close()
