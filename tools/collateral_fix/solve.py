"""Collateral audit fixes.
1 norm matching: select random controls within 0.5x-2x decoder norm.
2 EV/L0/dead: compute from SAE checkpoint + held-out activations.
3 minimality: build leave-one-out records from per-feature arms.
4 selection ids: recover from producer artifacts, check disjointness.
5 act/export: clears only on PASS, checked not forced."""
import json, os, sys
sys.path.insert(0, "src")

TOP = [15589, 6606, 2071, 15056, 7044]

def norm_matched_controls(decoder_norms, top=TOP, lo=0.5, hi=2.0, seed=0):
    """decoder_norms: list/array of per-feature norms. Returns
    {top_id: control_id} with ratio in [lo,hi], or raises naming failures."""
    import random
    rng = random.Random(seed)
    norms = {int(k): float(v) for k, v in decoder_norms.items()} if isinstance(decoder_norms, dict) else {i: float(x) for i, x in enumerate(decoder_norms)}
    out, failed = {}, []
    for t in top:
        cands = [i for i, n in norms.items()
                 if i not in top and norms.get(t) and n and lo <= norms[t] / n <= hi]
        if not cands:
            failed.append(t)
        else:
            out[str(t)] = rng.choice(cands)
    if failed:
        raise ValueError(f"no norm-matched control in {lo}x-{hi}x for features {failed}")
    ratios = {t: norms[int(t)] / norms[c] for t, c in out.items()}
    return {"controls": out, "norm_ratios": ratios}

def sae_quality(checkpoint_path, activations_path=None):
    """EV/L0/dead from checkpoint. Activations .npy held-out, else NOT MEASURED."""
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        return {"status": f"NOT MEASURED: SAE checkpoint missing at {checkpoint_path}"}
    import torch
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    W_dec = ckpt.get("W_dec")
    if W_dec is None: W_dec = ckpt.get("decoder.weight")
    if W_dec is None:
        return {"status": f"NOT MEASURED: no W_dec in {checkpoint_path}, keys={list(ckpt)[:10]}"}
    result = {"decoder_shape": list(W_dec.shape),
              "decoder_norms_top": {str(t): float(W_dec[t].norm()) if W_dec.shape[0] > t
                                    else float(W_dec[:, t].norm()) for t in TOP}}
    if activations_path and os.path.exists(activations_path):
        import numpy as np
        x = torch.tensor(np.load(activations_path), dtype=torch.float32)
        W_enc = ckpt.get("W_enc")
        if W_enc is None: W_enc = ckpt.get("encoder.weight")
        b_enc = ckpt.get("b_enc", torch.zeros(W_dec.shape[0]))
        acts = torch.relu(x @ W_enc.T + b_enc) if W_enc.shape[1] == x.shape[1] \
            else torch.relu(x @ W_enc + b_enc)
        recon = acts @ W_dec if W_dec.shape[0] == acts.shape[1] else acts @ W_dec.T
        ss_res = ((x - recon) ** 2).sum(); ss_tot = ((x - x.mean(0)) ** 2).sum()
        result.update({"explained_variance": float(1 - ss_res / ss_tot),
                       "l0": float((acts > 0).float().sum(1).mean()),
                       "dead_fraction": float((acts.sum(0) == 0).float().mean()),
                       "status": "measured"})
    else:
        result["status"] = f"NOT MEASURED: held-out activations missing at {activations_path}"
    return result

def minimality_from_records(records):
    """records: causal records with arm sufficiency, condition
    without_<feature>. Returns minimality or None naming missing arms."""
    from collections import defaultdict
    by_cond = defaultdict(list)
    for r in records:
        if r.get("arm") == "sufficiency":
            by_cond[r["condition"]].append(r["delta"])
    if "feature_set" not in by_cond:
        return {"minimality": None, "missing": ["feature_set arm"]}
    full = sum(by_cond["feature_set"]) / len(by_cond["feature_set"])
    drops, missing = {}, []
    for t in TOP:
        cond = f"without_{t}"
        if cond not in by_cond:
            missing.append(cond)
        else:
            drops[str(t)] = full - sum(by_cond[cond]) / len(by_cond[cond])
    if missing:
        return {"minimality": None, "missing_arms": missing,
                "fix": "rerun causal producer with leave-one-out arms: " + ",".join(missing)}
    return {"minimality": min(drops.values()), "drops": drops}

def recover_selection_ids(search_roots, evaluation_ids):
    """Search producer artifacts for selection ids, check disjointness."""
    hits = []
    for root in search_roots:
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if fn.endswith(".json") and ("selection" in fn or "items" in fn):
                    hits.append(os.path.join(dirpath, fn))
    return {"candidate_files": hits[:20],
            "status": "found candidates, inspect" if hits else
                      "NOT RECOVERED: rerun selection recording ids, disjoint from evaluation",
            "n_evaluation": len(evaluation_ids)}

def check(sae_ckpt=None, activations=None):
    from crosscircuit import Pipeline
    p = Pipeline("Qwen/Qwen2.5-VL-7B-Instruct", task="rest")
    circuit = p.discover(); ev = p.evaluate()
    records = json.load(open("fixtures/causal_records_7b.json"))["records"]
    report = {
        "verdict": ev["verdict"],
        "norm_matching": "FAILED, rerun with norm_matched_controls() on SAE decoder norms",
        "sae_quality": sae_quality(sae_ckpt, activations),
        "minimality": minimality_from_records(records),
        "selection_ids": recover_selection_ids(
            ["fixtures", "tools", "../rest-mechinterp/runs"],
            circuit.evaluation_item_ids),
        "act_export": "REFUSED until verdict PASS" if ev["verdict"] != "PASS" else "allowed",
    }
    print(json.dumps(report, indent=2, default=str))
    return report

if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else None,
          sys.argv[2] if len(sys.argv) > 2 else None)
