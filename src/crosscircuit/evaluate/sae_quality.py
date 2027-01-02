import json

SITES = [
    {"site": "7B mlp_out18", "model": "Qwen2.5-VL-7B", "layer": 18,
     "norm_ratios": {"15589": 145.4, "6606": 207.0, "2071": 3.0,
                     "15056": 13.4, "7044": 217.8}},
    {"site": "3B mlp_out27", "model": "Qwen2.5-VL-3B", "layer": 27,
     "norm_ratios": {}},
]

def norm_ratio_ok(ratios, lo=0.5, hi=2.0):
    return bool(ratios) and all(lo <= v <= hi for v in ratios.values())

def quality_report(sites=SITES, checkpoints=None):
    checkpoints = checkpoints or {}
    rows = []
    for s in sites:
        ckpt = checkpoints.get(s["site"])
        rows.append({
            **s,
            "explained_variance": ckpt.get("ev") if ckpt else None,
            "l0": ckpt.get("l0") if ckpt else None,
            "dead_fraction": ckpt.get("dead_fraction") if ckpt else None,
            "recon_behaviour_gap": ckpt.get("recon_gap") if ckpt else None,
            "max_decoder_cosine_topk": ckpt.get("max_cosine") if ckpt else None,
            "norm_matching_ok": (norm_ratio_ok(s["norm_ratios"])
                                 if s["norm_ratios"] else None),
            "status": "measured" if ckpt else "NOT MEASURED: no local SAE checkpoint",
        })
    return rows

def cap_verdict(verdict, norm_ratios, explained_variance):
    reasons = []
    if not norm_ratio_ok(norm_ratios or {}):
        reasons.append("norm ratio outside 0.5x-2x or unreported")
    if explained_variance is None:
        reasons.append("explained variance unreported")
    if reasons and verdict == "PASS":
        return "INCONCLUSIVE", reasons
    return verdict, reasons

def to_markdown(rows):
    def fmt(v):
        return "NOT MEASURED" if v is None else f"{v:.4g}"
    lines = [
        "| Site | EV | L0 | Dead frac | Recon gap | Max decoder cos | Norm match |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['site']} | {fmt(r['explained_variance'])} | {fmt(r['l0'])} "
            f"| {fmt(r['dead_fraction'])} | {fmt(r['recon_behaviour_gap'])} "
            f"| {fmt(r['max_decoder_cosine_topk'])} "
            f"| {'ok' if r['norm_matching_ok'] else 'FAILED' if r['norm_matching_ok'] is False else 'NOT MEASURED'} |")
    lines += ["", "Per-feature norm ratios (top vs matched):", ""]
    for r in rows:
        if r["norm_ratios"]:
            lines += [f"- {r['site']} feature {k}: {v}x"
                      for k, v in r["norm_ratios"].items()]
        else:
            lines.append(f"- {r['site']}: NOT MEASURED")
    return "\n".join(lines) + "\n"

if __name__ == "__main__":
    rows = quality_report()
    json.dump(rows, open("sae_quality.json", "w"), indent=2)
    md = to_markdown(rows)
    open("docs/sae_quality.md", "w").write("# SAE quality\n\n" + md)
    print(md)

def quality_from_frozen(path):
 rows=json.load(open(path)); out=[]
 for r in rows:
  out.append({**r,"explained_variance":r.get("explained_variance"),
   "status":"measured frozen artifact"})
 return out
