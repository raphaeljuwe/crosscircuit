# Improvement 2: SAE feature discovery at the localized site.
# Norm-matched controls are created during discovery, not during evaluation.

def norm_ratios(top_norms, matched_norms):
    return {
        str(k): top_norms[k] / matched_norms[k]
        for k in top_norms
        if matched_norms.get(k)
    }

def norm_gate(ratios, lo=0.5, hi=2.0):
    bad = {k: v for k, v in ratios.items() if not (lo <= v <= hi)}
    return (not bad), bad