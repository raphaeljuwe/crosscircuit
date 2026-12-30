MATURITY="experimental: structural zeroing built+tested on tiny model; not validated on VLM"
def mask_spec(circuit):
    keep=[c.key() for c in circuit.components]
    return {"keep":keep,"mask_non_circuit":True,"reloadable":False,"note":"mask only; do not export as pruned checkpoint"}

def zero_out(model, protected=(), fraction=0.5):
    """Structural pruning: zero smallest-magnitude weights in Linear
    modules whose name contains no protected substring. Returns report."""
    import torch
    report = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and not any(p in name for p in protected):
            w = mod.weight.data
            k = int(w.numel() * fraction)
            if k:
                thresh = w.abs().flatten().kthvalue(k).values
                mask = w.abs() > thresh
                w.mul_(mask)
                report[name] = {"zeroed": int((~mask).sum()), "total": w.numel()}
    return report
