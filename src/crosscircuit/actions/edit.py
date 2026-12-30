MATURITY="experimental: rank-one edit applied+tested on tiny model; ROME/MEMIT parity is roadmap"
def rank_one_delta(key,old_value,new_value):
    """delta W = (new-old) outer(key)/||key||^2, pure python lists."""
    denom=sum(k*k for k in key)
    if denom==0: raise ValueError("zero key")
    diff=[n-o for n,o in zip(new_value,old_value)]
    return [[d*k/denom for k in key] for d in diff]

def apply_rank_one(module, key, old_value, new_value):
    """Apply rank-one delta to a torch Linear weight in place."""
    import torch
    delta = torch.tensor(rank_one_delta(list(key), list(old_value), list(new_value)),
                         dtype=module.weight.dtype)
    with torch.no_grad():
        module.weight.add_(delta.to(module.weight.device))
    return {"delta_norm": float(delta.norm())}
