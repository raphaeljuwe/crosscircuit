MATURITY="interface: rank-one edit math; ROME/MEMIT parity is roadmap"
def rank_one_delta(key,old_value,new_value):
    """delta W = (new-old) outer(key)/||key||^2, pure python lists."""
    denom=sum(k*k for k in key)
    if denom==0: raise ValueError("zero key")
    diff=[n-o for n,o in zip(new_value,old_value)]
    return [[d*k/denom for k in key] for d in diff]
