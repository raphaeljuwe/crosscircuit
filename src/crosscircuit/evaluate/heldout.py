import math
from collections import defaultdict
REQUIRED=[("sufficiency","feature_set"),("necessity","feature_set"),
 ("sufficiency","wrong_item"),("sufficiency","norm_matched_random"),
 ("necessity","wrong_item"),("necessity","norm_matched_random")]
def _stats(vals):
    n=len(vals)
    if n==0: return {"n":0,"mean":None,"t":None}
    m=sum(vals)/n
    sd=math.sqrt(sum((v-m)**2 for v in vals)/(n-1)) if n>1 else 0.0
    return {"n":n,"mean":m,"t":(m/(sd/math.sqrt(n)) if sd else None)}
def heldout_validation(circuit,causal_records,required=REQUIRED):
    sel=set(map(str,circuit.selection_item_ids)); ev=set(map(str,circuit.evaluation_item_ids))
    known=bool(sel) and circuit.provenance.get("selection_item_ids_known",bool(sel))
    overlap=sel&ev
    by={}; duplicates=[]
    for r in causal_records:
        k=(str(r["item_id"]),r["arm"],r["condition"])
        if k in by: duplicates.append(k)
        by[k]=float(r["delta"])
    groups=defaultdict(list)
    for (i,a,c),d in by.items():
        if i in ev: groups[(a,c)].append(d)
    summary={f"{a}/{c}":_stats(v) for (a,c),v in sorted(groups.items())}
    for arm,cond in [("sufficiency","wrong_item"),("sufficiency","norm_matched_random"),
                     ("necessity","wrong_item"),("necessity","norm_matched_random")]:
        paired=[by[(i,arm,"feature_set")]-by[(i,arm,cond)] for i in ev
                if (i,arm,"feature_set") in by and (i,arm,cond) in by]
        if paired: summary[f"{arm}/feature_set_minus_{cond}_paired"]=_stats(paired)
    missing={f"{a}/{c}":sorted(i for i in ev if (i,a,c) not in by) for a,c in required}
    complete=all(not v for v in missing.values()) and not duplicates and bool(ev)
    matched=len({i for i,a,c in by}&ev)
    if not known or overlap: claim="NOT_HELDOUT"
    elif complete: claim="HELDOUT"
    else: claim="INCOMPLETE"
    return {"claim":claim,"selection_known":known,"n_selection":len(sel),
        "n_evaluation":len(ev),"overlap":sorted(overlap),"n_matched":matched,
        "complete":complete,"missing":missing,"duplicates":[list(d) for d in duplicates],
        "summary":summary}
