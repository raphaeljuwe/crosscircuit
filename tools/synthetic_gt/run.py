
"""Synthetic ground-truth validation. Known truth by construction.
Claims: true / magnitude-confounded / selection-circular / null-clustered.
Verdict rules mirror mi_eval: paired effect vs random_k, family-clustered
inference, norm-ratio gate 0.5-2x, selection-overlap gate."""
import json, math, random, statistics
random.seed(7)
def tstat(xs):
    if len(xs)<2: return 0.0
    sd=statistics.pstdev(xs)
    return statistics.mean(xs)/(sd/math.sqrt(len(xs))) if sd else 0.0
def make(nfam=20,per=5,effect=0.05,rand=0.0,fam_sd=0.01,item_sd=0.05):
    rows=[]
    for f in range(nfam):
        fe=random.gauss(0,fam_sd)
        for i in range(per):
            rows.append(dict(item_id=f"{f}-{i}",family_id=str(f),
                delta_top=effect+fe+random.gauss(0,item_sd),
                delta_rand=rand+random.gauss(0,item_sd)))
    return rows
def evaluate(rows,norm_ratio=1.0,selection_ids=()):
    diffs=[r["delta_top"]-r["delta_rand"] for r in rows]
    fams={}
    for r,d in zip(rows,diffs): fams.setdefault(r["family_id"],[]).append(d)
    fam_means=[statistics.mean(v) for v in fams.values()]
    t_item,t_fam=tstat(diffs),tstat(fam_means)
    overlap=len(set(selection_ids)&{r["item_id"] for r in rows})
    if overlap: return "NOT_EVALUABLE",f"selection/evaluation overlap on {overlap} items",t_item,t_fam
    if not (0.5<=norm_ratio<=2.0):
        return "INCONCLUSIVE",f"norm matching failed: ratio {norm_ratio:.0f}x",t_item,t_fam
    if abs(t_fam)<2.0:
        return "FAIL",f"no effect under family-clustered inference (t_fam={t_fam:.2f}, t_item={t_item:.2f})",t_item,t_fam
    return "PASS",f"effect survives clustered inference (t_fam={t_fam:.2f})",t_item,t_fam
def claims():
    true=make(effect=0.05)
    mag=make(effect=0.05)                      # same effect, injected 145x
    circ=make(effect=0.05)
    # null: no true effect, strong family clustering fools item-level t
    null=[]
    for f in range(20):
        fe=0.20 if f<2 else 0.0
        for i in range(5):
            null.append(dict(item_id=f"{f}-{i}",family_id=str(f),
                delta_top=fe+random.gauss(0,0.01),delta_rand=random.gauss(0,0.01)))
    return [
      ("true feature set",true,1.1,()),
      ("magnitude-confounded (batch8-like)",mag,145.4,()),
      ("selection-circular",circ,1.0,[r["item_id"] for r in circ[:30]]),
      ("null, family-clustered",null,1.0,()),
    ]
# --- circuit scoring: known true circuit {A,B}, spurious C ---
def circuit_scores(circuit,truth={"A","B"},n=200):
    # behaviour = sum of true component contributions; circuit-only keeps
    # circuit components, circuit-removed drops them
    contrib={c:[random.gauss(1,0.2) for _ in range(n)] for c in "ABC"}
    full=[sum(contrib[c][i] for c in truth) for i in range(n)]
    only=[sum(contrib[c][i] for c in circuit&truth) for i in range(n)]
    removed=[sum(contrib[c][i] for c in truth-circuit) for i in range(n)]
    faith=statistics.mean(o/f for o,f in zip(only,full))
    complete=1-statistics.mean(r/f for r,f in zip(removed,full))
    minimality=min((faith-statistics.mean(
        sum(contrib[x][i] for x in (circuit-{c})&truth)/full[i]
        for i in range(n))) for c in circuit) if circuit else 0
    return dict(faithfulness=round(faith,3),completeness=round(complete,3),
                minimality=round(minimality,3))
def main():
    out=[]
    print(f"{'claim':38} {'verdict':14} reason")
    for name,rows,ratio,sel in claims():
        v,reason,ti,tf=evaluate(rows,ratio,sel)
        out.append(dict(claim=name,verdict=v,reason=reason,
                        t_item=round(ti,2),t_family=round(tf,2)))
        print(f"{name:38} {v:14} {reason}")
    print("\ncircuit scoring (truth = {A,B})")
    circuits={}
    for name,c in [("true {A,B}",{"A","B"}),("missing {A}",{"A"}),
                   ("spurious {A,B,C}",{"A","B","C"})]:
        s=circuit_scores(c); circuits[name]=s; print(f"{name:20}",s)
    json.dump(dict(claims=out,circuits=circuits),
              open("tools/synthetic_gt/results.json","w"),indent=1)
    return out,circuits
if __name__=="__main__": main()
