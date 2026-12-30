"""Real Qwen2.5-VL adapter. Lazy torch/transformers imports.
Hook sites resolved from named_modules; producers injected, never faked."""
import json, os
class NotEvaluable(RuntimeError): pass
SITE_PATTERNS={"vision_block":("visual.blocks","vision_tower.blocks"),"merger":("visual.merger","merger"),"mlp":("language_model.layers","model.layers"),"attention":("self_attn",)}
class Qwen25VLAdapter:
    capabilities={"load":True,"capture":True,"steer":True,"ablate":True,"discover":"producer_required","evaluate":"producer_required","prune":"mask_only","quantize":"spec_only","edit":"interface","lora":"producer_required","export":True}
    def __init__(self,model_id,model=None,processor=None,discover_fn=None,evaluate_fn=None,metrics_fn=None,device=None):
        self.name=model_id;self.model=model;self.processor=processor
        self.discover_fn=discover_fn;self.evaluate_fn=evaluate_fn;self.metrics_fn=metrics_fn;self.device=device
    def load(self):
        if self.model is not None: return self.model
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as M
        except ImportError:
            from transformers import AutoModelForVision2Seq as M
        self.model=M.from_pretrained(self.name,torch_dtype="auto",device_map=self.device or "auto")
        self.processor=AutoProcessor.from_pretrained(self.name)
        return self.model
    def hook_sites(self):
        self.load(); sites={}
        for name,mod in self.model.named_modules():
            for kind,pats in SITE_PATTERNS.items():
                if any(p in name for p in pats): sites.setdefault(kind,[]).append(name)
        return sites
    def _module(self,site):
        self.load(); mods=dict(self.model.named_modules())
        if site in mods: return mods[site]
        hits=[n for n in mods if n.endswith(site)]
        if len(hits)!=1: raise KeyError(f"site {site!r}: {len(hits)} matches {hits[:5]}")
        return mods[hits[0]]
    def capture(self,site,run_fn):
        """run_fn() performs one forward; returns captured output tensor (detached cpu)."""
        box={}
        def hook(m,i,o): box["out"]=(o[0] if isinstance(o,tuple) else o).detach().cpu()
        h=self._module(site).register_forward_hook(hook)
        try: run_fn()
        finally: h.remove()
        if "out" not in box: raise RuntimeError(f"site {site} not executed")
        return box["out"]
    def intervene(self,site,run_fn,mode="steer",direction=None,strength=1.0):
        """steer: out += strength*direction. ablate: out *= 0 (or mean if direction given)."""
        def hook(m,i,o):
            t=o[0] if isinstance(o,tuple) else o
            if mode=="ablate": new=t*0 if direction is None else direction.to(t.device,t.dtype).expand_as(t)
            elif mode=="steer":
                if direction is None: raise ValueError("steer requires direction vector")
                new=t+strength*direction.to(t.device,t.dtype)
            else: raise ValueError(mode)
            return (new,)+o[1:] if isinstance(o,tuple) else new
        h=self._module(site).register_forward_hook(hook)
        try: return run_fn()
        finally: h.remove()
    def discover(self,task,method,sparsity=0.3):
        if self.discover_fn is not None:
            return self.discover_fn(task,method,sparsity)
        # Default producer: wrap frozen artifacts, never fabricate.
        from ..discovery.from_artifacts import circuit_from_batch8, _find
        import os
        tf, led = _find("batch8_7b_tf.json"), _find("ledger_entry.json")
        missing = [x for x in (tf, led) if not os.path.exists(x)]
        if "7B" in self.name and not missing:
            return circuit_from_batch8(tf, led)
        raise NotEvaluable(
            f"discovery NOT_EVALUABLE for {self.name}: frozen artifacts "
            f"missing={missing or 'no frozen artifact for this model'}; pass discover_fn (AtP+SAE) or provide "
            "fixtures/batch8_7b_tf.json + fixtures/ledger_entry.json")
    def evaluate_records(self,circuit,task):
        if self.evaluate_fn is not None:
            return self.evaluate_fn(circuit,task)
        from ..evaluate.from_causal_records import load_causal_records, to_scoring_records
        from ..discovery.from_artifacts import _find
        import os
        path = _find("causal_records_7b.json")
        if "7B" in self.name and os.path.exists(path):
            records, meta = load_causal_records(path)
            return to_scoring_records(records)
        raise NotEvaluable(f"evaluate NOT_EVALUABLE for {self.name}: no frozen causal records at {path}; pass evaluate_fn")
    def apply_action(self,spec,circuit,task):
        if spec.kind not in ("steer","ablate"): raise NotEvaluable(f"{spec.kind}: see actions/{spec.kind}.py maturity tier")
        if self.metrics_fn is None: raise NotEvaluable("metrics_fn required: held-out RER/CFR producer not wired")
        p=spec.parameters; site=p["site"]; run=p["run_fn"]
        before=self.metrics_fn(task.evaluation_items)
        self.intervene(site,run,mode=spec.kind,direction=p.get("direction"),strength=p.get("strength",1.0))
        after=self.metrics_fn(task.evaluation_items)
        return before,after
    def save_checkpoint(self,path,provenance):
        self.load(); os.makedirs(path,exist_ok=True)
        self.model.save_pretrained(path)
        if self.processor is not None: self.processor.save_pretrained(path)
        with open(os.path.join(path,"crosscircuit_provenance.json"),"w") as f: json.dump(provenance,f,indent=2,default=str)
        with open(os.path.join(path,"circuit_artifact.json"),"w") as f: json.dump(provenance.get("circuit",{}),f,indent=2,default=str)
        with open(os.path.join(path,"ledger.json"),"w") as f: json.dump((provenance.get("intervention") or {}).get("ledger_entry",{}),f,indent=2,default=str)
        with open(os.path.join(path,"README.md"),"w") as f: f.write("# checkpoint\n\nAudit status: "+str(provenance.get("audit_status"))+"\n")
        return path
