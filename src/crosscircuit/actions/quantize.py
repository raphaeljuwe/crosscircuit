MATURITY="experimental: dynamic int8 built+tested on tiny model; protect-tier spec; no VLM backend exercised"
def protect_tiers(circuit,default_bits=4,circuit_bits=16):
    return {"default_bits":default_bits,"circuit_bits":circuit_bits,
            "protected":[c.key() for c in circuit.components],"backend":"none","experimental":True}

def quantize_dynamic(model, protected=()):
    """Per-channel int8 weight quantization (quantize-dequantize) of
    Linear modules, protected modules stay fp. Returns (model, report)."""
    import torch, copy
    q = copy.deepcopy(model)
    done, skipped = [], []
    for name, mod in q.named_modules():
        if isinstance(mod, torch.nn.Linear):
            if any(p in name for p in protected):
                skipped.append(name); continue
            w = mod.weight.data
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            w.copy_(torch.round(w / scale).clamp(-127, 127) * scale)
            done.append(name)
    return q, {"quantized": done, "protected": skipped, "dtype": "int8_per_channel_qdq"}
