MATURITY="producer_required: circuit-restricted target modules spec; training wraps existing producer"
def target_modules(circuit):
    layers=sorted({c.layer for c in circuit.components if c.layer is not None})
    return {"layers":layers,"modules":[f"layers.{l}.mlp" for l in layers],
            "note":"restrict trainable modules to localized layers; merge via producer"}
