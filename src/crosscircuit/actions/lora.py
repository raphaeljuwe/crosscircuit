MATURITY="experimental: circuit-restricted LoRA wrap+train step built+tested on tiny model; not trained on VLM"
def target_modules(circuit):
    layers=sorted({c.layer for c in circuit.components if c.layer is not None})
    return {"layers":layers,"modules":[f"layers.{l}.mlp" for l in layers],
            "note":"restrict trainable modules to localized layers; merge via producer"}

def wrap_lora(model, target_substrings, rank=4, alpha=8.0):
    """Circuit-restricted LoRA: replace target Linears with LoRA wrappers,
    freeze everything else. Returns trainable parameter names."""
    import torch
    class LoRALinear(torch.nn.Module):
        def __init__(self, base):
            super().__init__(); self.base = base
            self.A = torch.nn.Parameter(torch.randn(rank, base.in_features) * 0.01)
            self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank))
            self.scale = alpha / rank
        def forward(self, x):
            return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)
    for p in model.parameters():
        p.requires_grad = False
    replaced = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Linear) and any(t in name for t in target_substrings):
            parent = model
            parts = name.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], LoRALinear(mod))
            replaced.append(name)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    return {"replaced": replaced, "trainable": trainable}

def train_step(model, x, y, lr=1e-3):
    import torch
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss = torch.nn.functional.mse_loss(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
    return float(loss)
