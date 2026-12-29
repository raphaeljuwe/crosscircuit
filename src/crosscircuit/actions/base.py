from dataclasses import dataclass, field

class GateRefused(RuntimeError):
    pass

@dataclass
class ActionSpec:
    kind: str
    parameters: dict = field(default_factory=dict)

    def __post_init__(self):
        allowed = {"steer", "ablate", "lora", "prune", "quantize", "edit"}
        if self.kind not in allowed:
            raise ValueError(self.kind)

@dataclass
class InterventionResult:
    action: str
    before_metrics: dict
    after_metrics: dict
    ledger_entry: dict
    checkpoint_path: str | None = None
    maturity: str = "experimental"