from dataclasses import dataclass, field, asdict
import json, hashlib

@dataclass(frozen=True)
class Component:
    kind: str                      # vision_block | merger | attention_head | mlp | sae_feature
    layer: int | None = None
    site: str | None = None        # e.g. mlp_out
    index: int | None = None       # SAE feature index
    head: int | None = None

    def key(self):
        ident = self.index if self.index is not None else self.head
        return f"{self.kind}:{self.site or ''}:{self.layer}:{ident}"

@dataclass
class CircuitArtifact:
    model: str
    task: str
    method: str
    components: list
    scores: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)
    selection_item_ids: list = field(default_factory=list)
    evaluation_item_ids: list = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    @property
    def circuit_id(self):
        raw = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["components"] = [Component(**c) for c in d["components"]]
        return cls(**d)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))