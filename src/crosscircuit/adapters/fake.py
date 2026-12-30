import json, os, random
from ..circuit import CircuitArtifact, Component

class FakeVLMAdapter:
    """Ground truth: SAE features 10 and 11 at mlp_out L18."""
    name = "fake-vlm"
    true_features = (10, 11)

    def discover(self, task, method, sparsity=0.3):
        components = [
            Component("sae_feature", 18, "mlp_out", i)
            for i in self.true_features
        ]
        return CircuitArtifact(
            model=self.name,
            task=task.name,
            method=method,
            components=components,
            scores={c.key(): 1.0 for c in components},
            selection_item_ids=task.selection_ids,
            evaluation_item_ids=task.evaluation_ids,
            provenance={"ground_truth": True},
        )

    def evaluate_records(self, circuit, task):
        rng = random.Random(0)
        chosen = {
            c.index for c in circuit.components
            if c.kind == "sae_feature"
        }
        frac = len(chosen & set(self.true_features)) / len(self.true_features)
        records = []

        for item in task.evaluation_items:
            full = 1.0 + rng.uniform(-0.02, 0.02)
            records.append({
                "item_id": item["item_id"],
                "family_id": item["family_id"],
                "full": full,
                "circuit_only": full * frac,
                "circuit_removed": full * (1 - frac),
                "baseline": 0.0,
                "without_component": {
                    str(i): full * (
                        len((chosen - {i}) & set(self.true_features)) / 2
                    )
                    for i in chosen
                },
            })
        return records

    def apply_action(self, spec, circuit, task):
        before = task.metrics()
        after = dict(before)
        if spec.kind in {"steer", "ablate", "lora", "prune"}:
            after["RER"] = min(1.0, before["RER"] + 0.20)
            after["CFR"] = max(0.0, before["CFR"] - 0.20)
        return before, after

    def save_checkpoint(self, path, provenance):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(
                {"architectures": ["FakeVLM"], "model_type": "fake_vlm"},
                f, indent=2,
            )
        with open(os.path.join(path, "crosscircuit_provenance.json"), "w") as f:
            json.dump(provenance, f, indent=2)
        with open(os.path.join(path, "model.safetensors"), "wb") as f:
            f.write(b"FAKE")
        with open(os.path.join(path, "circuit_artifact.json"), "w") as f:
            json.dump(provenance.get("circuit", {}), f, indent=2)
        with open(os.path.join(path, "ledger.json"), "w") as f:
            json.dump((provenance.get("intervention") or {}).get("ledger_entry", {}), f, indent=2)
        with open(os.path.join(path, "README.md"), "w") as f:
            f.write("# fake-vlm checkpoint\n\nAudit status: " + str(provenance.get("audit_status")) + "\n")
