import hashlib
from .adapters.fake import FakeVLMAdapter
from .tasks.rest import get_task
from .evaluate.pillars import evaluate_circuit
from .actions.base import ActionSpec, InterventionResult, GateRefused
from .actions import MATURITY

class Pipeline:
    def __init__(self, model, task="rest", adapter=None):
        self.model = model
        self.task = get_task(task) if isinstance(task, str) else task
        if adapter is not None:
            self.adapter = adapter
        elif model == "fake-vlm":
            self.adapter = FakeVLMAdapter()
        else:
            from .adapters.qwen25vl import Qwen25VLAdapter
            self.adapter = Qwen25VLAdapter(model)
        self.circuit = None
        self.evaluation = None
        self.result = None

    def discover(self, method="cross-modal-atp+sae", sparsity=0.3, circuit=None):
        self.circuit = circuit or self.adapter.discover(self.task, method, sparsity)
        return self.circuit

    def evaluate(self, norm_ratios=None, explained_variance=None):
        if self.circuit is None:
            raise RuntimeError("discover first")
        records = self.adapter.evaluate_records(self.circuit, self.task)
        if norm_ratios is None:
            norm_ratios = self.circuit.provenance.get("norm_ratios")
        self.evaluation = evaluate_circuit(
            self.circuit, records, norm_ratios,
            explained_variance=explained_variance)
        return self.evaluation

    def _gate(self, allow_unaudited=False):
        if self.evaluation is None:
            raise RuntimeError("evaluate first")
        if self.evaluation["verdict"] != "PASS" and not allow_unaudited:
            raise GateRefused(
                f"action/export refused: {self.evaluation['verdict']}: "
                f"{self.evaluation['reasons']}")

    def act(self, kind, allow_unaudited=False, diagnostic=False, **params):
        verdict = self.evaluation["verdict"] if self.evaluation else None
        diagnostic_only = verdict != "PASS"
        if diagnostic_only and diagnostic and kind in ("steer", "ablate"):
            pass
        else:
            self._gate(allow_unaudited)
        overlap = (set(self.circuit.selection_item_ids)
                   & set(self.circuit.evaluation_item_ids))
        if overlap:
            raise GateRefused(f"selection/evaluation overlap: {sorted(overlap)[:5]}")
        spec = ActionSpec(kind, params)
        before, after = self.adapter.apply_action(spec, self.circuit, self.task)
        ids_hash = hashlib.sha256(
            ",".join(map(str, self.circuit.evaluation_item_ids)).encode()
        ).hexdigest()[:16]
        self.result = InterventionResult(
            action=kind, before_metrics=before, after_metrics=after,
            maturity=MATURITY.get(kind, "experimental"),
            ledger_entry={
                "circuit_id": self.circuit.circuit_id,
                "verdict": verdict, "action": kind,
                "diagnostic_only": diagnostic_only,
                "label": "DIAGNOSTIC_ONLY" if diagnostic_only else "AUDITED_ACTION",
                "site": params.get("site"),
                "strength": params.get("strength", 1.0),
                "delta": {k: after[k]-before[k] for k in before if k in after and isinstance(before[k], (int, float)) and isinstance(after[k], (int, float))},
                "n_evaluation_items": len(self.circuit.evaluation_item_ids),
                "evaluation_item_ids_hash": ids_hash,
                "before": before, "after": after})
        return self.result

    def export(self, path, allow_unaudited=False):
        self._gate(allow_unaudited)
        provenance = {
            "model": self.model, "task": self.task.name,
            "circuit": self.circuit.to_dict(),
            "evaluation": self.evaluation,
            "intervention": vars(self.result) if self.result else None,
            "audit_status": ("AUDITED" if self.evaluation["verdict"] == "PASS"
                             else "UNAUDITED")}
        self.adapter.save_checkpoint(path, provenance)
        return path
