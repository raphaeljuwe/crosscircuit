from .adapters.fake import FakeVLMAdapter
from .tasks.rest import get_task
from .evaluate.pillars import evaluate_circuit
from .actions.base import ActionSpec, InterventionResult, GateRefused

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

    def discover(self, method="cross-modal-atp+sae",
                 sparsity=0.3, circuit=None):
        self.circuit = circuit or self.adapter.discover(
            self.task, method, sparsity
        )
        return self.circuit

    def evaluate(self, norm_ratios=None, explained_variance=None):
        if self.circuit is None:
            raise RuntimeError("discover first")
        records = self.adapter.evaluate_records(self.circuit, self.task)
        self.evaluation = evaluate_circuit(
            self.circuit, records, norm_ratios,
            explained_variance=explained_variance
        )
        return self.evaluation

    def _gate(self, allow_unaudited=False):
        if self.evaluation is None:
            raise RuntimeError("evaluate first")
        if self.evaluation["verdict"] != "PASS" and not allow_unaudited:
            raise GateRefused(
                f"action/export refused: "
                f"{self.evaluation['verdict']}: "
                f"{self.evaluation['reasons']}"
            )

    def act(self, kind, allow_unaudited=False, **params):
        self._gate(allow_unaudited)
        spec = ActionSpec(kind, params)
        before, after = self.adapter.apply_action(
            spec, self.circuit, self.task
        )
        self.result = InterventionResult(
            action=kind,
            before_metrics=before,
            after_metrics=after,
            ledger_entry={
                "circuit_id": self.circuit.circuit_id,
                "verdict": self.evaluation["verdict"],
                "action": kind,
            },
        )
        return self.result

    def export(self, path, allow_unaudited=False):
        self._gate(allow_unaudited)
        provenance = {
            "model": self.model,
            "task": self.task.name,
            "circuit": self.circuit.to_dict(),
            "evaluation": self.evaluation,
            "intervention": vars(self.result) if self.result else None,
            "audit_status": (
                "AUDITED"
                if self.evaluation["verdict"] == "PASS"
                else "UNAUDITED"
            ),
        }
        self.adapter.save_checkpoint(path, provenance)
        return path