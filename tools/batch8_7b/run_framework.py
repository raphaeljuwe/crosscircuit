import sys
sys.path.insert(0, "src")

from crosscircuit import Pipeline
from crosscircuit.actions.base import GateRefused
from crosscircuit.discovery.from_artifacts import (
    circuit_from_batch8, BATCH8_NORM_RATIOS,
)
from crosscircuit.evaluate.pillars import evaluate_circuit
from crosscircuit.evaluate.from_causal_records import (
    load_causal_records, to_scoring_records, summarise,
)

pipe = Pipeline("Qwen/Qwen2.5-VL-7B-Instruct", task="rest")

circuit = circuit_from_batch8()
pipe.discover(circuit=circuit)
print("discovered:", circuit.circuit_id,
      [c.index for c in circuit.components])

records, meta = load_causal_records()
scoring = to_scoring_records(records)
print("causal records:", len(records), "scoring items:", len(scoring))
print("producer status:", meta["status"])
print("warnings:", meta["warnings"])

for key, value in summarise(records).items():
    print(key, value)

pipe.evaluation = evaluate_circuit(
    circuit, records=scoring, norm_ratios=BATCH8_NORM_RATIOS
)
ev = pipe.evaluation
print("verdict:", ev["verdict"])
print("reasons:", ev["reasons"])
print("scores:", ev["scores"])

for label, fn in [
    ("action", lambda: pipe.act("steer", alpha=1.0)),
    ("export", lambda: pipe.export("/tmp/batch8_checkpoint")),
]:
    try:
        fn()
        print(f"ERROR: gate allowed {label}")
    except GateRefused as e:
        print(f"gate refused {label}:", e)