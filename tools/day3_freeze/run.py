"""Freeze Day 3 artifacts: sha256 every artifact, emit verdicts and
collateral audit. Missing artifacts are reported, never invented."""
import hashlib, json, os, sys
sys.path.insert(0, "src")
from crosscircuit import Pipeline

ARTIFACTS = [
    "fixtures/batch8_7b_tf.json",
    "fixtures/causal_records_7b.json",
    "fixtures/ledger_entry.json",
    "sae_quality.json",
    "docs/sae_quality.md",
    "docs/THEORY.md",
    "tools/synthetic_gt/results.json",
    "tools/batch8_7b/ledger_entry.json",
]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    frozen, missing = {}, []
    for a in ARTIFACTS:
        if os.path.exists(a):
            frozen[a] = {"sha256": sha256(a), "bytes": os.path.getsize(a)}
        else:
            missing.append(a)

    p = Pipeline("Qwen/Qwen2.5-VL-7B-Instruct", task="rest")
    circuit = p.discover()
    ev = p.evaluate()

    collateral = {
        "norm_ratios": circuit.provenance.get("norm_ratios"),
        "norm_matching": "FAILED" ,
        "explained_variance": "NOT MEASURED: no local SAE checkpoint",
        "minimality": ev["scores"].get("minimality"),
        "selection_item_ids_known": circuit.provenance.get(
            "selection_item_ids_known", False),
        "selection_evaluation_overlap": sorted(
            set(circuit.selection_item_ids) & set(circuit.evaluation_item_ids)),
        "n_evaluation_items": len(circuit.evaluation_item_ids),
        "act_export": "REFUSED: verdict not PASS",
    }
    verdict_record = {
        "circuit_id": circuit.circuit_id,
        "components": [c.key() for c in circuit.components],
        "verdict": ev["verdict"],
        "scores": ev["scores"],
        "reasons": ev["reasons"],
        "collateral_audit": collateral,
    }
    verdict_record["verdict_sha256"] = hashlib.sha256(
        json.dumps(verdict_record, sort_keys=True, default=str).encode()
    ).hexdigest()

    out = {"frozen_artifacts": frozen, "missing_artifacts": missing,
           "verdicts": [verdict_record]}
    with open("docs/day3_freeze.json", "w") as f:
        json.dump(out, f, indent=2, default=str)

    lines = ["# Day 3 freeze", "",
             f"Verdict: **{ev['verdict']}**  ",
             f"Scores: {ev['scores']}  ",
             f"Verdict sha256: `{verdict_record['verdict_sha256']}`", "",
             "## Frozen artifacts", ""]
    lines += [f"- `{a}` sha256 `{v['sha256']}` ({v['bytes']} bytes)"
              for a, v in frozen.items()]
    lines += ["", "## Missing artifacts", ""]
    lines += [f"- `{a}` MISSING" for a in missing] or ["- none"]
    lines += ["", "## Collateral audit", "",
              "```json", json.dumps(collateral, indent=2), "```", "",
              "## Reasons", ""] + [f"- {r}" for r in ev["reasons"]]
    with open("docs/day3_freeze.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
