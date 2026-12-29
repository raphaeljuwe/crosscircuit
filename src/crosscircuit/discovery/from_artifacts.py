import json, os

def _find(name):
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in [name,
                 os.path.join('fixtures', name),
                 os.path.join(here, '..', '..', '..', 'fixtures', name),
                 os.path.join('tools', 'batch8_7b', name)]:
        if os.path.exists(cand):
            return cand
    return name

from ..circuit import CircuitArtifact, Component

BATCH8_FEATURES = [15589, 6606, 2071, 15056, 7044]
BATCH8_NORM_RATIOS = {
    "15589": 145.4,
    "6606": 207.0,
    "2071": 3.0,
    "15056": 13.4,
    "7044": 217.8,
}

def circuit_from_batch8(tf_path=None, ledger_path=None):
    """Wrap frozen batch8 producer output as a CircuitArtifact."""
    tf_path = tf_path or _find("batch8_7b_tf.json")
    ledger_path = ledger_path or _find("ledger_entry.json")
    with open(tf_path) as f:
        tf = json.load(f)
    with open(ledger_path) as f:
        ledger = json.load(f)

    items = tf.get("items", [])
    item_ids = [
        x.get("item_id", x.get("id", i))
        for i, x in enumerate(items)
    ]

    components = [
        Component("sae_feature", layer=18, site="mlp_out", index=i)
        for i in BATCH8_FEATURES
    ]

    return CircuitArtifact(
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        task="rest",
        method="cross-modal-atp+sae",
        components=components,
        scores={c.key(): 1.0 for c in components},
        selection_item_ids=[],          # unknown: recorded honestly
        evaluation_item_ids=item_ids,
        provenance={
            "source_artifact": tf_path,
            "ledger": ledger,
            "norm_ratios": BATCH8_NORM_RATIOS,
            "selection_item_ids_known": False,
        },
    )