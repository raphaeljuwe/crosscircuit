import hashlib, json, pathlib
def load_items(flip_path, consistent_path):
    items = []
    for label, path in (("flip", flip_path), ("consistent", consistent_path)):
        for line in open(path):
            x = json.loads(line)
            x["group"] = label
            x["item_id"] = str(x.get("item_id", x.get("id")))
            items.append(x)
    return items
def make_manifest(items, seed=42, salt="restmi-v1"):
    def key(x):
        return hashlib.sha256(f"{salt}:{seed}:{x['item_id']}".encode()).hexdigest()
    discovery, evaluation = [], []
    for group in ("flip", "consistent"):
        group_items = sorted([x for x in items if x["group"] == group], key=key)
        half = len(group_items) // 2
        discovery += [x["item_id"] for x in group_items[:half]]
        evaluation += [x["item_id"] for x in group_items[half:]]
    dataset_hash = hashlib.sha256(
        ",".join(sorted(x["item_id"] for x in items)).encode()).hexdigest()
    return {"dataset_hash": dataset_hash, "model_name": "Qwen2.5-VL-7B-Instruct",
            "model_revision": None, "discovery_ids": sorted(discovery, key=int),
            "evaluation_ids": sorted(evaluation, key=int),
            "selection_method": "AtP+SAE", "seed": seed, "split_salt": salt,
            "selection_provenance": "new_run"}
def validate_manifest(manifest, items):
    ids = {x["item_id"] for x in items}
    d, e = manifest["discovery_ids"], manifest["evaluation_ids"]
    assert len(d) == len(set(d)) and len(e) == len(set(e)), "duplicate ids"
    assert not set(d) & set(e), "discovery/eval overlap"
    assert set(d) | set(e) <= ids, "ids not in dataset"
    return {"discovery": len(d), "evaluation": len(e), "overlap": 0}
