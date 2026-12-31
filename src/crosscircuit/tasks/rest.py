class RestTask:
    name = "rest"
    def __init__(self, items=None, mode="mock", manifest=None):
        assert mode in ("mock", "frozen", "real")
        self.mode = mode
        self.manifest = manifest or {}
        if mode == "mock":
            items = items or [{"item_id": i, "family_id": i // 4} for i in range(64)]
            self.selection_ids = [x["item_id"] for x in items[:32]]
            self.evaluation_items = items[32:]
        else:
            self.selection_ids = self.manifest.get("discovery_ids")
            self.evaluation_items = [{"item_id": i} for i in self.manifest.get("evaluation_ids", [])]
        self.evaluation_ids = [x["item_id"] for x in self.evaluation_items]
    def overlap(self):
        if self.selection_ids is None:
            return None
        return sorted(set(map(str, self.selection_ids)) & set(map(str, self.evaluation_ids)))
    def can_export(self, verdict):
        return verdict == "PASS" and self.mode != "mock"
    def metrics(self):
        if self.mode == "mock":
            return {"RER": 0.60, "CFR": 0.40, "mode": "mock"}
        return {"RER": None, "CFR": None, "status": "NOT MEASURED"}
def get_task(name, **kw):
    if name == "rest":
        return RestTask(**kw)
    raise ValueError(name)
