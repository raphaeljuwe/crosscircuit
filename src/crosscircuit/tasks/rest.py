class RestTask:
    name = "rest"

    def __init__(self, items=None):
        items = items or [
            {"item_id": i, "family_id": i // 4}
            for i in range(64)
        ]
        self.selection_ids = [x["item_id"] for x in items[:32]]
        self.evaluation_items = items[32:]
        self.evaluation_ids = [
            x["item_id"] for x in self.evaluation_items
        ]

    def metrics(self):
        # Replace with frozen REST evaluation in the real adapter.
        return {"RER": 0.60, "CFR": 0.40}

def get_task(name):
    if name == "rest":
        return RestTask()
    raise ValueError(name)