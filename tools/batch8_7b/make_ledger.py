import json, sys

entry = {
    "run_id": "rest_7b",
    "site": "mlp_out18",
    "sufficiency": "INCONCLUSIVE",
    "reason": "norm matching failed",
    "norm_ratios": {
        "15589": 145.4,
        "6606": 207.0,
        "2071": 3.0,
        "15056": 13.4,
        "7044": 217.8,
    },
    "necessity": "as recorded",
}

with open("tools/batch8_7b/ledger_entry.json", "w") as f:
    json.dump(entry, f, indent=2)

print(json.dumps(entry, indent=2))
sys.exit(3)   # inconclusive reproduced