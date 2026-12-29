# Improvement 1: cross-modal attribution patching.
# Wrap frozen producer records; do not rewrite producers during Day 3.

def rank_sites(records):
    return sorted(
        records,
        key=lambda r: abs(r.get("atp_score", 0)),
        reverse=True,
    )