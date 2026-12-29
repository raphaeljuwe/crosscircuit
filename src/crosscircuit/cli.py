import argparse, json, sys

def main(argv=None):
    parser = argparse.ArgumentParser(prog="crosscircuit")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("evaluate"); p.add_argument("--records", required=True)
    p = sub.add_parser("act")
    p.add_argument("--verdict", required=True)
    p.add_argument("--action", required=True,
                   choices=["prune","quantize","edit","steer","finetune"])
    p = sub.add_parser("export")
    p.add_argument("--verdict", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "evaluate":
        from .evaluate.from_causal_records import (
            load_causal_records, to_scoring_records, summarise)
        from .evaluate.faithfulness import score_gap_closed
        records, meta = load_causal_records(args.records)
        scoring = to_scoring_records(records)
        print(json.dumps({
            "producer_status": meta.get("status"),
            "n_records": len(records),
            "n_scoring_items": len(scoring),
            "scores": score_gap_closed(scoring),
        }, indent=2))
        return 0
    if args.verdict != "PASS":
        print(f"refused: verdict {args.verdict}, action/export requires PASS",
              file=sys.stderr)
        return 3
    print("not implemented yet: requires real adapter")
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
