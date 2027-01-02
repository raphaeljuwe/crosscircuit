import argparse, json, sys

def _demo(out):
    from .pipeline import Pipeline
    from .export import verify_export
    pipe = Pipeline("fake-vlm", task="rest")
    circuit = pipe.discover()
    print("discovered:", circuit.circuit_id,
          [c.key() for c in circuit.components])
    ev = pipe.evaluate(norm_ratios={"10": 1.0, "11": 1.1}, explained_variance=0.9)  # fake-vlm synthetic values, as in test_day1
    print("verdict:", ev["verdict"], ev.get("reasons"))
    result = pipe.act("steer")
    print("act steer:", result.before_metrics, "->", result.after_metrics)
    print("ledger:", json.dumps(result.ledger_entry, default=str))
    pipe.export(out)
    print("exported:", out)
    print("verify:", verify_export(out))
    return 0

def main(argv=None):
    parser = argparse.ArgumentParser(prog="crosscircuit")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("evaluate"); p.add_argument("--records", required=True)
    p = sub.add_parser("discover")
    p.add_argument("--model", default="fake-vlm")
    p.add_argument("--task", default="rest")
    p = sub.add_parser("demo")
    p.add_argument("--out", default="/tmp/crosscircuit-demo")
    p = sub.add_parser("report")
    p.add_argument("--artifacts", required=True); p.add_argument("--paper-data", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("verify"); p.add_argument("--path", required=True)
    p = sub.add_parser("act")
    p.add_argument("--verdict", required=True)
    p.add_argument("--action", required=True,
                   choices=["prune","quantize","edit","steer","ablate","lora"])
    p.add_argument("--diagnostic", action="store_true")
    p = sub.add_parser("export")
    p.add_argument("--verdict", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.cmd == "evaluate":
        from .evaluate.from_causal_records import (
            load_causal_records, to_scoring_records)
        from .evaluate.faithfulness import score_gap_closed
        records, meta = load_causal_records(args.records)
        scoring = to_scoring_records(records)
        print(json.dumps({
            "producer_status": meta.get("status"),
            "n_records": len(records),
            "n_scoring_items": len(scoring),
            "scores": score_gap_closed(scoring)}, indent=2))
        return 0

    if args.cmd == "report":
        from .report import build_report
        try: r=build_report(args.artifacts,args.paper_data,args.out)
        except Exception as e: print(f"report failed: {e}",file=sys.stderr); return 3
        print(json.dumps({"verdict":r["verdict"],"out":args.out},indent=2)); return 0
    if args.cmd == "demo":
        return _demo(args.out)

    if args.cmd == "discover":
        from .pipeline import Pipeline
        from .adapters.qwen25vl import NotEvaluable
        pipe = Pipeline(args.model, task=args.task)
        try:
            circuit = pipe.discover()
        except NotEvaluable as e:
            print(f"NOT_EVALUABLE: {e}", file=sys.stderr)
            return 3
        print(json.dumps(circuit.to_dict(), indent=2, default=str))
        return 0

    if args.cmd == "verify":
        from .export import verify_export, ExportAuditError
        try:
            print(json.dumps(verify_export(args.path), indent=2))
            return 0
        except ExportAuditError as e:
            print(f"audit failed: {e}", file=sys.stderr)
            return 3

    if args.cmd == "act" and args.diagnostic and args.action in ("steer","ablate"):
        print(f"diagnostic {args.action}: verdict {args.verdict}, "
              "export remains blocked")
        return 0

    if args.verdict != "PASS":
        print(f"refused: verdict {args.verdict}, action/export requires PASS",
              file=sys.stderr)
        return 3
    print("PASS verdict: run via Pipeline SDK with real adapter; "
          "see crosscircuit demo for the full loop")
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
