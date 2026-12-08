"""Command-line entrypoint for truffle_fresh_recall workflows and HTTP server."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from .coordinator import TruffleRecallCoordinator
from .http_service import create_server


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="truffle_fresh_recall",
        description="Fresh truffle origin multi-path recall, closed-season gating, and IPS ranking CLI.",
    )
    parser.add_argument("--db-path", help="Override SQLite WAL ledger path")
    parser.add_argument("--export-dir", help="Override atomic JSON export directory")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run full sample procurement, compliance, quota, eval, and export demo")
    sub.add_parser("degraded", help="Run degraded and boundary invariant demonstrations")

    search_p = sub.add_parser("search", help="Run procurement recall and compliance flow for a raw query")
    search_p.add_argument("--query", required=True, help="Executive chef search query string")
    search_p.add_argument("--chef-id", default="CHEF-PARIS-09", help="Chef identifier for CF signal")
    search_p.add_argument("--order-utc", default="2026-12-05T10:30:00Z", help="Order UTC timestamp")
    search_p.add_argument("--unit-mode", choices=("grams", "boxes"), default="grams")

    ship_p = sub.add_parser("ship", help="Issue a per-box shipping order (按箱发运单) from the procurement flow")
    ship_p.add_argument("--request-file", help="JSON payload file (same fields as the HTTP box-order API)")
    ship_p.add_argument("--query", default="Alba 白松露 250g <=4.0℃", help="Chef raw query when no request file is given")
    ship_p.add_argument("--chef-id", default="CHEF-PARIS-09", help="Chef identifier")
    ship_p.add_argument("--order-utc", default="2026-12-05T10:30:00Z", help="Order UTC timestamp")
    ship_p.add_argument("--grams", type=int, default=None, help="Override kitchen requested grams")
    ship_p.add_argument("--whole-only", action="store_true", help="Never break boxes; ship closest whole boxes")
    ship_p.add_argument("--tolerance-grams", type=int, default=0, help="Whole-box match tolerance in grams")
    ship_p.add_argument("--telemetry-file", help="JSON map lot_id -> post-rank temperature (C)")
    ship_p.add_argument("--box-inventory-path", help="Override configs/box_inventory.json")

    policy_p = sub.add_parser("policy", help="Inspect, publish, or roll back season ban policies")
    policy_sub = policy_p.add_subparsers(dest="policy_action", required=True)
    policy_sub.add_parser("active", help="Show active policy edition")
    pub_p = policy_sub.add_parser("publish", help="Publish policy JSON file with optimistic lock")
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--edition-code", required=True)
    pub_p.add_argument("--payload-file", required=True)
    rb_p = policy_sub.add_parser("rollback", help="Roll back to a prior policy version")
    rb_p.add_argument("--expected-version", type=int, required=True)
    rb_p.add_argument("--target-version", type=int, required=True)

    eval_p = sub.add_parser("eval", help="Run offline Recall@K, NDCG@K, MRR, and ban intercept probe")
    eval_p.add_argument("--cases-file", default="sample_data/eval_benchmark_mixed.json")
    eval_p.add_argument("--top-k", type=int, default=3)

    serve_p = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch CLI subcommands and emit JSON summaries."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    coord = TruffleRecallCoordinator(
        db_path=args.db_path,
        export_dir=args.export_dir,
        box_inventory_path=getattr(args, "box_inventory_path", None),
    )

    if args.command == "demo":
        result = coord.run_demo_suite()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        result = coord.run_degraded_suite()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "search":
        result = coord.run_procurement_flow(
            {
                "request_id": "REQ-CLI",
                "chef_id": args.chef_id,
                "raw_query": args.query,
                "order_utc": args.order_utc,
            },
            unit_mode=args.unit_mode,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "ship":
        if args.request_file:
            payload = json.loads(Path(args.request_file).read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("ship request file must contain a JSON object.")
        else:
            payload = {
                "request_id": "REQ-CLI-SHIP",
                "chef_id": args.chef_id,
                "raw_query": args.query,
                "order_utc": args.order_utc,
                "allow_break_box": not args.whole_only,
                "whole_match_tolerance_grams": args.tolerance_grams,
            }
            if args.grams is not None:
                payload["requested_grams"] = args.grams
        if args.telemetry_file:
            payload["packing_telemetry"] = json.loads(Path(args.telemetry_file).read_text(encoding="utf-8"))
        try:
            result = coord.create_box_shipment(payload)
        except Exception as exc:  # noqa: BLE001 - CLI boundary reports structured rejection
            error = {"error": getattr(exc, "code", "BOX_SHIPMENT_FAILED"), "detail": str(exc)}
            if hasattr(exc, "broken_slip_ids"):
                error["broken_slip_ids"] = list(exc.broken_slip_ids)
            print(json.dumps(error, ensure_ascii=False, indent=2), file=sys.stderr)
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "policy":
        if args.policy_action == "active":
            print(json.dumps(asdict(coord.active_policy()), ensure_ascii=False, indent=2))
            return 0
        if args.policy_action == "publish":
            payload = json.loads(Path(args.payload_file).read_text(encoding="utf-8"))
            res = coord.publish_policy(
                expected_version=args.expected_version,
                edition_code=args.edition_code,
                payload=payload,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.policy_action == "rollback":
            res = coord.rollback_policy(
                expected_version=args.expected_version,
                target_version=args.target_version,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

    if args.command == "eval":
        cases = json.loads(Path(args.cases_file).read_text(encoding="utf-8"))
        report = coord.run_eval_from_payload(cases, top_k=args.top_k)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "serve":
        server = create_server(host=args.host, port=args.port, coordinator=coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
