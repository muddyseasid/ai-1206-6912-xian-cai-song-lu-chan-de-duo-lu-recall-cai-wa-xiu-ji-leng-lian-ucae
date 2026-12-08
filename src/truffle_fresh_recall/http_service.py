"""Standard-library ThreadingHTTPServer JSON API for truffle_fresh_recall."""

from __future__ import annotations

import json
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .aroma_ips_ranker import RankCandidate, RankingBatchRequest
from .box_shipment import (
    BoxShipmentRequestError,
    InventoryOverdraftError,
    LedgerChainIntegrityError,
)
from .closed_season_gate import LotComplianceInput
from .coordinator import TruffleRecallCoordinator
from .forage_multi_hit import MultiHitRecallRequest
from .lot_quota_divider import LotSupplyBucket, QuotaAllocationRequest
from .season_ban_registry import StalePolicyVersionError
from .truffle_intent_lexer import ChefQueryRequest

ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service health and active policy edition"},
    {"method": "GET", "path": "/routes", "summary": "Available API endpoint directory"},
    {"method": "POST", "path": "/api/intent/parse", "summary": "Parse chef truffle query with span alignment"},
    {"method": "POST", "path": "/api/recall/search", "summary": "Run three-path recall with RRF fusion"},
    {"method": "POST", "path": "/api/gate/check", "summary": "Check closed-season and cold-chain compliance"},
    {"method": "POST", "path": "/api/rank/score", "summary": "IPS-debiased and batch-invariant ranking"},
    {"method": "POST", "path": "/api/quota/allocate", "summary": "Decimal Hamilton quota division"},
    {"method": "POST", "path": "/api/shipment/box-order", "summary": "Create per-box shipping order with whole/break packing decision"},
    {"method": "GET", "path": "/api/shipment/orders", "summary": "List created per-box shipping orders"},
    {"method": "GET", "path": "/api/policy/active", "summary": "Fetch active closed-season policy edition"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "Publish new policy edition with optimistic lock"},
    {"method": "POST", "path": "/api/policy/rollback", "summary": "Roll back policy edition and invalidate caches"},
    {"method": "GET", "path": "/api/dispatch/receipts", "summary": "Query release and intercept slips"},
    {"method": "POST", "path": "/api/dispatch/export", "summary": "Atomically export ledger JSON via os.replace"},
    {"method": "POST", "path": "/api/eval/probe", "summary": "Evaluate Recall@K, NDCG@K, MRR, and intercept rate"},
]


class TruffleHttpServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a shared TruffleRecallCoordinator instance."""

    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], coordinator: TruffleRecallCoordinator) -> None:
        self.coordinator = coordinator
        super().__init__(server_address, TruffleRequestHandler)


class TruffleRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler dispatching requests across the 8 independent subpackages."""

    server: TruffleHttpServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object.")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        coord = self.server.coordinator
        try:
            if path == "/healthz":
                edition = coord.active_policy()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "policy_version": edition.version,
                        "config_hash": edition.config_hash,
                        "storage": asdict(coord.ledger.status()),
                    },
                )
                return
            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
                return
            if path == "/api/policy/active":
                edition = coord.active_policy()
                self._send_json(HTTPStatus.OK, {"edition": asdict(edition)})
                return
            if path == "/api/dispatch/receipts":
                edition = coord.active_policy()
                slips = coord.dispatch_log.list_slips(limit=500)
                summary = coord.dispatch_log.summarize(edition.config_hash)
                chain = coord.dispatch_log.verify_chain()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "summary": asdict(summary),
                        "chain": asdict(chain),
                        "slips": [asdict(s) for s in slips],
                    },
                )
                return
            if path == "/api/shipment/orders":
                orders = coord.box_shipment.list_orders()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "orders": [asdict(order) for order in orders],
                        "count": len(orders),
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "INTERNAL_ERROR", "detail": str(exc)})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        coord = self.server.coordinator
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_JSON", "detail": str(exc)})
            return

        try:
            if path == "/api/intent/parse":
                intent = coord.lexer.parse(
                    ChefQueryRequest(
                        request_id=str(body.get("request_id", "REQ-HTTP")),
                        chef_id=str(body.get("chef_id", "CHEF-HTTP")),
                        raw_query=str(body.get("raw_query", "")),
                        order_utc=str(body.get("order_utc", "")),
                        desired_aroma=tuple(float(x) for x in body.get("desired_aroma", ())),
                    )
                )
                self._send_json(HTTPStatus.OK, asdict(intent))
                return

            if path == "/api/recall/search":
                lots = (
                    coord.load_lots_payload(body["lots"])
                    if "lots" in body
                    else list(coord._lots_catalog)
                )
                req = MultiHitRecallRequest(
                    request_id=str(body.get("request_id", "REQ-RECALL")),
                    chef_id=str(body.get("chef_id", "CHEF-HTTP")),
                    search_terms=tuple(str(t) for t in body.get("search_terms", ())),
                    species_code=str(body.get("species_code", "any")),
                    origin_regions=tuple(str(r) for r in body.get("origin_regions", ())),
                    desired_aroma=tuple(float(v) for v in body.get("desired_aroma", ())),
                    top_k=int(body.get("top_k", 10)),
                    rrf_k=int(body.get("rrf_k", 60)),
                    channel_multipliers=tuple(float(x) for x in body.get("channel_multipliers", (1.0, 1.0, 1.0))),
                )
                result = coord.recall.search(lots, req)
                self._send_json(HTTPStatus.OK, asdict(result))
                return

            if path == "/api/gate/check":
                edition = coord.active_policy()
                policy = coord.build_gate_policy(edition)
                items = [
                    LotComplianceInput(
                        lot_id=str(row["lot_id"]),
                        species=str(row["species"]),
                        origin_region=str(row["origin_region"]),
                        check_utc=str(row["check_utc"]),
                        transit_temp_c=float(row["transit_temp_c"]) if row.get("transit_temp_c") is not None else None,
                        max_allowed_temp_c=float(row["max_allowed_temp_c"]) if row.get("max_allowed_temp_c") is not None else None,
                    )
                    for row in body.get("lots", [])
                ]
                compliant, blocked = coord.gate.evaluate_batch(items, policy)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "config_hash": edition.config_hash,
                        "compliant": [asdict(v) for v in compliant],
                        "blocked": [asdict(v) for v in blocked],
                    },
                )
                return

            if path == "/api/rank/score":
                edition = coord.active_policy()
                cands = tuple(
                    RankCandidate(
                        lot_id=str(c["lot_id"]),
                        base_logit=float(c.get("base_logit", 0.0)),
                        rrf_score=float(c.get("rrf_score", 0.0)),
                        propensity=float(c.get("propensity", 0.5)),
                        aroma_readings=tuple(float(x) for x in c.get("aroma_readings", ())),
                        reading_mask=tuple(bool(m) for m in c.get("reading_mask", ())),
                        freshness_hours=float(c.get("freshness_hours", 12.0)),
                    )
                    for c in body.get("candidates", [])
                )
                ranked = coord.ranker.rank_batch(
                    RankingBatchRequest(
                        request_id=str(body.get("request_id", "REQ-RANK")),
                        config_hash=str(body.get("config_hash", edition.config_hash)),
                        candidates=cands,
                        temperature=float(body.get("temperature", 1.0)),
                    )
                )
                self._send_json(HTTPStatus.OK, asdict(ranked))
                return

            if path == "/api/quota/allocate":
                buckets = tuple(
                    LotSupplyBucket(
                        lot_id=str(b["lot_id"]),
                        origin_region=str(b.get("origin_region", "unknown")),
                        grade_tier=str(b.get("grade_tier", "First")),
                        available_grams=int(b.get("available_grams", 0)),
                        box_grams=int(b.get("box_grams", 100)),
                        score_weight=float(b.get("score_weight", 1.0)),
                        priority_rank=int(b.get("priority_rank", 1)),
                    )
                    for b in body.get("buckets", [])
                )
                receipt = coord.quota_divider.allocate(
                    QuotaAllocationRequest(
                        request_id=str(body.get("request_id", "REQ-QUOTA")),
                        target_total_units=int(body.get("target_total_units", 0)),
                        unit_mode=str(body.get("unit_mode", "grams")),
                        buckets=buckets,
                    )
                )
                self._send_json(HTTPStatus.OK, asdict(receipt))
                return

            if path in {"/api/shipment/box-order", "/api/shipment/create", "/api/box-shipment/create"}:
                order = coord.create_box_shipment(body)
                self._send_json(HTTPStatus.OK, order)
                return

            if path == "/api/policy/publish":
                res = coord.publish_policy(
                    expected_version=int(body["expected_version"]),
                    edition_code=str(body["edition_code"]),
                    payload=dict(body["payload"]),
                    notes=str(body.get("notes", "")),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/policy/rollback":
                res = coord.rollback_policy(
                    expected_version=int(body["expected_version"]),
                    target_version=int(body["target_version"]),
                    notes=str(body.get("notes", "")),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/dispatch/export":
                output_name = str(body.get("filename", "dispatch_export.json"))
                safe_name = Path(output_name).name or "dispatch_export.json"
                export_path = coord._export_dir / safe_name
                receipt = coord.dispatch_log.export_atomic_json(export_path)
                self._send_json(HTTPStatus.OK, asdict(receipt))
                return

            if path == "/api/eval/probe":
                report = coord.run_eval_from_payload(
                    cases_raw=list(body.get("cases", [])),
                    top_k=int(body.get("top_k", 5)),
                )
                self._send_json(HTTPStatus.OK, report)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
        except StalePolicyVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": exc.code,
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                    "detail": str(exc),
                },
            )
        except LedgerChainIntegrityError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": exc.code,
                    "broken_slip_ids": list(exc.broken_slip_ids),
                    "detail": str(exc),
                },
            )
        except InventoryOverdraftError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error": exc.code, "detail": str(exc)},
            )
        except BoxShipmentRequestError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": exc.code, "detail": str(exc)},
            )
        except (KeyError, ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "INTERNAL_ERROR", "detail": str(exc)})


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    coordinator: TruffleRecallCoordinator | None = None,
) -> TruffleHttpServer:
    """Instantiate a ThreadingHTTPServer bound to the provided coordinator."""
    coord = coordinator or TruffleRecallCoordinator()
    return TruffleHttpServer((host, port), coord)
