"""Top-level workflow coordinator wiring all eight independent truffle recall subsystems."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .aroma_ips_ranker import AromaIpsRankerService, RankCandidate, RankingBatchRequest
from .box_shipment import (
    BoxShipmentRequest,
    BoxShipmentService,
    BoxUnit,
    LotRankRef,
    PreBlockedLot,
    SqliteBoxInventoryStore,
)
from .closed_season_gate import (
    ClosedSeasonGateService,
    ColdChainPolicy,
    LotComplianceInput,
    SeasonBanWindow,
)
from .forage_multi_hit import ForageMultiHitService, MultiHitRecallRequest, TruffleLotFeature
from .lot_quota_divider import LotQuotaDividerService, LotSupplyBucket, QuotaAllocationRequest
from .season_ban_registry import (
    PolicyEdition,
    PublishPolicyRequest,
    RollbackPolicyRequest,
    SeasonBanRegistryService,
    StalePolicyVersionError,
)
from .sqlite_ledger import SqliteWalLedger
from .truffle_dispatch_log import TruffleDispatchLogService
from .truffle_eval_probe import EvalQueryCase, TruffleEvalProbeService
from .truffle_intent_lexer import ChefQueryRequest, TruffleIntentLexerService


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class TruffleRecallCoordinator:
    """Orchestrates end-to-end fresh truffle search, gating, IPS ranking, quota division, and logging."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        lots_path: str | Path | None = None,
        export_dir: str | Path | None = None,
        box_inventory_path: str | Path | None = None,
    ) -> None:
        root = _default_repo_root()
        self._db_path = Path(db_path) if db_path is not None else Path(
            os.environ.get("TRUFFLE_DB_PATH", str(root / "tmp_truffle_recall.sqlite3"))
        )
        self._policy_path = Path(policy_path) if policy_path is not None else Path(
            os.environ.get("TRUFFLE_POLICY_PATH", str(root / "configs" / "season_policy.json"))
        )
        self._lots_path = Path(lots_path) if lots_path is not None else Path(
            os.environ.get("TRUFFLE_LOTS_PATH", str(root / "configs" / "truffle_lots.json"))
        )
        self._box_inventory_path = (
            Path(box_inventory_path)
            if box_inventory_path is not None
            else Path(os.environ.get("TRUFFLE_BOX_INVENTORY_PATH", str(root / "configs" / "box_inventory.json")))
        )
        self._export_dir = Path(export_dir) if export_dir is not None else Path(
            os.environ.get("TRUFFLE_EXPORT_DIR", str(root / "tmp_exports"))
        )

        self.ledger = SqliteWalLedger(self._db_path)
        self.lexer = TruffleIntentLexerService()
        self.recall = ForageMultiHitService()
        self.gate = ClosedSeasonGateService()
        self.ranker = AromaIpsRankerService()
        self.quota_divider = LotQuotaDividerService()
        self.dispatch_log = TruffleDispatchLogService(self.ledger)
        self.registry = SeasonBanRegistryService(self.ledger)
        self.registry.attach_downstream_services(self.gate, self.ranker, self.dispatch_log)
        self.eval_probe = TruffleEvalProbeService()

        self._lots_catalog = self._load_lots_from_json(self._lots_path)
        seed_policy = self._load_json_dict(self._policy_path)
        self.registry.ensure_seeded(
            seed_payload=seed_policy,
            edition_code=str(seed_policy.get("edition_code", "2026-WINTER-STD")),
        )

        # Per-box shipping subsystem sharing the same WAL ledger and hash chain.
        self.box_inventory_store = SqliteBoxInventoryStore(self.ledger)
        self.box_shipment = BoxShipmentService(
            ledger=self.ledger,
            dispatch_log=self.dispatch_log,
            inventory=self.box_inventory_store,
        )
        self._seed_box_inventory()

    @staticmethod
    def _load_json_dict(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {
                "edition_code": "2026-FALLBACK",
                "max_cold_temp_c": 4.0,
                "require_telemetry": True,
                "rrf_k": 60,
                "ips_min_propensity": 0.05,
                "ips_cap_weight": 10.0,
                "season_bans": [],
            }
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def load_lots_payload(raw_items: list[dict[str, Any]]) -> list[TruffleLotFeature]:
        """Convert JSON lot dictionaries into typed TruffleLotFeature records."""
        lots: list[TruffleLotFeature] = []
        for item in raw_items:
            lots.append(
                TruffleLotFeature(
                    lot_id=str(item["lot_id"]),
                    species=str(item["species"]),
                    origin_region=str(item["origin_region"]),
                    terroir_tags=tuple(str(t) for t in item.get("terroir_tags", ())),
                    grade_tier=str(item.get("grade_tier", "First")),
                    available_grams=int(item.get("available_grams", 0)),
                    box_grams=max(1, int(item.get("box_grams", 100))),
                    harvest_utc=str(item.get("harvest_utc", "")),
                    transit_temp_c=float(item["transit_temp_c"]) if item.get("transit_temp_c") is not None else None,
                    propensity=float(item.get("propensity", 0.5)),
                    base_logit=float(item.get("base_logit", 1.0)),
                    aroma_vector=tuple(float(v) for v in item.get("aroma_vector", ())),
                    chef_affinity=float(item.get("chef_affinity", 0.5)),
                )
            )
        return lots

    def _load_lots_from_json(self, path: Path) -> list[TruffleLotFeature]:
        if not path.is_file():
            return []
        return self.load_lots_payload(json.loads(path.read_text(encoding="utf-8")))

    def _derive_boxes_from_lots(self) -> list[BoxUnit]:
        """Synthesize one sealed box per nominal box batch when no box manifest exists."""
        boxes: list[BoxUnit] = []
        for lot in self._lots_catalog:
            box_size = max(1, int(lot.box_grams))
            box_count = max(0, int(lot.available_grams) // box_size)
            for index in range(1, box_count + 1):
                boxes.append(
                    BoxUnit(
                        box_id=f"BOX-{lot.lot_id}-{index:02d}",
                        lot_id=lot.lot_id,
                        nominal_grams=box_size,
                        actual_grams=box_size,
                        packed_utc=str(lot.harvest_utc),
                    )
                )
        return boxes

    def _seed_box_inventory(self) -> int:
        """Load physical per-box actual weights from config, falling back to lot specs."""
        if self._box_inventory_path.is_file():
            raw_rows = json.loads(self._box_inventory_path.read_text(encoding="utf-8"))
            boxes = [
                BoxUnit(
                    box_id=str(row["box_id"]),
                    lot_id=str(row["lot_id"]),
                    nominal_grams=int(row.get("nominal_grams", row.get("box_grams", row["actual_grams"]))),
                    actual_grams=int(row["actual_grams"]),
                    packed_utc=str(row.get("packed_utc", "")),
                )
                for row in raw_rows
            ]
        else:
            boxes = self._derive_boxes_from_lots()
        return self.box_shipment.seed_boxes(boxes)

    def create_box_shipment(
        self,
        request_payload: dict[str, Any],
        lots_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run the existing procurement flow and issue a per-box shipping order.

        The pipeline is lexer -> three-path recall -> compliance gate -> IPS
        aroma ranking; the ranked lots and the physical box inventory (with
        actual weighed weights) are then handed to ``BoxShipmentService``,
        which decides whole-box vs break-box loading, enforces the ledger
        chain gate, re-checks post-rank temperatures, and commits stock
        atomically.
        """
        edition = self.active_policy()
        lots_override = lots_override if lots_override is not None else request_payload.get("lots")
        # A caller-supplied threshold applies to BOTH the upstream gate and the
        # post-rank packing recheck, so inject it as the lexer override first.
        flow_payload = dict(request_payload)
        if request_payload.get("max_temp_c") is not None:
            flow_payload["max_temp_c_override"] = request_payload["max_temp_c"]
        flow = self.run_procurement_flow(
            flow_payload,
            lots_override=lots_override,
            record_slips=False,
        )
        resolved_lots = (
            self.load_lots_payload(lots_override)
            if lots_override is not None
            else list(self._lots_catalog)
        )
        temp_by_lot = {lot.lot_id: lot.transit_temp_c for lot in resolved_lots}
        lot_meta = {
            lot.lot_id: (lot.species, lot.origin_region, lot.grade_tier)
            for lot in resolved_lots
        }

        requested_grams = int(
            request_payload.get("requested_grams")
            or request_payload.get("target_grams")
            or flow["intent"]["requested_grams"]
        )
        max_temp_c = float(
            request_payload.get("max_temp_c", flow["intent"]["max_temp_c"])
        )

        ranked_lots = tuple(
            LotRankRef(
                lot_id=str(row["lot_id"]),
                rank_position=int(row["rank_position"]),
                transit_temp_c=temp_by_lot.get(str(row["lot_id"])),
                species=lot_meta.get(str(row["lot_id"]), ("", "", ""))[0],
                origin_region=lot_meta.get(str(row["lot_id"]), ("", "", ""))[1],
                grade_tier=lot_meta.get(str(row["lot_id"]), ("", "", ""))[2],
                aroma_score=float(row.get("calibrated_prob", 0.0)),
            )
            for row in flow["compliant_pool"]
        )

        raw_temperatures = dict(request_payload.get("packing_telemetry", {}) or {})
        temperatures: dict[str, float | None] = {}
        for lot_id, value in raw_temperatures.items():
            if value is None:
                temperatures[str(lot_id)] = None
            else:
                temperatures[str(lot_id)] = float(value)

        inline_boxes = tuple(
            BoxUnit(
                box_id=str(box["box_id"]),
                lot_id=str(box["lot_id"]),
                nominal_grams=int(
                    box.get("nominal_grams", box.get("nominal", box.get("box_grams", box["actual_grams"])))
                ),
                actual_grams=int(box.get("actual_grams", box.get("actual", box.get("box_grams", 0)))),
                packed_utc=str(box.get("packed_utc", "")),
            )
            for box in request_payload.get("boxes", []) or []
        )

        pre_blocked = tuple(
            PreBlockedLot(
                lot_id=str(blocked["lot_id"]),
                reason_code=str(blocked["primary_status"]),
                detail=";".join(str(match.get("rule_id", "")) for match in blocked.get("matched_rules", [])),
            )
            for blocked in flow["blocked_intercepts"]
        )

        shipment_request = BoxShipmentRequest(
            request_id=str(request_payload.get("request_id", flow["request_id"])),
            requested_grams=requested_grams,
            ranked_lots=ranked_lots,
            config_hash=edition.config_hash,
            chef_id=str(request_payload.get("chef_id", "CHEF-DEFAULT")),
            max_temp_c=max_temp_c,
            temperatures=temperatures,
            boxes=inline_boxes,
            allow_break_box=bool(request_payload.get("allow_break_box", True)),
            whole_match_tolerance_grams=int(
                request_payload.get(
                    "whole_match_tolerance_grams",
                    request_payload.get("match_tolerance_grams", 0),
                )
            ),
            max_whole_overfill_grams=request_payload.get("max_whole_overfill_grams"),
            pre_blocked_lots=pre_blocked,
            shipment_id=request_payload.get("shipment_id"),
        )

        order = self.box_shipment.create_shipment(shipment_request)
        result = asdict(order)
        result["procurement"] = {
            "policy_version": edition.version,
            "config_hash": edition.config_hash,
            "intent": flow["intent"],
            "aroma_rank_order": [str(row["lot_id"]) for row in flow["compliant_pool"]],
            "initial_gate_blocked": flow["blocked_intercepts"],
        }
        return result

    # Wording alias for callers that name the artifact a shipping order.
    create_box_shipping_order = create_box_shipment

    @staticmethod
    def build_gate_policy(edition: PolicyEdition) -> ColdChainPolicy:
        """Build ColdChainPolicy object from an active PolicyEdition."""
        payload = edition.payload
        bans = tuple(
            SeasonBanWindow(
                rule_id=str(row["rule_id"]),
                region=str(row["region"]),
                species=str(row["species"]),
                ban_start_utc=str(row["ban_start_utc"]),
                ban_end_utc=str(row["ban_end_utc"]),
                authority=str(row.get("authority", "")),
            )
            for row in payload.get("season_bans", [])
        )
        return ColdChainPolicy(
            version=edition.version,
            config_hash=edition.config_hash,
            max_cold_temp_c=float(payload.get("max_cold_temp_c", 4.0)),
            require_telemetry=bool(payload.get("require_telemetry", True)),
            season_bans=bans,
        )

    def active_policy(self) -> PolicyEdition:
        """Fetch currently active policy edition."""
        edition = self.registry.get_active_policy()
        if edition is None:
            raise RuntimeError("No active policy edition found in registry.")
        return edition

    def run_procurement_flow(
        self,
        request_payload: dict[str, Any],
        lots_override: list[dict[str, Any]] | None = None,
        unit_mode: str = "grams",
        record_slips: bool = True,
    ) -> dict[str, Any]:
        """Execute full 8-module workflow from chef query to ranked compliant pool and dispatch slips."""
        edition = self.active_policy()
        gate_policy = self.build_gate_policy(edition)
        lots = self.load_lots_payload(lots_override) if lots_override is not None else list(self._lots_catalog)
        lot_map = {lot.lot_id: lot for lot in lots}

        chef_req = ChefQueryRequest(
            request_id=str(request_payload.get("request_id", "REQ-AUTO")),
            chef_id=str(request_payload.get("chef_id", "CHEF-DEFAULT")),
            raw_query=str(request_payload.get("raw_query", "")),
            order_utc=str(request_payload.get("order_utc", "")),
            desired_aroma=tuple(float(v) for v in request_payload.get("desired_aroma", ())),
            requested_grams_override=request_payload.get("requested_grams_override"),
            max_temp_c_override=request_payload.get("max_temp_c_override"),
        )
        intent = self.lexer.parse(chef_req)

        recall_req = MultiHitRecallRequest(
            request_id=intent.request_id,
            chef_id=intent.chef_id,
            search_terms=intent.search_terms,
            species_code=intent.species_code,
            origin_regions=intent.origin_regions,
            desired_aroma=intent.desired_aroma,
            top_k=max(1, len(lots)),
            rrf_k=int(edition.payload.get("rrf_k", 60)),
        )
        recall_result = self.recall.search(lots, recall_req)
        hit_by_lot = {hit.lot_id: hit for hit in recall_result.hits}

        gate_inputs = [
            LotComplianceInput(
                lot_id=hit.lot_id,
                species=lot_map[hit.lot_id].species,
                origin_region=lot_map[hit.lot_id].origin_region,
                check_utc=intent.order_utc,
                transit_temp_c=lot_map[hit.lot_id].transit_temp_c,
                max_allowed_temp_c=intent.max_temp_c,
            )
            for hit in recall_result.hits
        ]
        compliant_verdicts, blocked_verdicts = self.gate.evaluate_batch(gate_inputs, gate_policy)

        rank_candidates = tuple(
            RankCandidate(
                lot_id=v.lot_id,
                base_logit=lot_map[v.lot_id].base_logit,
                rrf_score=hit_by_lot[v.lot_id].rrf_score,
                propensity=lot_map[v.lot_id].propensity,
                aroma_readings=lot_map[v.lot_id].aroma_vector,
                reading_mask=tuple(True for _ in lot_map[v.lot_id].aroma_vector),
            )
            for v in compliant_verdicts
        )
        rank_result = self.ranker.rank_batch(
            RankingBatchRequest(
                request_id=intent.request_id,
                config_hash=edition.config_hash,
                candidates=rank_candidates,
                min_propensity=float(edition.payload.get("ips_min_propensity", 0.05)),
                cap_weight=float(edition.payload.get("ips_cap_weight", 10.0)),
            )
        )

        supply_buckets = tuple(
            LotSupplyBucket(
                lot_id=ranked.lot_id,
                origin_region=lot_map[ranked.lot_id].origin_region,
                grade_tier=lot_map[ranked.lot_id].grade_tier,
                available_grams=lot_map[ranked.lot_id].available_grams,
                box_grams=lot_map[ranked.lot_id].box_grams,
                score_weight=max(1e-6, ranked.calibrated_prob),
                priority_rank=ranked.rank_position,
            )
            for ranked in rank_result.ranked_lots
        )
        target_units = (
            max(1, intent.requested_grams // 120) if unit_mode == "boxes" else intent.requested_grams
        )
        quota_receipt = self.quota_divider.allocate(
            QuotaAllocationRequest(
                request_id=intent.request_id,
                target_total_units=target_units,
                unit_mode=unit_mode,
                buckets=supply_buckets,
            )
        )
        alloc_by_lot = {a.lot_id: a for a in quota_receipt.allocations}

        slips: list[dict[str, Any]] = []
        if record_slips:
            for verdict in blocked_verdicts:
                slip = self.dispatch_log.record_slip(
                    request_id=intent.request_id,
                    lot_id=verdict.lot_id,
                    decision="INTERCEPT",
                    reason_code=verdict.reason_code,
                    allocated_grams=0,
                    allocated_boxes=0,
                    config_hash=edition.config_hash,
                    payload={"matched_rules": [m.rule_id for m in verdict.matched_rules]},
                )
                slips.append(asdict(slip))
            for ranked in rank_result.ranked_lots:
                alloc = alloc_by_lot.get(ranked.lot_id)
                grams = alloc.allocated_grams if alloc else 0
                boxes = alloc.allocated_boxes if alloc else 0
                slip = self.dispatch_log.record_slip(
                    request_id=intent.request_id,
                    lot_id=ranked.lot_id,
                    decision="RELEASE",
                    reason_code="PASS_DIRECT_FORAGE",
                    allocated_grams=grams,
                    allocated_boxes=boxes,
                    config_hash=edition.config_hash,
                    payload={"rank_position": ranked.rank_position, "calibrated_prob": ranked.calibrated_prob},
                )
                slips.append(asdict(slip))

        return {
            "request_id": intent.request_id,
            "policy_version": edition.version,
            "config_hash": edition.config_hash,
            "intent": {
                "normalized_query": intent.normalized_query,
                "species_code": intent.species_code,
                "origin_regions": list(intent.origin_regions),
                "requested_grams": intent.requested_grams,
                "grade_tier": intent.grade_tier,
                "max_temp_c": intent.max_temp_c,
                "order_utc": intent.order_utc,
                "diagnostics": [asdict(d) for d in intent.diagnostics],
            },
            "recall_hits": [asdict(h) for h in recall_result.hits],
            "compliant_pool": [asdict(r) for r in rank_result.ranked_lots],
            "blocked_intercepts": [
                {
                    "lot_id": v.lot_id,
                    "primary_status": v.primary_status.value,
                    "primary_priority": v.primary_priority,
                    "matched_rules": [asdict(m) for m in v.matched_rules],
                }
                for v in blocked_verdicts
            ],
            "quota_receipt": asdict(quota_receipt),
            "dispatch_slips": slips,
        }

    def publish_policy(
        self,
        expected_version: int,
        edition_code: str,
        payload: dict[str, Any],
        notes: str = "",
    ) -> dict[str, Any]:
        """Publish a new policy edition and return broadcast invalidation report."""
        res = self.registry.publish_policy(
            PublishPolicyRequest(
                expected_version=expected_version,
                edition_code=edition_code,
                payload=payload,
                notes=notes,
            )
        )
        return {
            "action": res.action,
            "edition": asdict(res.edition),
            "cleared_by_module": res.cleared_by_module,
        }

    def rollback_policy(
        self,
        expected_version: int,
        target_version: int,
        notes: str = "",
    ) -> dict[str, Any]:
        """Roll back policy to an earlier version and broadcast cache invalidation."""
        res = self.registry.rollback_policy(
            RollbackPolicyRequest(
                expected_version=expected_version,
                target_version=target_version,
                notes=notes,
            )
        )
        return {
            "action": res.action,
            "edition": asdict(res.edition),
            "cleared_by_module": res.cleared_by_module,
        }

    def run_eval_from_payload(self, cases_raw: list[dict[str, Any]], top_k: int = 5) -> dict[str, Any]:
        """Run offline evaluation probe over raw dictionary cases."""
        cases = [
            EvalQueryCase(
                query_id=str(item["query_id"]),
                predicted_lot_ids=tuple(str(x) for x in item.get("predicted_lot_ids", ())),
                relevant_lot_ids=tuple(str(x) for x in item.get("relevant_lot_ids", ())),
                banned_lot_ids=tuple(str(x) for x in item.get("banned_lot_ids", ())),
                intercepted_lot_ids=tuple(str(x) for x in item.get("intercepted_lot_ids", ())),
            )
            for item in cases_raw
        ]
        report = self.eval_probe.evaluate_suite(cases, top_k=top_k)
        return asdict(report)

    def run_demo_suite(self) -> dict[str, Any]:
        """Execute standard demo run over bundled sample_data and export ledger JSON."""
        root = _default_repo_root()
        req_file = root / "sample_data" / "chef_requests_dirty.json"
        eval_file = root / "sample_data" / "eval_benchmark_mixed.json"
        requests = json.loads(req_file.read_text(encoding="utf-8"))
        eval_cases = json.loads(eval_file.read_text(encoding="utf-8"))

        flow_results = [self.run_procurement_flow(req) for req in requests]
        eval_report = self.run_eval_from_payload(eval_cases, top_k=3)

        # Per-box shipping order demo: 500g Alba order with actual box weights,
        # plus a post-rank over-temperature exclusion drill.
        box_order = self.create_box_shipment(
            {
                "request_id": "REQ-DEMO-BOX-001",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 阿尔巴白松露 Tuber magnatum 500g <=4.0℃",
                "order_utc": "2026-12-05T10:30:00Z",
                "whole_match_tolerance_grams": 0,
            }
        )
        hot_exclusion_order = self.create_box_shipment(
            {
                "request_id": "REQ-DEMO-BOX-002-HOT",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 250g <=4.0℃",
                "order_utc": "2026-12-05T10:45:00Z",
                "packing_telemetry": {"LOT-ALBA-2612-01": 4.7},
            }
        )
        box_shipment_demo = {
            "box_order": {
                "shipment_id": box_order["shipment_id"],
                "packing_decision": box_order["packing_decision"],
                "fulfillment_status": box_order["fulfillment_status"],
                "requested_grams": box_order["requested_grams"],
                "shipped_grams": box_order["shipped_grams"],
                "whole_box_count": box_order["whole_box_count"],
                "broken_box_count": box_order["broken_box_count"],
                "lot_totals": box_order["lot_summaries"],
                "chain_valid": box_order["chain_valid"],
            },
            "post_rank_hot_exclusion": {
                "shipment_id": hot_exclusion_order["shipment_id"],
                "excluded_lots": hot_exclusion_order["excluded_lots"],
                "shipped_grams": hot_exclusion_order["shipped_grams"],
                "used_lot_ids": [s["lot_id"] for s in hot_exclusion_order["lot_summaries"]],
                "chain_valid": hot_exclusion_order["chain_valid"],
            },
        }

        export_path = self._export_dir / "demo_dispatch_ledger.json"
        export_receipt = self.dispatch_log.export_atomic_json(export_path)
        chain_check = self.dispatch_log.verify_chain()

        return {
            "storage": asdict(self.ledger.status()),
            "policy_version": self.active_policy().version,
            "processed_requests": len(flow_results),
            "first_request_summary": {
                "request_id": flow_results[0]["request_id"],
                "compliant_count": len(flow_results[0]["compliant_pool"]),
                "blocked_count": len(flow_results[0]["blocked_intercepts"]),
                "conservation_ok": flow_results[0]["quota_receipt"]["conservation_ok"],
            },
            "box_shipment_demo": box_shipment_demo,
            "eval_report": eval_report,
            "chain_verification": asdict(chain_check),
            "export_receipt": asdict(export_receipt),
        }

    def run_degraded_suite(self) -> dict[str, Any]:
        """Exercise dirty/degraded scenarios across all modules and report invariants."""
        root = _default_repo_root()
        dirty_lots_file = root / "sample_data" / "truffle_lots_telemetry.json"
        dirty_lots = self.load_lots_payload(json.loads(dirty_lots_file.read_text(encoding="utf-8")))

        # 1. Scale invariance check (BM25 * 1000.0)
        base_req = MultiHitRecallRequest(
            request_id="DEGRADED-SCALE",
            chef_id="CHEF-PARIS-09",
            search_terms=("alba", "white_truffle", "perigord"),
            species_code="tuber_magnatum",
            origin_regions=("piedmont_alba",),
            desired_aroma=(0.95, 0.88, 0.75, 0.60, 0.96, 0.85, 0.95, 0.72),
            top_k=5,
            channel_multipliers=(1.0, 1.0, 1.0),
        )
        scaled_req = MultiHitRecallRequest(
            request_id="DEGRADED-SCALE-1000X",
            chef_id="CHEF-PARIS-09",
            search_terms=("alba", "white_truffle", "perigord"),
            species_code="tuber_magnatum",
            origin_regions=("piedmont_alba",),
            desired_aroma=(0.95, 0.88, 0.75, 0.60, 0.96, 0.85, 0.95, 0.72),
            top_k=5,
            channel_multipliers=(1000.0, 1.0, 1.0),
        )
        r_base = [h.lot_id for h in self.recall.search(dirty_lots, base_req).hits]
        r_scaled = [h.lot_id for h in self.recall.search(dirty_lots, scaled_req).hits]

        # 2. Dual-rule collision (closed season + 6.9C thermal excursion)
        edition = self.active_policy()
        policy = self.build_gate_policy(edition)
        dual_hit_lot = dirty_lots[0]
        verdict = self.gate.evaluate_lot(
            LotComplianceInput(
                lot_id=dual_hit_lot.lot_id,
                species=dual_hit_lot.species,
                origin_region=dual_hit_lot.origin_region,
                check_utc=dual_hit_lot.harvest_utc,
                transit_temp_c=dual_hit_lot.transit_temp_c,
            ),
            policy,
        )

        # 3. Extreme logits +/-500 LogSumExp stability & batch invariance
        lse_val = self.ranker.stable_logsumexp([lot.base_logit for lot in dirty_lots])
        lse_oracle = self.ranker.decimal_logsumexp_oracle([lot.base_logit for lot in dirty_lots])

        # 4. Stale optimistic lock rejection
        stale_rejected = False
        try:
            self.registry.publish_policy(
                PublishPolicyRequest(
                    expected_version=0,
                    edition_code="STALE-TEST",
                    payload=edition.payload,
                )
            )
        except StalePolicyVersionError:
            stale_rejected = True

        # 5. Degenerate eval suite
        eval_file = root / "sample_data" / "eval_benchmark_mixed.json"
        eval_res = self.run_eval_from_payload(json.loads(eval_file.read_text(encoding="utf-8")), top_k=3)

        return {
            "scale_invariance_ok": r_base == r_scaled,
            "dual_collision_primary": verdict.primary_status.value,
            "dual_collision_matched_count": len(verdict.matched_rules),
            "extreme_lse_abs_diff": abs(lse_val - lse_oracle),
            "stale_version_rejected": stale_rejected,
            "eval_empty_relevant_count": eval_res["empty_relevant_count"],
            "eval_empty_predictions_count": eval_res["empty_predictions_count"],
            "eval_all_negative_count": eval_res["all_negative_count"],
        }
