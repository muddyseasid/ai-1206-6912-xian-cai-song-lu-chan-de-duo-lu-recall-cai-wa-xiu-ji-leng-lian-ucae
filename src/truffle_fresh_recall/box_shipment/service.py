"""Box shipment service: chain-gated, temperature-safe, concurrency-safe orders.

Pipeline per :meth:`BoxShipmentService.create_shipment`:

1. **Ledger chain gate** — verify the existing tamper-evident dispatch hash
   chain (linkage, SHA-256 digests, duplicate digests / branch points).
   Out-of-order or forked chains raise :class:`LedgerChainIntegrityError`
   *before* any inventory read-commit or ledger append; stock never moves.
2. **Post-rank thermal re-check** — fresh probe readings (or catalog temps)
   are applied to the aroma-ranked lots.  A lot observed strictly above the
   active ``max_temp_c`` is excluded from the packing plan, from inventory
   deduction, and recorded as an ``INTERCEPT`` slip.
3. **Pure box packing** — :func:`plan_box_packing` combines aroma rank order
   with actual box weights to decide whole-box vs break-box loading.
4. **Atomic inventory commit** — the store applies conditional deductions
   inside a write transaction (or an in-memory lock), so concurrent orders
   cannot overdraw a lot or box.
5. **Hash-chain ledger recording** — one ``RELEASE`` slip per shipped lot
   carrying the actual packed grams and box counts, plus ``INTERCEPT`` slips
   for pre-gate and post-rank blocks.
6. Build and persist the immutable :class:`BoxShipmentOrder`.

A process-wide re-entrant lock serializes the chain-check → commit →
ledger-append critical section for this service instance; the SQLite
conditional updates additionally protect against cross-process contention.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, replace
from datetime import datetime, timezone
from typing import Any, Callable

from ..sqlite_ledger import SqliteWalLedger
from ..truffle_dispatch_log import TruffleDispatchLogService
from ..truffle_dispatch_log.contracts import LedgerVerificationResult
from .contracts import (
    BoxPackingPolicy,
    BoxShipmentRequest,
    BoxShipmentRequestError,
    BoxShipmentOrder,
    BoxUnit,
    ExcludedLot,
    InventoryOverdraftError,
    LedgerChainIntegrityError,
    LotRankRef,
    PreBlockedLot,
    ShipmentLotSummary,
    ShipmentReasonCode,
)
from .inventory import (
    BoxInventoryStore,
    InMemoryBoxInventoryStore,
    SqliteBoxInventoryStore,
    new_shipment_id,
)
from .packing import plan_box_packing


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class BoxShipmentService:
    """Creates per-box shipping orders backed by the procurement ledger."""

    def __init__(
        self,
        ledger: SqliteWalLedger | None = None,
        dispatch_log: TruffleDispatchLogService | None = None,
        inventory: BoxInventoryStore | None = None,
        clock: Callable[[], str] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._clock = clock or _utc_now
        self._orders: dict[str, BoxShipmentOrder] = {}

        if dispatch_log is not None:
            self.dispatch_log = dispatch_log
            self.ledger = ledger if ledger is not None else getattr(dispatch_log, "_ledger", None)
        else:
            self.ledger = ledger or SqliteWalLedger(":memory:")
            self.dispatch_log = TruffleDispatchLogService(self.ledger)

        if inventory is not None:
            self.inventory = inventory
        elif isinstance(self.ledger, SqliteWalLedger):
            self.inventory = SqliteBoxInventoryStore(self.ledger)
        else:  # pragma: no cover - defensive
            self.inventory = InMemoryBoxInventoryStore()

    # ------------------------------------------------------------------
    # Inventory helpers
    # ------------------------------------------------------------------

    def seed_boxes(self, boxes: Any, *, reset: bool = False) -> int:
        """Register physical boxes (``BoxUnit`` records) in the inventory."""
        return self.inventory.seed_boxes(tuple(boxes), reset=reset)

    def list_orders(self) -> tuple[BoxShipmentOrder, ...]:
        """Return all orders created by this service instance in creation order."""
        with self._lock:
            return tuple(self._orders.values())

    def list_order_documents(self) -> list[dict[str, Any]]:
        return self.inventory.list_order_documents()

    def lot_remaining_grams(self, lot_id: str) -> int:
        return self.inventory.lot_remaining_grams(lot_id)

    # ------------------------------------------------------------------
    # Chain integrity gate
    # ------------------------------------------------------------------

    def verify_chain_for_shipment(self) -> LedgerVerificationResult:
        """Verify the hash chain and additionally scan for forks/duplicate heads."""
        verification = self.dispatch_log.verify_chain()
        if not verification.valid:
            return verification

        rows = self.ledger.fetch_dispatch_slips(limit=100000) if self.ledger is not None else []
        digest_seen: set[str] = set()
        prev_owners: dict[str, list[str]] = {}
        fork_ids: list[str] = []
        for row in rows:
            digest = str(row["entry_digest"])
            slip_id = str(row["slip_id"])
            if digest in digest_seen:
                fork_ids.append(slip_id)
            digest_seen.add(digest)
            prev = str(row["prev_digest"])
            prev_owners.setdefault(prev, []).append(slip_id)

        # A valid linear chain has every prev_digest referenced by exactly one
        # successor (the genesis digest by the first entry only).  Two entries
        # sharing a prev is a fork/branch; an out-of-order linkage is already
        # reported by verify_chain above.
        for owners in prev_owners.values():
            if len(owners) > 1:
                fork_ids.extend(owners)
        if fork_ids:
            unique_ids = tuple(dict.fromkeys(fork_ids))
            return LedgerVerificationResult(
                valid=False,
                checked_slips=len(rows),
                broken_slip_ids=unique_ids,
                detail="Dispatch ledger chain contains a fork or duplicate chain head.",
            )
        return verification

    def _assert_chain_intact(self) -> LedgerVerificationResult:
        verification = self.verify_chain_for_shipment()
        if not verification.valid:
            raise LedgerChainIntegrityError(
                verification.detail or "hash chain verification failed",
                broken_slip_ids=tuple(verification.broken_slip_ids),
            )
        return verification

    # ------------------------------------------------------------------
    # Thermal re-check
    # ------------------------------------------------------------------

    @staticmethod
    def _finite_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if number != number or number in (float("inf"), float("-inf")):
            return None
        return number

    def _thermal_filter(
        self, request: BoxShipmentRequest
    ) -> tuple[tuple[Any, ...], tuple[ExcludedLot, ...]]:
        """Split ranked lots into eligible and post-rank over-temperature lots."""
        eligible: list[Any] = []
        excluded: list[ExcludedLot] = []
        for ref in request.ranked_lots:
            if ref.lot_id in request.temperatures:
                observed = self._finite_float(request.temperatures[ref.lot_id])
                source = "packing_telemetry"
            else:
                observed = self._finite_float(ref.transit_temp_c)
                source = "lot_telemetry"
            if observed is not None and observed > float(request.max_temp_c):
                excluded.append(
                    ExcludedLot(
                        lot_id=ref.lot_id,
                        rank_position=int(ref.rank_position),
                        reason_code=ShipmentReasonCode.POST_RANK_OVER_TEMP.value,
                        observed_temp_c=observed,
                        max_temp_c=float(request.max_temp_c),
                        detail=(
                            f"post-rank {source} temperature {observed}C strictly exceeds "
                            f"max {request.max_temp_c}C; excluded from shipment and deduction"
                        ),
                    )
                )
            else:
                eligible.append(ref)
        return tuple(eligible), tuple(excluded)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    @staticmethod
    def coerce_request(raw: BoxShipmentRequest | dict[str, Any]) -> BoxShipmentRequest:
        """Normalize a typed request or a plain JSON-style dictionary."""
        if isinstance(raw, BoxShipmentRequest):
            return raw
        if not isinstance(raw, dict):
            raise BoxShipmentRequestError("create_shipment expects a BoxShipmentRequest or a dict.")

        ranked: list[LotRankRef] = []
        for index, item in enumerate(raw.get("ranked_lots", ())):
            if isinstance(item, LotRankRef):
                ranked.append(item)
            elif isinstance(item, dict):
                temp = item.get("transit_temp_c", item.get("temp_c"))
                ranked.append(
                    LotRankRef(
                        lot_id=str(item["lot_id"]),
                        rank_position=int(item.get("rank_position", item.get("rank", index + 1))),
                        transit_temp_c=None if temp is None else float(temp),
                        species=str(item.get("species", "")),
                        origin_region=str(item.get("origin_region", "")),
                        grade_tier=str(item.get("grade_tier", "")),
                        aroma_score=float(item.get("aroma_score", item.get("calibrated_prob", 0.0))),
                    )
                )
            else:
                raise BoxShipmentRequestError("ranked_lots entries must be LotRankRef or mapping.")

        boxes: list[BoxUnit] = []
        for item in raw.get("boxes", ()):
            if isinstance(item, BoxUnit):
                boxes.append(item)
            elif isinstance(item, dict):
                actual = int(item.get("actual_grams", item.get("actual", item.get("box_grams", 0))))
                boxes.append(
                    BoxUnit(
                        box_id=str(item["box_id"]),
                        lot_id=str(item["lot_id"]),
                        nominal_grams=int(item.get("nominal_grams", item.get("nominal", actual))),
                        actual_grams=actual,
                        packed_utc=str(item.get("packed_utc", "")),
                    )
                )

        pre_blocked: list[PreBlockedLot] = []
        for item in raw.get("pre_blocked_lots", ()):
            if isinstance(item, PreBlockedLot):
                pre_blocked.append(item)
            elif isinstance(item, dict):
                pre_blocked.append(
                    PreBlockedLot(
                        lot_id=str(item["lot_id"]),
                        reason_code=str(item.get("reason_code", "PRE_GATE_BLOCK")),
                        detail=str(item.get("detail", "")),
                    )
                )

        raw_temps = raw.get("temperatures", raw.get("temperature_readings", {})) or {}
        temperatures = {
            str(lot_id): (None if value is None else float(value))
            for lot_id, value in dict(raw_temps).items()
        }

        target = raw.get("requested_grams", raw.get("target_grams", 0))
        return BoxShipmentRequest(
            request_id=str(raw.get("request_id", "REQ-BOX-AUTO")),
            requested_grams=int(target or 0),
            ranked_lots=tuple(ranked),
            config_hash=str(raw.get("config_hash", "")),
            chef_id=str(raw.get("chef_id", "CHEF-DEFAULT")),
            max_temp_c=float(raw.get("max_temp_c", 4.0)),
            temperatures=temperatures,
            boxes=tuple(boxes),
            allow_break_box=bool(raw.get("allow_break_box", True)),
            whole_match_tolerance_grams=int(
                raw.get("whole_match_tolerance_grams", raw.get("match_tolerance_grams", 0))
            ),
            max_whole_overfill_grams=raw.get("max_whole_overfill_grams"),
            pre_blocked_lots=tuple(pre_blocked),
            record_ledger_slips=bool(raw.get("record_ledger_slips", True)),
            shipment_id=raw.get("shipment_id"),
        )

    def create_shipment(self, request: BoxShipmentRequest | dict[str, Any]) -> BoxShipmentOrder:
        """Create a box shipping order after chain, thermal, packing, and commit gates."""
        request = self.coerce_request(request)
        if int(request.requested_grams) <= 0:
            raise BoxShipmentRequestError("requested_grams must be a positive integer.")
        if not request.ranked_lots:
            raise BoxShipmentRequestError("ranked_lots must contain at least one aroma-ranked lot.")

        shipment_id = request.shipment_id or new_shipment_id()
        recorded_utc = self._clock()
        config_hash = request.config_hash or "cfg-box-shipment"

        with self._lock:
            # 1) Chain gate FIRST: broken/out-of-order/forked ledger blocks the
            #    new order before any inventory state is read for mutation.
            chain_verification = self._assert_chain_intact()

            # Register any per-request box manifest (additive only).
            if request.boxes:
                self.inventory.seed_boxes(tuple(request.boxes))

            # 2) Current physical stock snapshot.
            stock = self.inventory.snapshot()
            stock_by_id = {row.box_id: row for row in stock}

            # 3) Post-rank thermal arbitration: hot lots are excluded entirely.
            eligible_refs, excluded_lots = self._thermal_filter(request)
            excluded_ids = {item.lot_id for item in excluded_lots}

            # 4) Pure deterministic packing using aroma rank + actual box weights.
            planner_boxes = tuple(row.as_unit() for row in stock)
            policy = BoxPackingPolicy(
                requested_grams=int(request.requested_grams),
                allow_break_box=bool(request.allow_break_box),
                whole_match_tolerance_grams=int(request.whole_match_tolerance_grams),
                max_whole_overfill_grams=request.max_whole_overfill_grams,
            )
            plan = plan_box_packing(
                requested_grams=int(request.requested_grams),
                ranked_lots=eligible_refs,
                boxes=planner_boxes,
                policy=policy,
            )

            # Attach immutable weighed packed weights from the stock record
            # (the planner sees current remaining weight; the line must report
            # the box's actual packed weight and the shipped portion).
            lines = list(plan.lines)
            enriched_lines = []
            for line in lines:
                stock_row = stock_by_id.get(line.box_id)
                if stock_row is not None:
                    # ``packed_grams`` is the box's original weighed packing
                    # weight (the gram basis required on the shipping order);
                    # the post-shipment remainder must be computed against the
                    # box's current balance (an already-opened box may have
                    # been partially consumed by an earlier order).
                    packed_grams = int(stock_row.packed_grams)
                    remaining_after = max(0, int(stock_row.remaining_grams) - int(line.shipped_grams))
                else:
                    packed_grams = int(line.box_actual_grams)
                    remaining_after = int(line.box_remaining_grams)
                enriched_lines.append(
                    replace(
                        line,
                        box_actual_grams=packed_grams,
                        box_remaining_grams=remaining_after,
                    )
                )
            lines = tuple(enriched_lines)

            # 5) Per-lot summaries at actual shipped grams.
            rank_of_lot = {ref.lot_id: int(ref.rank_position) for ref in request.ranked_lots}
            lot_order = [ref.lot_id for ref in sorted(
                request.ranked_lots, key=lambda r: (int(r.rank_position), r.lot_id)
            )]
            summaries: dict[str, dict[str, Any]] = {}
            for line in lines:
                bucket = summaries.setdefault(
                    line.lot_id,
                    {"whole": 0, "broken": 0, "grams": 0, "boxes": []},
                )
                if line.packing_mode == "BROKEN_BOX":
                    bucket["broken"] += 1
                else:
                    bucket["whole"] += 1
                bucket["grams"] += int(line.shipped_grams)
                bucket["boxes"].append(line.box_id)
            lot_summaries = tuple(
                ShipmentLotSummary(
                    lot_id=lot_id,
                    rank_position=rank_of_lot.get(lot_id, 10_000),
                    whole_boxes=int(bucket["whole"]),
                    broken_boxes=int(bucket["broken"]),
                    shipped_grams=int(bucket["grams"]),
                    deducted_grams=int(bucket["grams"]),
                    box_ids=tuple(bucket["boxes"]),
                )
                for lot_id, bucket in sorted(
                    summaries.items(),
                    key=lambda kv: (rank_of_lot.get(kv[0], 10_000), kv[0]),
                )
            )

            deducted_by_lot: dict[str, int] = {}
            for summary in lot_summaries:
                deducted_by_lot[summary.lot_id] = summary.deducted_grams

            # 6) Atomic inventory commit — overdraft raises and rolls back.
            self.inventory.commit_plan(
                shipment_id=shipment_id,
                lines=lines,
                deducted_by_lot=deducted_by_lot,
            )

            # 7) Append hash-chained ledger slips (still inside the process lock
            #    so the chain cannot fork from concurrent shipments here).
            slip_ids: list[str] = []
            if request.record_ledger_slips and self.dispatch_log is not None:
                for blocked in request.pre_blocked_lots:
                    slip = self.dispatch_log.record_slip(
                        request_id=request.request_id,
                        lot_id=blocked.lot_id,
                        decision="INTERCEPT",
                        reason_code=blocked.reason_code or ShipmentReasonCode.PRE_GATE_BLOCK.value,
                        allocated_grams=0,
                        allocated_boxes=0,
                        config_hash=config_hash,
                        payload={
                            "stage": "procurement_gate",
                            "shipment_id": shipment_id,
                            "detail": blocked.detail,
                        },
                    )
                    slip_ids.append(slip.slip_id)

                for excluded in excluded_lots:
                    slip = self.dispatch_log.record_slip(
                        request_id=request.request_id,
                        lot_id=excluded.lot_id,
                        decision="INTERCEPT",
                        reason_code=excluded.reason_code,
                        allocated_grams=0,
                        allocated_boxes=0,
                        config_hash=config_hash,
                        payload={
                            "stage": "post_rank_thermal_recheck",
                            "shipment_id": shipment_id,
                            "observed_temp_c": excluded.observed_temp_c,
                            "max_temp_c": excluded.max_temp_c,
                            "rank_position": excluded.rank_position,
                            "detail": excluded.detail,
                        },
                    )
                    slip_ids.append(slip.slip_id)

                for summary in lot_summaries:
                    slip = self.dispatch_log.record_slip(
                        request_id=request.request_id,
                        lot_id=summary.lot_id,
                        decision="RELEASE",
                        reason_code="BOX_SHIPMENT_RELEASE",
                        allocated_grams=int(summary.shipped_grams),
                        allocated_boxes=int(summary.whole_boxes + summary.broken_boxes),
                        config_hash=config_hash,
                        payload={
                            "stage": "box_shipment",
                            "shipment_id": shipment_id,
                            "rank_position": summary.rank_position,
                            "whole_boxes": summary.whole_boxes,
                            "broken_boxes": summary.broken_boxes,
                            "box_ids": list(summary.box_ids),
                            "grams_basis": "actual_box_packed_grams",
                            "packing_decision": plan.decision,
                        },
                    )
                    slip_ids.append(slip.slip_id)

            final_chain = self.dispatch_log.verify_chain() if self.dispatch_log is not None else chain_verification
            chain_valid = bool(final_chain.valid)

            order = BoxShipmentOrder(
                shipment_id=shipment_id,
                request_id=request.request_id,
                chef_id=request.chef_id,
                config_hash=config_hash,
                recorded_utc=recorded_utc,
                requested_grams=int(request.requested_grams),
                shipped_grams=int(plan.shipped_grams),
                whole_box_count=sum(1 for line in lines if line.packing_mode == "WHOLE_BOX"),
                broken_box_count=sum(1 for line in lines if line.packing_mode == "BROKEN_BOX"),
                packing_decision=plan.decision,
                fulfillment_status=plan.fulfillment_status,
                whole_match_tolerance_grams=int(plan.tolerance_grams),
                deviation_grams=int(plan.deviation_grams),
                shortfall_grams=int(plan.shortfall_grams),
                overfill_grams=int(plan.overfill_grams),
                lines=lines,
                lot_summaries=lot_summaries,
                excluded_lots=excluded_lots,
                pre_blocked_lots=tuple(request.pre_blocked_lots),
                dispatch_slip_ids=tuple(slip_ids),
                chain_valid=chain_valid,
                payload={
                    "chain_checked_slips": int(chain_verification.checked_slips),
                    "chain_valid_after_commit": chain_valid,
                    "excluded_lot_ids": sorted(excluded_ids),
                    "deducted_grams_by_lot": deducted_by_lot,
                },
            )

            self._orders[shipment_id] = order
            self.inventory.save_order_document(asdict(order))
            return order

    # Convenience aliases for callers using "order"/"shipping" wording.
    create_box_order = create_shipment
    create_order = create_shipment
    generate_shipment = create_shipment
    issue_shipment = create_shipment
