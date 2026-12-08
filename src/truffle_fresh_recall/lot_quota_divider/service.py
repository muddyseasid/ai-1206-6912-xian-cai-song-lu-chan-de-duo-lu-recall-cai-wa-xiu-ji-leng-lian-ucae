"""Conservation-exact Decimal Largest Remainder (Hamilton) allocator with capacity caps."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_FLOOR

from .contracts import (
    LotQuotaAllocation,
    LotSupplyBucket,
    QuotaAllocationRequest,
    QuotaDivisionReceipt,
)


class LotQuotaDividerService:
    """Allocates integer grams or boxes across compliant truffle lots with zero rounding drift."""

    @staticmethod
    def _bucket_capacity(bucket: LotSupplyBucket, unit_mode: str) -> int:
        if bucket.available_grams <= 0:
            return 0
        if unit_mode == "boxes":
            box_size = max(1, int(bucket.box_grams))
            return bucket.available_grams // box_size
        return int(bucket.available_grams)

    @staticmethod
    def _sanitize_weight(weight: float) -> Decimal:
        if not math.isfinite(weight) or weight <= 0.0:
            return Decimal("0")
        return Decimal(str(weight))

    def allocate(self, request: QuotaAllocationRequest) -> QuotaDivisionReceipt:
        """Divide requested units via Decimal Hamilton method respecting per-lot inventory caps."""
        unit_mode = "boxes" if request.unit_mode == "boxes" else "grams"
        requested = max(0, int(request.target_total_units))
        buckets = list(request.buckets)

        capacities = {b.lot_id: self._bucket_capacity(b, unit_mode) for b in buckets}
        total_capacity = sum(capacities.values())
        effective_target = min(requested, total_capacity)
        shortfall = max(0, requested - total_capacity)

        if not buckets or effective_target == 0:
            empty_allocs = tuple(
                LotQuotaAllocation(
                    lot_id=b.lot_id,
                    origin_region=b.origin_region,
                    grade_tier=b.grade_tier,
                    allocated_units=0,
                    allocated_grams=0,
                    allocated_boxes=0,
                    capacity_units=capacities[b.lot_id],
                    exact_share="0",
                    remainder_applied=False,
                )
                for b in buckets
            )
            return QuotaDivisionReceipt(
                request_id=request.request_id,
                unit_mode=unit_mode,
                requested_units=requested,
                effective_target_units=effective_target,
                total_allocated_units=0,
                total_allocated_grams=0,
                total_allocated_boxes=0,
                conservation_ok=(effective_target == 0),
                shortfall_units=shortfall,
                allocations=empty_allocs,
            )

        weights = {b.lot_id: self._sanitize_weight(b.score_weight) for b in buckets}
        if sum(weights.values()) == Decimal("0"):
            weights = {b.lot_id: Decimal("1") if capacities[b.lot_id] > 0 else Decimal("0") for b in buckets}

        allocated: dict[str, int] = {b.lot_id: 0 for b in buckets}
        exact_shares: dict[str, Decimal] = {b.lot_id: Decimal("0") for b in buckets}
        remainder_flags: dict[str, bool] = {b.lot_id: False for b in buckets}

        remaining = effective_target
        active_ids = [b.lot_id for b in buckets if capacities[b.lot_id] > 0]

        # Iterative cap-aware water-filling followed by exact Hamilton remainder distribution.
        while remaining > 0 and active_ids:
            active_weight_sum = sum(weights[lid] for lid in active_ids)
            if active_weight_sum <= Decimal("0"):
                active_weight_sum = Decimal(len(active_ids))
                local_weights = {lid: Decimal("1") for lid in active_ids}
            else:
                local_weights = {lid: weights[lid] for lid in active_ids}

            tentative_shares: dict[str, Decimal] = {}
            saturated_this_round = False
            for lid in active_ids:
                headroom = capacities[lid] - allocated[lid]
                share = (Decimal(remaining) * local_weights[lid]) / active_weight_sum
                exact_shares[lid] = Decimal(allocated[lid]) + share
                if share >= Decimal(headroom):
                    allocated[lid] += headroom
                    remaining -= headroom
                    saturated_this_round = True
                else:
                    tentative_shares[lid] = share

            if saturated_this_round:
                active_ids = [lid for lid in active_ids if allocated[lid] < capacities[lid]]
                continue

            # No bucket hits its capacity cap: apply floor + Largest Remainder Method.
            floors: dict[str, int] = {}
            remainders: list[tuple[Decimal, int, str]] = []
            priority_lookup = {b.lot_id: b.priority_rank for b in buckets}
            for lid in active_ids:
                share = tentative_shares[lid]
                fl = int(share.to_integral_value(rounding=ROUND_FLOOR))
                floors[lid] = fl
                rem = share - Decimal(fl)
                # Deterministic tie-breaking: highest remainder, best priority_rank, lexical lot_id.
                remainders.append((rem, priority_lookup[lid], lid))

            floor_sum = sum(floors.values())
            for lid, fl in floors.items():
                allocated[lid] += fl
            leftover = remaining - floor_sum

            remainders.sort(key=lambda item: (-item[0], item[1], item[2]))
            for _, _, lid in remainders:
                if leftover <= 0:
                    break
                if allocated[lid] < capacities[lid]:
                    allocated[lid] += 1
                    remainder_flags[lid] = True
                    leftover -= 1
            remaining = leftover
            break

        alloc_rows: list[LotQuotaAllocation] = []
        total_grams = 0
        total_boxes = 0
        for b in buckets:
            units = allocated[b.lot_id]
            box_size = max(1, int(b.box_grams))
            if unit_mode == "boxes":
                boxes = units
                grams = units * box_size
            else:
                grams = units
                boxes = units // box_size
            total_grams += grams
            total_boxes += boxes
            alloc_rows.append(
                LotQuotaAllocation(
                    lot_id=b.lot_id,
                    origin_region=b.origin_region,
                    grade_tier=b.grade_tier,
                    allocated_units=units,
                    allocated_grams=grams,
                    allocated_boxes=boxes,
                    capacity_units=capacities[b.lot_id],
                    exact_share=str(exact_shares[b.lot_id].quantize(Decimal("0.0001"))),
                    remainder_applied=remainder_flags[b.lot_id],
                )
            )

        total_units = sum(allocated.values())
        conservation_ok = (total_units == effective_target) and all(
            0 <= allocated[b.lot_id] <= capacities[b.lot_id] for b in buckets
        )
        return QuotaDivisionReceipt(
            request_id=request.request_id,
            unit_mode=unit_mode,
            requested_units=requested,
            effective_target_units=effective_target,
            total_allocated_units=total_units,
            total_allocated_grams=total_grams,
            total_allocated_boxes=total_boxes,
            conservation_ok=conservation_ok,
            shortfall_units=shortfall,
            allocations=tuple(alloc_rows),
        )
