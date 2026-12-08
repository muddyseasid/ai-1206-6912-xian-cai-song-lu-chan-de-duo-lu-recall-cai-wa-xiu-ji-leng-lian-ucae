"""Deterministic box packing planner.

The planner combines two signals from the existing pipeline:

1. the aroma IPS rank order of compliant lots (``LotRankRef.rank_position``),
   which determines allocation priority;
2. every physical box's actual weighed weight (``BoxUnit.actual_grams``),
   which determines whether whole boxes can hit the kitchen target.

Decision rule (fully deterministic, no I/O):

* Search the best whole-box subset across the ranked inventory.  If its
  deviation from the target is within ``whole_match_tolerance_grams`` the
  order ships as whole boxes only (``WHOLE_MATCH``) — loading sealed boxes
  avoids unpacking/repacking.
* Otherwise, when breaking is allowed, walk lots in aroma rank order and
  consume fitting whole boxes; the first box heavier than the remaining
  target is opened and exactly the residual grams are taken from it
  (``BREAK_TO_FIT``).  The shipping order records the actual shipped grams.
* When breaking is disabled, return the closest whole-box combination
  (``WHOLE_BEST_EFFORT``); if total inventory is below target the plan is
  ``SHORTFALL`` and every available box is loaded.
"""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import (
    BoxPackingPolicy,
    BoxPackingMode,
    BoxUnit,
    LotRankRef,
    PackingPlan,
    ShipmentBoxLine,
    ShipmentDecision,
    ShipmentFulfillment,
    ShipmentReasonCode,
)


@dataclass(frozen=True)
class _WholeState:
    """DP state for one reachable whole-box total."""

    total: int
    key: tuple
    selections: tuple[BoxUnit, ...]


def _ranked_refs(ranked_lots: tuple[LotRankRef, ...] | list[LotRankRef]) -> list[LotRankRef]:
    return sorted(ranked_lots, key=lambda ref: (int(ref.rank_position), ref.lot_id))


def _boxes_by_lot(boxes: tuple[BoxUnit, ...] | list[BoxUnit]) -> dict[str, list[BoxUnit]]:
    grouped: dict[str, list[BoxUnit]] = {}
    for box in boxes:
        if int(box.actual_grams) <= 0:
            continue
        grouped.setdefault(box.lot_id, []).append(box)
    # Stable identity order: box ids carry zero-padded sequences in practice;
    # the tie-break keeps planning deterministic for arbitrary id strings.
    for lot_boxes in grouped.values():
        lot_boxes.sort(key=lambda b: (b.box_id, b.actual_grams))
    return grouped


def _whole_selection_key(
    total: int,
    target: int,
    rank_of_lot: dict[str, int],
    selections: tuple[BoxUnit, ...],
) -> tuple:
    deviation = abs(total - target)
    # Prefer aroma-priority lots: lower rank_position costs less per gram.
    rank_cost = sum(int(rank_of_lot.get(b.lot_id, 10_000)) * int(b.actual_grams) for b in selections)
    box_count = len(selections)
    id_signature = tuple(sorted(b.box_id for b in selections))
    return (deviation, rank_cost, box_count, id_signature)


def _best_whole_selection(
    target: int,
    ranked_refs: list[LotRankRef],
    boxes_by_lot: dict[str, list[BoxUnit]],
    policy: BoxPackingPolicy,
) -> _WholeState | None:
    """0/1 subset DP over box weights, keeping the best selection per total."""
    rank_of_lot = {ref.lot_id: int(ref.rank_position) for ref in ranked_refs}
    all_boxes: list[BoxUnit] = []
    for ref in ranked_refs:
        all_boxes.extend(boxes_by_lot.get(ref.lot_id, []))
    if not all_boxes:
        return None

    total_weight = sum(int(b.actual_grams) for b in all_boxes)
    overfill_cap = (
        int(policy.max_whole_overfill_grams)
        if policy.max_whole_overfill_grams is not None
        else total_weight
    )
    search_cap = max(target, target + max(0, overfill_cap))

    dp: dict[int, _WholeState] = {
        0: _WholeState(
            total=0,
            key=_whole_selection_key(0, target, rank_of_lot, ()),
            selections=(),
        )
    }
    for box in all_boxes:
        weight = int(box.actual_grams)
        # Snapshot current reachable totals so each box is used at most once.
        for current_total in tuple(dp.keys()):
            new_total = current_total + weight
            if new_total > search_cap:
                continue
            previous = dp[current_total]
            selections = previous.selections + (box,)
            key = _whole_selection_key(new_total, target, rank_of_lot, selections)
            existing = dp.get(new_total)
            if existing is None or key < existing.key:
                dp[new_total] = _WholeState(total=new_total, key=key, selections=selections)

    best_total = min(dp, key=lambda t: dp[t].key)
    return dp[best_total]


def _line_from_box(
    box: BoxUnit,
    rank_position: int,
    mode: BoxPackingMode,
    shipped_grams: int,
    reason_code: ShipmentReasonCode,
    reason: str,
) -> ShipmentBoxLine:
    shipped = int(shipped_grams)
    box_weight = int(box.actual_grams)
    return ShipmentBoxLine(
        box_id=box.box_id,
        lot_id=box.lot_id,
        rank_position=int(rank_position),
        packing_mode=mode.value,
        reason_code=reason_code.value,
        nominal_grams=int(box.nominal_grams),
        box_actual_grams=box_weight,
        shipped_grams=shipped,
        box_remaining_grams=max(0, box_weight - shipped),
        decision_reason=reason,
    )


def _ranked_break_greedy(
    target: int,
    ranked_refs: list[LotRankRef],
    boxes_by_lot: dict[str, list[BoxUnit]],
) -> tuple[list[ShipmentBoxLine], int]:
    """Rank-priority fill that breaks the first box crossing the residual.

    Returns the lines and the remaining unmet grams (0 when exactly filled).
    """
    lines: list[ShipmentBoxLine] = []
    remaining = int(target)
    rank_of_lot = {ref.lot_id: int(ref.rank_position) for ref in ranked_refs}

    for ref in ranked_refs:
        if remaining <= 0:
            break
        for box in boxes_by_lot.get(ref.lot_id, []):
            if remaining <= 0:
                break
            weight = int(box.actual_grams)
            if weight <= 0:
                continue
            rank_pos = rank_of_lot[box.lot_id]
            if weight <= remaining:
                lines.append(
                    _line_from_box(
                        box,
                        rank_pos,
                        BoxPackingMode.WHOLE_BOX,
                        shipped_grams=weight,
                        reason_code=ShipmentReasonCode.WHOLE_RANK_FILL,
                        reason=(
                            f"aroma rank {rank_pos} lot {box.lot_id} box {box.box_id} "
                            f"actual {weight}g fits residual {remaining}g; load whole"
                        ),
                    )
                )
                remaining -= weight
            else:
                # This box is heavier than the residual: open it and take exactly
                # the residual grams so the order matches the kitchen target.
                partial = remaining
                lines.append(
                    _line_from_box(
                        box,
                        rank_pos,
                        BoxPackingMode.BROKEN_BOX,
                        shipped_grams=partial,
                        reason_code=ShipmentReasonCode.BREAK_CROSSING_BOX,
                        reason=(
                            f"box {box.box_id} ({weight}g actual) exceeds residual "
                            f"{remaining}g; break box and portion {partial}g"
                        ),
                    )
                )
                remaining = 0
                break
        if remaining == 0:
            break
    return lines, remaining


def _plan_totals(
    lines: tuple[ShipmentBoxLine, ...] | list[ShipmentBoxLine],
    target: int,
    tolerance: int,
    decision: ShipmentDecision,
    status: ShipmentFulfillment,
) -> PackingPlan:
    shipped = sum(int(line.shipped_grams) for line in lines)
    deviation = abs(shipped - target)
    shortfall = max(0, target - shipped)
    overfill = max(0, shipped - target)
    return PackingPlan(
        decision=decision.value,
        fulfillment_status=status.value,
        lines=tuple(lines),
        requested_grams=int(target),
        shipped_grams=shipped,
        deviation_grams=deviation,
        shortfall_grams=shortfall,
        overfill_grams=overfill,
        tolerance_grams=int(tolerance),
    )


def plan_box_packing(
    requested_grams: int,
    ranked_lots: tuple[LotRankRef, ...] | list[LotRankRef],
    boxes: tuple[BoxUnit, ...] | list[BoxUnit],
    policy: BoxPackingPolicy | None = None,
) -> PackingPlan:
    """Build the deterministic box loading plan for one chef order.

    See module docstring for the whole-vs-break decision rule.
    """
    target = max(0, int(requested_grams))
    policy = policy or BoxPackingPolicy(requested_grams=target)
    tolerance = max(0, int(policy.whole_match_tolerance_grams))

    if target <= 0:
        return _plan_totals((), target, tolerance, ShipmentDecision.SHORTFALL, ShipmentFulfillment.SHORTFALL)

    ranked_refs = _ranked_refs(ranked_lots)
    eligible_ids = {ref.lot_id for ref in ranked_refs}
    scoped_boxes = [b for b in boxes if b.lot_id in eligible_ids]
    boxes_by_lot = _boxes_by_lot(scoped_boxes)

    best = _best_whole_selection(target, ranked_refs, boxes_by_lot, policy)

    # No boxes at all: explicit shortfall plan.
    if best is None or not best.selections:
        return _plan_totals((), target, tolerance, ShipmentDecision.SHORTFALL, ShipmentFulfillment.SHORTFALL)

    best_total = int(best.total)
    best_deviation = abs(best_total - target)

    # 1) A whole-box mix already matches within the accepted tolerance -> ship whole.
    if best_deviation <= tolerance:
        rank_of_lot = {ref.lot_id: int(ref.rank_position) for ref in ranked_refs}
        lines = [
            _line_from_box(
                box,
                rank_of_lot[box.lot_id],
                BoxPackingMode.WHOLE_BOX,
                shipped_grams=int(box.actual_grams),
                reason_code=ShipmentReasonCode.WHOLE_SUBSET_MATCH,
                reason=(
                    f"whole-box subset total {best_total}g within tolerance "
                    f"{tolerance}g of target {target}g (deviation {best_deviation}g); "
                    "load sealed boxes without unpacking"
                ),
            )
            for box in best.selections
        ]
        status = ShipmentFulfillment.FULFILLED if best_deviation == 0 else ShipmentFulfillment.BEST_EFFORT
        return _plan_totals(lines, target, tolerance, ShipmentDecision.WHOLE_MATCH, status)

    # 2) Whole boxes cannot match closely enough: break one box when allowed.
    if policy.allow_break_box:
        greedy_lines, remaining = _ranked_break_greedy(target, ranked_refs, boxes_by_lot)
        if remaining == 0 and any(line.packing_mode == BoxPackingMode.BROKEN_BOX.value for line in greedy_lines):
            return _plan_totals(
                greedy_lines, target, tolerance,
                ShipmentDecision.BREAK_TO_FIT, ShipmentFulfillment.FULFILLED,
            )
        if remaining == 0:
            # Greedy happened to find an exact whole fill (should already have
            # been caught by the tolerance branch with tolerance >= 0).
            return _plan_totals(
                greedy_lines, target, tolerance,
                ShipmentDecision.WHOLE_MATCH, ShipmentFulfillment.FULFILLED,
            )
        # Not enough physical weight: load every box the greedy pass touched
        # plus any untouched boxes so the order ships the entire available pool.
        touched = {line.box_id for line in greedy_lines}
        extra_lines: list[ShipmentBoxLine] = list(greedy_lines)
        rank_of_lot = {ref.lot_id: int(ref.rank_position) for ref in ranked_refs}
        for ref in ranked_refs:
            for box in boxes_by_lot.get(ref.lot_id, []):
                if box.box_id in touched:
                    continue
                extra_lines.append(
                    _line_from_box(
                        box,
                        rank_of_lot[box.lot_id],
                        BoxPackingMode.WHOLE_BOX,
                        shipped_grams=int(box.actual_grams),
                        reason_code=ShipmentReasonCode.INVENTORY_EXHAUSTED,
                        reason=f"target {target}g exceeds available box weight; load remaining box {box.box_id}",
                    )
                )
                touched.add(box.box_id)
        return _plan_totals(
            extra_lines, target, tolerance,
            ShipmentDecision.SHORTFALL, ShipmentFulfillment.SHORTFALL,
        )

    # 3) Breaking forbidden: ship the closest whole-box subset.
    rank_of_lot = {ref.lot_id: int(ref.rank_position) for ref in ranked_refs}
    whole_lines = [
        _line_from_box(
            box,
            rank_of_lot[box.lot_id],
            BoxPackingMode.WHOLE_BOX,
            shipped_grams=int(box.actual_grams),
            reason_code=ShipmentReasonCode.WHOLE_ONLY_BEST,
            reason=(
                f"break-box disabled; closest whole-box mix totals {best_total}g "
                f"(deviation {best_deviation}g vs target {target}g)"
            ),
        )
        for box in best.selections
    ]
    shipped_total = sum(line.shipped_grams for line in whole_lines)
    status = (
        ShipmentFulfillment.SHORTFALL
        if shipped_total < target
        else ShipmentFulfillment.BEST_EFFORT
    )
    return _plan_totals(
        whole_lines, target, tolerance,
        ShipmentDecision.WHOLE_BEST_EFFORT, status,
    )
