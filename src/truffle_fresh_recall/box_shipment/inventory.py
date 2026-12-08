"""Box inventory stores with atomic, overdraft-safe deduction.

Two implementations share the same contract:

* :class:`InMemoryBoxInventoryStore` — process-local thread-safe store used by
  standalone unit tests and the default :class:`BoxShipmentService`;
* :class:`SqliteBoxInventoryStore` — persists ``box_stock`` / ``lot_stock`` /
  ``box_shipment_orders`` in the project SQLite WAL ledger and performs every
  deduction inside ``BEGIN IMMEDIATE`` with conditional ``UPDATE ... WHERE
  remaining_grams >= ?`` guards, so concurrent orders (threads or processes)
  can never drive a lot or box balance below zero.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from ..sqlite_ledger import SqliteWalLedger
from .contracts import BoxUnit, InventoryOverdraftError, ShipmentBoxLine


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class BoxStock:
    """Mutable-ish current state of one physical box."""

    box_id: str
    lot_id: str
    nominal_grams: int
    packed_grams: int
    remaining_grams: int
    status: str  # AVAILABLE / OPEN / SHIPPED

    def as_unit(self) -> BoxUnit:
        """Project current remaining weight as a planner BoxUnit."""
        return BoxUnit(
            box_id=self.box_id,
            lot_id=self.lot_id,
            nominal_grams=self.nominal_grams,
            actual_grams=self.remaining_grams,
        )


@dataclass(frozen=True)
class InventoryCommitReceipt:
    """Result of an atomic plan commit."""

    shipment_id: str
    committed_box_lines: int
    deducted_grams_by_lot: dict[str, int]
    lot_remaining_grams: dict[str, int]


@runtime_checkable
class BoxInventoryStore(Protocol):
    def seed_boxes(self, boxes: tuple[BoxUnit, ...] | list[BoxUnit], *, reset: bool = False) -> int: ...

    def snapshot(self) -> tuple[BoxStock, ...]: ...

    def commit_plan(
        self,
        shipment_id: str,
        lines: tuple[ShipmentBoxLine, ...] | list[ShipmentBoxLine],
        deducted_by_lot: dict[str, int],
        order_document: dict[str, Any] | None = None,
    ) -> InventoryCommitReceipt: ...

    def lot_remaining_grams(self, lot_id: str) -> int: ...

    def save_order_document(self, order_document: dict[str, Any]) -> None: ...

    def list_order_documents(self) -> list[dict[str, Any]]: ...


class InMemoryBoxInventoryStore:
    """Thread-safe in-memory box and lot inventory with atomic commits."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._boxes: dict[str, BoxStock] = {}
        self._lot_remaining: dict[str, int] = {}
        self._orders: dict[str, dict[str, Any]] = {}

    def seed_boxes(self, boxes: tuple[BoxUnit, ...] | list[BoxUnit], *, reset: bool = False) -> int:
        added = 0
        with self._lock:
            if reset:
                self._boxes.clear()
                self._lot_remaining.clear()
            for unit in boxes:
                if unit.actual_grams <= 0:
                    continue
                existing = self._boxes.get(unit.box_id)
                if existing is not None and not reset:
                    continue
                stock = BoxStock(
                    box_id=unit.box_id,
                    lot_id=unit.lot_id,
                    nominal_grams=int(unit.nominal_grams),
                    packed_grams=int(unit.actual_grams),
                    remaining_grams=int(unit.actual_grams),
                    status="AVAILABLE",
                )
                self._boxes[unit.box_id] = stock
                self._lot_remaining[unit.lot_id] = (
                    self._lot_remaining.get(unit.lot_id, 0) + int(unit.actual_grams)
                )
                added += 1
        return added

    def snapshot(self) -> tuple[BoxStock, ...]:
        with self._lock:
            return tuple(sorted(self._boxes.values(), key=lambda s: (s.lot_id, s.box_id)))

    def lot_remaining_grams(self, lot_id: str) -> int:
        with self._lock:
            return int(self._lot_remaining.get(lot_id, 0))

    def commit_plan(
        self,
        shipment_id: str,
        lines: tuple[ShipmentBoxLine, ...] | list[ShipmentBoxLine],
        deducted_by_lot: dict[str, int],
        order_document: dict[str, Any] | None = None,
    ) -> InventoryCommitReceipt:
        with self._lock:
            # Validate every line first so a failure leaves stock untouched.
            for line in lines:
                stock = self._boxes.get(line.box_id)
                if stock is None:
                    raise InventoryOverdraftError(f"Unknown box {line.box_id} in shipment {shipment_id}.")
                if stock.lot_id != line.lot_id:
                    raise InventoryOverdraftError(
                        f"Box {line.box_id} belongs to lot {stock.lot_id}, line says {line.lot_id}."
                    )
                if line.shipped_grams <= 0 or line.shipped_grams > stock.remaining_grams:
                    raise InventoryOverdraftError(
                        f"Box {line.box_id}: requested {line.shipped_grams}g but only "
                        f"{stock.remaining_grams}g remaining (shipment {shipment_id})."
                    )
            for lot_id, grams in deducted_by_lot.items():
                if grams > self._lot_remaining.get(lot_id, 0):
                    raise InventoryOverdraftError(
                        f"Lot {lot_id}: deduct {grams}g exceeds remaining "
                        f"{self._lot_remaining.get(lot_id, 0)}g (shipment {shipment_id})."
                    )

            # Apply box deductions.
            for line in lines:
                stock = self._boxes[line.box_id]
                new_remaining = stock.remaining_grams - int(line.shipped_grams)
                status = "SHIPPED" if new_remaining <= 0 else "OPEN"
                self._boxes[line.box_id] = BoxStock(
                    box_id=stock.box_id,
                    lot_id=stock.lot_id,
                    nominal_grams=stock.nominal_grams,
                    packed_grams=stock.packed_grams,
                    remaining_grams=new_remaining,
                    status=status,
                )
            # Apply lot deductions.
            for lot_id, grams in deducted_by_lot.items():
                self._lot_remaining[lot_id] = self._lot_remaining.get(lot_id, 0) - int(grams)

            if order_document is not None:
                self._orders[shipment_id] = dict(order_document)

            return InventoryCommitReceipt(
                shipment_id=shipment_id,
                committed_box_lines=len(lines),
                deducted_grams_by_lot=dict(deducted_by_lot),
                lot_remaining_grams={
                    lot_id: self._lot_remaining.get(lot_id, 0) for lot_id in deducted_by_lot
                },
            )

    def save_order_document(self, order_document: dict[str, Any]) -> None:
        with self._lock:
            self._orders[str(order_document["shipment_id"])] = dict(order_document)

    def list_order_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(doc) for doc in self._orders.values()]


class SqliteBoxInventoryStore:
    """SQLite-backed box inventory with conditional atomic deductions."""

    def __init__(self, ledger: SqliteWalLedger) -> None:
        self._ledger = ledger
        self._bootstrap_schema()

    def _bootstrap_schema(self) -> None:
        with self._ledger.immediate_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS box_stock (
                    box_id TEXT PRIMARY KEY,
                    lot_id TEXT NOT NULL,
                    nominal_grams INTEGER NOT NULL,
                    packed_grams INTEGER NOT NULL,
                    remaining_grams INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'AVAILABLE',
                    created_utc TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lot_stock (
                    lot_id TEXT PRIMARY KEY,
                    remaining_grams INTEGER NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS box_shipment_orders (
                    shipment_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL DEFAULT '',
                    shipped_grams INTEGER NOT NULL DEFAULT 0,
                    packing_decision TEXT NOT NULL DEFAULT '',
                    fulfillment_status TEXT NOT NULL DEFAULT '',
                    order_json TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL
                );
                """
            )

    def seed_boxes(self, boxes: tuple[BoxUnit, ...] | list[BoxUnit], *, reset: bool = False) -> int:
        now_utc = _utc_now()
        added = 0
        with self._ledger.immediate_tx() as conn:
            if reset:
                conn.execute("DELETE FROM box_stock;")
                conn.execute("DELETE FROM lot_stock;")
            for unit in boxes:
                if unit.actual_grams <= 0:
                    continue
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO box_stock
                        (box_id, lot_id, nominal_grams, packed_grams, remaining_grams, status, created_utc)
                    VALUES (?, ?, ?, ?, ?, 'AVAILABLE', ?);
                    """,
                    (
                        unit.box_id,
                        unit.lot_id,
                        int(unit.nominal_grams),
                        int(unit.actual_grams),
                        int(unit.actual_grams),
                        unit.packed_utc or now_utc,
                    ),
                )
                added += cursor.rowcount
            # Ensure a lot balance row exists for every seeded lot. Existing
            # balances (which may already reflect deductions) are never reset.
            conn.execute(
                """
                INSERT OR IGNORE INTO lot_stock (lot_id, remaining_grams)
                SELECT lot_id, SUM(remaining_grams)
                FROM box_stock
                GROUP BY lot_id;
                """
            )
        return added

    def snapshot(self) -> tuple[BoxStock, ...]:
        with self._ledger.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT box_id, lot_id, nominal_grams, packed_grams, remaining_grams, status
                FROM box_stock
                ORDER BY lot_id ASC, box_id ASC;
                """
            ).fetchall()
        return tuple(
            BoxStock(
                box_id=str(row["box_id"]),
                lot_id=str(row["lot_id"]),
                nominal_grams=int(row["nominal_grams"]),
                packed_grams=int(row["packed_grams"]),
                remaining_grams=int(row["remaining_grams"]),
                status=str(row["status"]),
            )
            for row in rows
        )

    def lot_remaining_grams(self, lot_id: str) -> int:
        with self._ledger.read_conn() as conn:
            row = conn.execute(
                "SELECT remaining_grams FROM lot_stock WHERE lot_id = ?;",
                (lot_id,),
            ).fetchone()
        return int(row["remaining_grams"]) if row is not None else 0

    def commit_plan(
        self,
        shipment_id: str,
        lines: tuple[ShipmentBoxLine, ...] | list[ShipmentBoxLine],
        deducted_by_lot: dict[str, int],
        order_document: dict[str, Any] | None = None,
    ) -> InventoryCommitReceipt:
        try:
            with self._ledger.immediate_tx() as conn:
                for line in lines:
                    if line.shipped_grams <= 0:
                        raise InventoryOverdraftError(f"Non-positive shipped grams on box {line.box_id}.")
                    cursor = conn.execute(
                        """
                        UPDATE box_stock
                        SET remaining_grams = remaining_grams - ?,
                            status = CASE WHEN remaining_grams - ? <= 0 THEN 'SHIPPED' ELSE 'OPEN' END
                        WHERE box_id = ?
                          AND lot_id = ?
                          AND remaining_grams >= ?;
                        """,
                        (
                            int(line.shipped_grams),
                            int(line.shipped_grams),
                            line.box_id,
                            line.lot_id,
                            int(line.shipped_grams),
                        ),
                    )
                    if cursor.rowcount != 1:
                        raise InventoryOverdraftError(
                            f"Box {line.box_id} cannot cover {line.shipped_grams}g "
                            f"(shipment {shipment_id}); concurrent overdraft prevented."
                        )
                for lot_id, grams in deducted_by_lot.items():
                    cursor = conn.execute(
                        """
                        UPDATE lot_stock
                        SET remaining_grams = remaining_grams - ?
                        WHERE lot_id = ? AND remaining_grams >= ?;
                        """,
                        (int(grams), lot_id, int(grams)),
                    )
                    if cursor.rowcount != 1:
                        raise InventoryOverdraftError(
                            f"Lot {lot_id} cannot cover {grams}g deduction "
                            f"(shipment {shipment_id}); concurrent overdraft prevented."
                        )
                if order_document is not None:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO box_shipment_orders
                            (shipment_id, request_id, config_hash, shipped_grams,
                             packing_decision, fulfillment_status, order_json, recorded_utc)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            shipment_id,
                            str(order_document.get("request_id", "")),
                            str(order_document.get("config_hash", "")),
                            int(order_document.get("shipped_grams", 0)),
                            str(order_document.get("packing_decision", "")),
                            str(order_document.get("fulfillment_status", "")),
                            json.dumps(order_document, ensure_ascii=False, sort_keys=True),
                            str(order_document.get("recorded_utc", _utc_now())),
                        ),
                    )
                balances: dict[str, int] = {}
                for lot_id in deducted_by_lot:
                    row = conn.execute(
                        "SELECT remaining_grams FROM lot_stock WHERE lot_id = ?;",
                        (lot_id,),
                    ).fetchone()
                    balances[lot_id] = int(row["remaining_grams"]) if row else 0
        except InventoryOverdraftError:
            raise
        except Exception as exc:  # pragma: no cover - defensive persistence boundary
            raise InventoryOverdraftError(f"Inventory commit failed: {type(exc).__name__}: {exc}") from exc

        return InventoryCommitReceipt(
            shipment_id=shipment_id,
            committed_box_lines=len(lines),
            deducted_grams_by_lot=dict(deducted_by_lot),
            lot_remaining_grams=balances,
        )

    def save_order_document(self, order_document: dict[str, Any]) -> None:
        """Persist a completed order document (used when slips are appended after commit)."""
        self.commit_plan(
            shipment_id=str(order_document["shipment_id"]),
            lines=(),
            deducted_by_lot={},
            order_document=order_document,
        )

    def list_order_documents(self) -> list[dict[str, Any]]:
        with self._ledger.read_conn() as conn:
            rows = conn.execute(
                "SELECT order_json FROM box_shipment_orders ORDER BY recorded_utc ASC, shipment_id ASC;"
            ).fetchall()
        return [json.loads(str(row["order_json"])) for row in rows]


def new_shipment_id() -> str:
    return f"SHIP-{uuid.uuid4().hex[:12].upper()}"
