"""SQLite WAL persistence store for policy editions, dispatch slips, and invalidation events."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class LedgerStorageStatus:
    """Represents the runtime persistence target and fallback mode."""

    db_path: str
    wal_enabled: bool
    degraded_memory: bool
    fallback_reason: str = ""


class SqliteWalLedger:
    """Thread-safe SQLite WAL persistence wrapper with BEGIN IMMEDIATE optimistic transactions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._requested_path = str(db_path)
        self._degraded_memory = False
        self._fallback_reason = ""
        self._wal_enabled = False
        self._shared_conn: sqlite3.Connection | None = None
        self._effective_path = self._prepare_target(self._requested_path)
        self._bootstrap_schema()

    def _prepare_target(self, target: str) -> str:
        if target == ":memory:":
            return ":memory:"
        path = Path(target)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            probe = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
            try:
                mode_row = probe.execute("PRAGMA journal_mode=WAL;").fetchone()
                self._wal_enabled = bool(mode_row and str(mode_row[0]).lower() == "wal")
                probe.execute("PRAGMA synchronous=NORMAL;")
            finally:
                probe.close()
            return str(path)
        except (OSError, sqlite3.Error) as exc:
            self._degraded_memory = True
            self._fallback_reason = f"{type(exc).__name__}: {exc}"
            return ":memory:"

    def status(self) -> LedgerStorageStatus:
        """Return storage diagnostics including WAL status and fallback state."""
        return LedgerStorageStatus(
            db_path=self._effective_path,
            wal_enabled=self._wal_enabled,
            degraded_memory=self._degraded_memory,
            fallback_reason=self._fallback_reason,
        )

    def _connect(self) -> sqlite3.Connection:
        if self._effective_path == ":memory:":
            if self._shared_conn is None:
                self._shared_conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
                self._shared_conn.row_factory = sqlite3.Row
            return self._shared_conn
        conn = sqlite3.connect(self._effective_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _release(self, conn: sqlite3.Connection) -> None:
        if conn is not self._shared_conn:
            conn.close()

    @contextmanager
    def immediate_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire a SQLite BEGIN IMMEDIATE write lock and commit or roll back atomically."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            self._release(conn)

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        """Provide a read-oriented SQLite connection."""
        conn = self._connect()
        try:
            yield conn
        finally:
            self._release(conn)

    def _bootstrap_schema(self) -> None:
        with self.immediate_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_editions (
                    version INTEGER PRIMARY KEY,
                    edition_code TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    parent_version INTEGER,
                    created_utc TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT ''
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_invalidation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    target_module TEXT NOT NULL,
                    action TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dispatch_slips (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    slip_id TEXT NOT NULL UNIQUE,
                    request_id TEXT NOT NULL,
                    lot_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    allocated_grams INTEGER NOT NULL,
                    allocated_boxes INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    prev_digest TEXT NOT NULL,
                    entry_digest TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL
                );
                """
            )

    def fetch_active_policy(self) -> dict[str, Any] | None:
        """Load the currently active policy row, if any."""
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT version, edition_code, config_hash, payload_json, is_active, parent_version, created_utc, notes
                FROM policy_editions
                WHERE is_active = 1
                ORDER BY version DESC
                LIMIT 1;
                """
            ).fetchone()
            if row is None:
                return None
            return self._row_to_policy_dict(row)

    def fetch_policy_by_version(self, version: int) -> dict[str, Any] | None:
        """Retrieve a specific historical or active policy edition."""
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT version, edition_code, config_hash, payload_json, is_active, parent_version, created_utc, notes
                FROM policy_editions
                WHERE version = ?;
                """,
                (version,),
            ).fetchone()
            return self._row_to_policy_dict(row) if row is not None else None

    def list_policy_editions(self) -> list[dict[str, Any]]:
        """List all stored policy editions ordered by descending version."""
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT version, edition_code, config_hash, payload_json, is_active, parent_version, created_utc, notes
                FROM policy_editions
                ORDER BY version DESC;
                """
            ).fetchall()
            return [self._row_to_policy_dict(row) for row in rows]

    def list_invalidation_events(self) -> list[dict[str, Any]]:
        """Return recorded cache invalidation audit records."""
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT event_id, version, config_hash, target_module, action, recorded_utc
                FROM policy_invalidation_events
                ORDER BY event_id ASC;
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def append_invalidation_events(
        self,
        version: int,
        config_hash: str,
        target_modules: list[str],
        action: str,
        recorded_utc: str,
    ) -> None:
        """Persist cache invalidation broadcast records."""
        with self.immediate_tx() as conn:
            for mod_name in target_modules:
                conn.execute(
                    """
                    INSERT INTO policy_invalidation_events
                        (version, config_hash, target_module, action, recorded_utc)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (version, config_hash, mod_name, action, recorded_utc),
                )

    def insert_dispatch_slip(self, record: dict[str, Any]) -> None:
        """Insert a tamper-evident dispatch slip record."""
        with self.immediate_tx() as conn:
            conn.execute(
                """
                INSERT INTO dispatch_slips (
                    slip_id, request_id, lot_id, decision, reason_code,
                    allocated_grams, allocated_boxes, config_hash,
                    prev_digest, entry_digest, payload_json, recorded_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record["slip_id"],
                    record["request_id"],
                    record["lot_id"],
                    record["decision"],
                    record["reason_code"],
                    int(record["allocated_grams"]),
                    int(record["allocated_boxes"]),
                    record["config_hash"],
                    record["prev_digest"],
                    record["entry_digest"],
                    json.dumps(record["payload"], ensure_ascii=False, sort_keys=True),
                    record["recorded_utc"],
                ),
            )

    def fetch_dispatch_slips(self, limit: int = 200) -> list[dict[str, Any]]:
        """Read dispatch slips in chronological insertion order."""
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT seq_id, slip_id, request_id, lot_id, decision, reason_code,
                       allocated_grams, allocated_boxes, config_hash,
                       prev_digest, entry_digest, payload_json, recorded_utc
                FROM dispatch_slips
                ORDER BY seq_id ASC
                LIMIT ?;
                """,
                (max(1, int(limit)),),
            ).fetchall()
            items: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["payload"] = json.loads(item.pop("payload_json"))
                items.append(item)
            return items

    @staticmethod
    def _row_to_policy_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "version": int(row["version"]),
            "edition_code": str(row["edition_code"]),
            "config_hash": str(row["config_hash"]),
            "payload": json.loads(str(row["payload_json"])),
            "is_active": bool(row["is_active"]),
            "parent_version": int(row["parent_version"]) if row["parent_version"] is not None else None,
            "created_utc": str(row["created_utc"]),
            "notes": str(row["notes"]),
        }

    def close(self) -> None:
        """Close any shared in-memory connection."""
        if self._shared_conn is not None:
            self._shared_conn.close()
            self._shared_conn = None
