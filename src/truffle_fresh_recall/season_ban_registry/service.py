"""SQLite WAL BEGIN IMMEDIATE optimistic-lock policy registry and cache invalidation broadcaster."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from ..aroma_ips_ranker.service import AromaIpsRankerService
from ..closed_season_gate.service import ClosedSeasonGateService
from ..sqlite_ledger import SqliteWalLedger
from ..truffle_dispatch_log.service import TruffleDispatchLogService
from .contracts import (
    InvalidationBroadcastResult,
    PolicyEdition,
    PolicyInvalidationSubscriber,
    PublishPolicyRequest,
    RollbackPolicyRequest,
    StalePolicyVersionError,
)


class SeasonBanRegistryService:
    """Manages versioned seasonal ban / cold-chain thresholds and broadcasts config_hash updates."""

    def __init__(
        self,
        ledger: SqliteWalLedger,
        subscribers: dict[str, PolicyInvalidationSubscriber] | None = None,
    ) -> None:
        self._ledger = ledger
        self._subscribers: dict[str, PolicyInvalidationSubscriber] = dict(subscribers or {})

    def register_subscriber(self, module_name: str, subscriber: PolicyInvalidationSubscriber) -> None:
        """Bind a downstream module cache target for config_hash invalidation broadcasts."""
        self._subscribers[module_name] = subscriber

    def attach_downstream_services(
        self,
        gate_service: ClosedSeasonGateService,
        ranker_service: AromaIpsRankerService,
        dispatch_service: TruffleDispatchLogService,
    ) -> None:
        """Attach the three downstream services whose caches depend on active policy config_hash."""
        self.register_subscriber("closed_season_gate", gate_service)
        self.register_subscriber("aroma_ips_ranker", ranker_service)
        self.register_subscriber("truffle_dispatch_log", dispatch_service)

    @staticmethod
    def compute_config_hash(version: int, edition_code: str, payload: dict[str, Any]) -> str:
        """Compute deterministic SHA-256 fingerprint over policy version and canonical payload."""
        canonical = json.dumps(
            {
                "version": int(version),
                "edition_code": edition_code,
                "payload": payload,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    @staticmethod
    def _dict_to_edition(row: dict[str, Any]) -> PolicyEdition:
        return PolicyEdition(
            version=int(row["version"]),
            edition_code=str(row["edition_code"]),
            config_hash=str(row["config_hash"]),
            payload=dict(row["payload"]),
            is_active=bool(row["is_active"]),
            parent_version=row["parent_version"],
            created_utc=str(row["created_utc"]),
            notes=str(row.get("notes", "")),
        )

    def ensure_seeded(self, seed_payload: dict[str, Any], edition_code: str = "2026-WINTER-STD") -> PolicyEdition:
        """Seed initial policy version 1 inside BEGIN IMMEDIATE if the table is currently empty."""
        now_utc = self._utc_now()
        with self._ledger.immediate_tx() as conn:
            row = conn.execute(
                """
                SELECT version, edition_code, config_hash, payload_json, is_active, parent_version, created_utc, notes
                FROM policy_editions
                WHERE is_active = 1
                ORDER BY version DESC
                LIMIT 1;
                """
            ).fetchone()
            if row is not None:
                return PolicyEdition(
                    version=int(row["version"]),
                    edition_code=str(row["edition_code"]),
                    config_hash=str(row["config_hash"]),
                    payload=json.loads(str(row["payload_json"])),
                    is_active=True,
                    parent_version=row["parent_version"],
                    created_utc=str(row["created_utc"]),
                    notes=str(row["notes"]),
                )
            version = 1
            cfg_hash = self.compute_config_hash(version, edition_code, seed_payload)
            payload_json = json.dumps(seed_payload, ensure_ascii=False, sort_keys=True)
            conn.execute(
                """
                INSERT INTO policy_editions
                    (version, edition_code, config_hash, payload_json, is_active, parent_version, created_utc, notes)
                VALUES (?, ?, ?, ?, 1, NULL, ?, ?);
                """,
                (version, edition_code, cfg_hash, payload_json, now_utc, "initial_seed"),
            )
        edition = PolicyEdition(
            version=1,
            edition_code=edition_code,
            config_hash=cfg_hash,
            payload=dict(seed_payload),
            is_active=True,
            parent_version=None,
            created_utc=now_utc,
            notes="initial_seed",
        )
        self._broadcast_invalidation(edition, action="seed", recorded_utc=now_utc)
        return edition

    def get_active_policy(self) -> PolicyEdition | None:
        """Return currently active policy edition."""
        row = self._ledger.fetch_active_policy()
        return self._dict_to_edition(row) if row is not None else None

    def list_editions(self) -> list[PolicyEdition]:
        """List all policy editions sorted by newest version first."""
        return [self._dict_to_edition(r) for r in self._ledger.list_policy_editions()]

    def publish_policy(self, request: PublishPolicyRequest) -> InvalidationBroadcastResult:
        """Publish a new policy edition using BEGIN IMMEDIATE optimistic version verification."""
        now_utc = self._utc_now()
        with self._ledger.immediate_tx() as conn:
            stats_row = conn.execute(
                """
                SELECT COALESCE(MAX(version), 0) AS max_ver,
                       COALESCE(MAX(CASE WHEN is_active = 1 THEN version ELSE 0 END), 0) AS active_ver
                FROM policy_editions;
                """
            ).fetchone()
            max_ver = int(stats_row["max_ver"]) if stats_row else 0
            active_ver = int(stats_row["active_ver"]) if stats_row else 0
            if int(request.expected_version) != active_ver:
                raise StalePolicyVersionError(int(request.expected_version), active_ver)

            new_ver = max_ver + 1
            cfg_hash = self.compute_config_hash(new_ver, request.edition_code, request.payload)
            payload_json = json.dumps(request.payload, ensure_ascii=False, sort_keys=True)
            conn.execute("UPDATE policy_editions SET is_active = 0 WHERE is_active = 1;")
            conn.execute(
                """
                INSERT INTO policy_editions
                    (version, edition_code, config_hash, payload_json, is_active, parent_version, created_utc, notes)
                VALUES (?, ?, ?, ?, 1, ?, ?, ?);
                """,
                (
                    new_ver,
                    request.edition_code,
                    cfg_hash,
                    payload_json,
                    active_ver if active_ver > 0 else None,
                    now_utc,
                    request.notes,
                ),
            )

        edition = PolicyEdition(
            version=new_ver,
            edition_code=request.edition_code,
            config_hash=cfg_hash,
            payload=dict(request.payload),
            is_active=True,
            parent_version=active_ver if active_ver > 0 else None,
            created_utc=now_utc,
            notes=request.notes,
        )
        cleared = self._broadcast_invalidation(edition, action="publish", recorded_utc=now_utc)
        return InvalidationBroadcastResult(edition=edition, action="publish", cleared_by_module=cleared)

    def rollback_policy(self, request: RollbackPolicyRequest) -> InvalidationBroadcastResult:
        """Roll back to an earlier edition by creating a monotonic successor version with its payload."""
        now_utc = self._utc_now()
        with self._ledger.immediate_tx() as conn:
            stats_row = conn.execute(
                """
                SELECT COALESCE(MAX(version), 0) AS max_ver,
                       COALESCE(MAX(CASE WHEN is_active = 1 THEN version ELSE 0 END), 0) AS active_ver
                FROM policy_editions;
                """
            ).fetchone()
            max_ver = int(stats_row["max_ver"]) if stats_row else 0
            active_ver = int(stats_row["active_ver"]) if stats_row else 0
            if int(request.expected_version) != active_ver:
                raise StalePolicyVersionError(int(request.expected_version), active_ver)

            target_row = conn.execute(
                """
                SELECT version, edition_code, payload_json
                FROM policy_editions
                WHERE version = ?;
                """,
                (int(request.target_version),),
            ).fetchone()
            if target_row is None:
                raise ValueError(f"Target policy version {request.target_version} does not exist.")

            target_payload = json.loads(str(target_row["payload_json"]))
            edition_code = f"{target_row['edition_code']}-RB{int(target_row['version'])}"
            new_ver = max_ver + 1
            cfg_hash = self.compute_config_hash(new_ver, edition_code, target_payload)
            notes = request.notes or f"rollback_to_v{int(request.target_version)}"
            conn.execute("UPDATE policy_editions SET is_active = 0 WHERE is_active = 1;")
            conn.execute(
                """
                INSERT INTO policy_editions
                    (version, edition_code, config_hash, payload_json, is_active, parent_version, created_utc, notes)
                VALUES (?, ?, ?, ?, 1, ?, ?, ?);
                """,
                (
                    new_ver,
                    edition_code,
                    cfg_hash,
                    json.dumps(target_payload, ensure_ascii=False, sort_keys=True),
                    int(request.target_version),
                    now_utc,
                    notes,
                ),
            )

        edition = PolicyEdition(
            version=new_ver,
            edition_code=edition_code,
            config_hash=cfg_hash,
            payload=target_payload,
            is_active=True,
            parent_version=int(request.target_version),
            created_utc=now_utc,
            notes=notes,
        )
        cleared = self._broadcast_invalidation(edition, action="rollback", recorded_utc=now_utc)
        return InvalidationBroadcastResult(edition=edition, action="rollback", cleared_by_module=cleared)

    def _broadcast_invalidation(
        self,
        edition: PolicyEdition,
        action: str,
        recorded_utc: str,
    ) -> dict[str, int]:
        cleared: dict[str, int] = {}
        for mod_name, subscriber in sorted(self._subscribers.items()):
            cleared[mod_name] = int(subscriber.invalidate_cache(edition.config_hash, reason=action))
        if cleared:
            self._ledger.append_invalidation_events(
                version=edition.version,
                config_hash=edition.config_hash,
                target_modules=list(cleared.keys()),
                action=action,
                recorded_utc=recorded_utc,
            )
        return cleared
