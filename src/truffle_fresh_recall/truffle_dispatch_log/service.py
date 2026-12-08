"""Tamper-evident truffle dispatch ledger, config-bound summary cache, and atomic os.replace export."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..sqlite_ledger import SqliteWalLedger
from .contracts import (
    DispatchExportReceipt,
    DispatchSlip,
    DispatchSummary,
    LedgerVerificationResult,
)

GENESIS_DIGEST = "0" * 64


class TruffleDispatchLogService:
    """Records direct-forage release and block slips with hash-chain integrity and atomic JSON export."""

    def __init__(self, ledger: SqliteWalLedger) -> None:
        self._ledger = ledger
        self._summary_cache: dict[str, DispatchSummary] = {}
        self._active_config_hash: str = ""
        self._invalidation_count: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    def invalidate_cache(self, new_config_hash: str, reason: str = "policy_update") -> int:
        """Invalidate cached dispatch summaries whenever policy config_hash changes."""
        cleared = len(self._summary_cache)
        self._summary_cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return cleared

    def cache_stats(self) -> dict[str, int | str]:
        """Return cache telemetry for dispatch ledger summaries."""
        return {
            "active_config_hash": self._active_config_hash,
            "entries": len(self._summary_cache),
            "invalidation_count": self._invalidation_count,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    @staticmethod
    def compute_entry_digest(
        prev_digest: str,
        slip_id: str,
        request_id: str,
        lot_id: str,
        decision: str,
        reason_code: str,
        allocated_grams: int,
        allocated_boxes: int,
        config_hash: str,
        recorded_utc: str,
        payload: dict[str, Any],
    ) -> str:
        """Compute canonical SHA-256 chain digest for a dispatch slip."""
        canonical = json.dumps(
            {
                "prev_digest": prev_digest,
                "slip_id": slip_id,
                "request_id": request_id,
                "lot_id": lot_id,
                "decision": decision,
                "reason_code": reason_code,
                "allocated_grams": int(allocated_grams),
                "allocated_boxes": int(allocated_boxes),
                "config_hash": config_hash,
                "recorded_utc": recorded_utc,
                "payload": payload,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _latest_digest(self) -> str:
        slips = self._ledger.fetch_dispatch_slips(limit=10000)
        if not slips:
            return GENESIS_DIGEST
        return str(slips[-1]["entry_digest"])

    def record_slip(
        self,
        request_id: str,
        lot_id: str,
        decision: str,
        reason_code: str,
        allocated_grams: int,
        allocated_boxes: int,
        config_hash: str,
        payload: dict[str, Any] | None = None,
        slip_id: str | None = None,
    ) -> DispatchSlip:
        """Append a release or intercept slip to the hash-chained ledger."""
        now_utc = self._utc_now()
        clean_payload = dict(payload or {})
        generated_id = slip_id or f"SLIP-{uuid.uuid4().hex[:12].upper()}"
        prev_digest = self._latest_digest()
        entry_digest = self.compute_entry_digest(
            prev_digest=prev_digest,
            slip_id=generated_id,
            request_id=request_id,
            lot_id=lot_id,
            decision=decision,
            reason_code=reason_code,
            allocated_grams=allocated_grams,
            allocated_boxes=allocated_boxes,
            config_hash=config_hash,
            recorded_utc=now_utc,
            payload=clean_payload,
        )
        self._ledger.insert_dispatch_slip(
            {
                "slip_id": generated_id,
                "request_id": request_id,
                "lot_id": lot_id,
                "decision": decision,
                "reason_code": reason_code,
                "allocated_grams": int(allocated_grams),
                "allocated_boxes": int(allocated_boxes),
                "config_hash": config_hash,
                "prev_digest": prev_digest,
                "entry_digest": entry_digest,
                "payload": clean_payload,
                "recorded_utc": now_utc,
            }
        )
        # Drop cached summary for this config_hash since a new slip arrived.
        self._summary_cache.pop(config_hash, None)
        return DispatchSlip(
            slip_id=generated_id,
            request_id=request_id,
            lot_id=lot_id,
            decision=decision,
            reason_code=reason_code,
            allocated_grams=int(allocated_grams),
            allocated_boxes=int(allocated_boxes),
            config_hash=config_hash,
            prev_digest=prev_digest,
            entry_digest=entry_digest,
            recorded_utc=now_utc,
            payload=clean_payload,
        )

    def list_slips(self, limit: int = 200) -> list[DispatchSlip]:
        """Return persisted dispatch slips in chronological order."""
        rows = self._ledger.fetch_dispatch_slips(limit=limit)
        return [
            DispatchSlip(
                slip_id=str(row["slip_id"]),
                request_id=str(row["request_id"]),
                lot_id=str(row["lot_id"]),
                decision=str(row["decision"]),
                reason_code=str(row["reason_code"]),
                allocated_grams=int(row["allocated_grams"]),
                allocated_boxes=int(row["allocated_boxes"]),
                config_hash=str(row["config_hash"]),
                prev_digest=str(row["prev_digest"]),
                entry_digest=str(row["entry_digest"]),
                recorded_utc=str(row["recorded_utc"]),
                payload=dict(row["payload"]),
            )
            for row in rows
        ]

    def summarize(self, config_hash: str) -> DispatchSummary:
        """Compute or return cached dispatch summary bound to a policy config_hash."""
        if self._active_config_hash and self._active_config_hash != config_hash:
            self.invalidate_cache(config_hash, reason="config_hash_mismatch")
        elif not self._active_config_hash:
            self._active_config_hash = config_hash

        cached = self._summary_cache.get(config_hash)
        if cached is not None:
            self._cache_hits += 1
            return DispatchSummary(
                config_hash=cached.config_hash,
                total_slips=cached.total_slips,
                release_count=cached.release_count,
                intercept_count=cached.intercept_count,
                total_released_grams=cached.total_released_grams,
                total_released_boxes=cached.total_released_boxes,
                reason_breakdown=dict(cached.reason_breakdown),
                from_cache=True,
            )

        self._cache_misses += 1
        slips = [s for s in self.list_slips(limit=10000) if s.config_hash == config_hash]
        release_count = sum(1 for s in slips if s.decision == "RELEASE")
        intercept_count = sum(1 for s in slips if s.decision == "INTERCEPT")
        total_grams = sum(s.allocated_grams for s in slips if s.decision == "RELEASE")
        total_boxes = sum(s.allocated_boxes for s in slips if s.decision == "RELEASE")
        breakdown: dict[str, int] = {}
        for s in slips:
            breakdown[s.reason_code] = breakdown.get(s.reason_code, 0) + 1
        summary = DispatchSummary(
            config_hash=config_hash,
            total_slips=len(slips),
            release_count=release_count,
            intercept_count=intercept_count,
            total_released_grams=total_grams,
            total_released_boxes=total_boxes,
            reason_breakdown=breakdown,
            from_cache=False,
        )
        self._summary_cache[config_hash] = summary
        return summary

    def verify_chain(self) -> LedgerVerificationResult:
        """Verify prev_digest linkage and SHA-256 entry_digest for all stored slips."""
        slips = self.list_slips(limit=100000)
        expected_prev = GENESIS_DIGEST
        broken: list[str] = []
        for slip in slips:
            recomputed = self.compute_entry_digest(
                prev_digest=slip.prev_digest,
                slip_id=slip.slip_id,
                request_id=slip.request_id,
                lot_id=slip.lot_id,
                decision=slip.decision,
                reason_code=slip.reason_code,
                allocated_grams=slip.allocated_grams,
                allocated_boxes=slip.allocated_boxes,
                config_hash=slip.config_hash,
                recorded_utc=slip.recorded_utc,
                payload=slip.payload,
            )
            if slip.prev_digest != expected_prev or slip.entry_digest != recomputed:
                broken.append(slip.slip_id)
            expected_prev = slip.entry_digest
        if broken:
            return LedgerVerificationResult(
                valid=False,
                checked_slips=len(slips),
                broken_slip_ids=tuple(broken),
                detail=f"Hash chain verification failed on {len(broken)} slip(s).",
            )
        return LedgerVerificationResult(
            valid=True,
            checked_slips=len(slips),
            broken_slip_ids=(),
            detail=f"Verified {len(slips)} slip(s) with intact SHA-256 chain.",
        )

    def export_atomic_json(self, output_path: str | Path, config_hash: str | None = None) -> DispatchExportReceipt:
        """Atomically export dispatch ledger to JSON via sibling temp file, fsync, and os.replace."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        slips = self.list_slips(limit=100000)
        if config_hash:
            slips = [s for s in slips if s.config_hash == config_hash]
        verification = self.verify_chain()
        exported_utc = self._utc_now()
        document = {
            "exported_utc": exported_utc,
            "config_hash": config_hash or self._active_config_hash,
            "chain_valid": verification.valid,
            "slip_count": len(slips),
            "slips": [
                {
                    "slip_id": s.slip_id,
                    "request_id": s.request_id,
                    "lot_id": s.lot_id,
                    "decision": s.decision,
                    "reason_code": s.reason_code,
                    "allocated_grams": s.allocated_grams,
                    "allocated_boxes": s.allocated_boxes,
                    "config_hash": s.config_hash,
                    "prev_digest": s.prev_digest,
                    "entry_digest": s.entry_digest,
                    "recorded_utc": s.recorded_utc,
                    "payload": s.payload,
                }
                for s in slips
            ],
        }
        serialized = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
        payload_bytes = serialized.encode("utf-8")
        digest = hashlib.sha256(payload_bytes).hexdigest()

        tmp_path = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            with open(tmp_path, "wb") as handle:
                handle.write(payload_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

        return DispatchExportReceipt(
            output_path=str(target),
            slip_count=len(slips),
            payload_sha256=digest,
            chain_valid=verification.valid,
            exported_utc=exported_utc,
        )
