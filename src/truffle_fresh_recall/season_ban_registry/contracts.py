"""Contracts for versioned truffle season-ban and cold-chain policy registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class StalePolicyVersionError(RuntimeError):
    """Raised when optimistic version check fails inside BEGIN IMMEDIATE transaction."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.code = "STALE_POLICY_VERSION"
        super().__init__(
            f"STALE_POLICY_VERSION: expected active version {expected_version}, "
            f"but current active version is {actual_version}."
        )


class PolicyInvalidationSubscriber(Protocol):
    """Public protocol implemented by downstream caches subscribing to config_hash updates."""

    def invalidate_cache(self, new_config_hash: str, reason: str = "policy_update") -> int:
        ...


@dataclass(frozen=True)
class PolicyEdition:
    """Immutable snapshot of a published closed-season and cold-chain policy."""

    version: int
    edition_code: str
    config_hash: str
    payload: dict[str, Any]
    is_active: bool
    parent_version: int | None
    created_utc: str
    notes: str = ""


@dataclass(frozen=True)
class PublishPolicyRequest:
    """Optimistically locked policy publish command."""

    expected_version: int
    edition_code: str
    payload: dict[str, Any]
    notes: str = ""


@dataclass(frozen=True)
class RollbackPolicyRequest:
    """Optimistically locked rollback command targeting an earlier policy version."""

    expected_version: int
    target_version: int
    notes: str = ""


@dataclass(frozen=True)
class InvalidationBroadcastResult:
    """Result of publishing/rolling back a policy and invalidating downstream module caches."""

    edition: PolicyEdition
    action: str
    cleared_by_module: dict[str, int] = field(default_factory=dict)
