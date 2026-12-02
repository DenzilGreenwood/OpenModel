"""OM-R001: Extended state space sentinel (⊥_policy) and policy exception."""

from __future__ import annotations

from typing import Any


class _DeniedSentinel:
    """Singleton representing ⊥_policy in the extended state space X^⊥ = X ∪ {⊥_policy}."""

    _instance: _DeniedSentinel | None = None

    def __new__(cls) -> _DeniedSentinel:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "<BOT_POLICY:DENIED>"

    def __str__(self) -> str:
        return "<BOT_POLICY:DENIED>"


DENIED = _DeniedSentinel()


def is_denied(value: Any) -> bool:
    """Return True iff value is the explicit ⊥_policy denial sentinel."""
    return value is DENIED


class PolicyViolationError(RuntimeError):
    """Raised when a governance policy matrix or invariant is violated."""
