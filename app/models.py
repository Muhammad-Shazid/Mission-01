"""Shared types used by every module (the contracts between the parts).

Plain words: this file names the things that move between the parts of Night Watch:
an event, a compiled rule, a ruleset, an HTTP result and the "missing" marker.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

# Bangladesh time (UTC+06:00). Every timestamp in the contest uses it.
DHAKA = timezone(timedelta(hours=6))


class _Missing:
    """Marker for a fact that is missing (absent, null or not defined). Never equal to anything."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:  # pragma: no cover - debug only
        return "MISSING"

    def __bool__(self) -> bool:
        return False


MISSING = _Missing()

# Event type groups (Problem Statement §7.3, §10.1)
MONEY_IN_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES

DECISIONS = ("APPROVE", "HOLD", "DECLINE")
FRAUD_REASONS = (
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
)
RULE_REASONS = FRAUD_REASONS + ("NONE",)


@dataclass(frozen=True)
class HistEvent:
    """One valid, processed, non-duplicate event of a night (history entry for features)."""

    seq: int
    type: str
    ts: datetime  # timezone-aware, Dhaka offset
    event: dict  # the validated JSON event exactly as received


@dataclass(frozen=True)
class CompiledRule:
    """One rule after its English text was turned into an exact rule (Rule Language §1.1)."""

    id: str
    priority: int
    enabled: bool
    when: dict  # condition tree: {"fact","op","value"} | {"all":[...]} | {"any":[...]} | {"not": {...}}
    decision: str  # APPROVE | HOLD | DECLINE
    reason: str  # a fraud family or NONE
    freeze: bool
    stop: bool


@dataclass(frozen=True)
class Ruleset:
    version: str
    default_decision: str
    default_reason: str
    rules: tuple[CompiledRule, ...]  # sorted: priority ascending, then id by codepoint

    @staticmethod
    def sort_rules(rules) -> tuple[CompiledRule, ...]:
        return tuple(sorted(rules, key=lambda r: (r.priority, r.id)))


EMPTY_RULESET_DEFAULT = ("APPROVE", "NONE")


class CompilationFailed(Exception):
    """The English of a ruleset could not be turned into rules (answer 422)."""


@dataclass
class Result:
    """What /decide answers: an HTTP status and a JSON body."""

    status: int
    body: dict = field(default_factory=dict)


def error(status: int, code: str) -> Result:
    return Result(status, {"error": code})


ACK_BODY = {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}


def ack() -> Result:
    return Result(200, {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []})


def parse_ts(value: Any) -> datetime | None:
    """Parse YYYY-MM-DDTHH:MM:SS+06:00 strictly. Returns None if the format is wrong."""
    import re

    if not isinstance(value, str):
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00", value):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None
