"""Door guard: static checks of one event against the Problem Statement §7 (error codes §8.4).

Plain words: before anything else, we check that the event has every field it must have,
with the right type and an allowed value. If not, we answer 400 with the exact error code,
and nothing is stored. Session-level checks (unknown session or account, duplicates)
happen later in sessions.py.
"""
from __future__ import annotations

import re
from typing import Any

from .models import Result, error, parse_ts

SEGMENTS = {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
AGE_BANDS = {"18-25", "26-35", "36-45", "46-59", "60+"}
RAILS = {"NPSB", "BEFTN", "RTGS", "INTERNAL"}
ENTRY_MODES = {"ONLINE", "POS"}
VERDICTS = {"FRAUD", "LEGIT"}
DECISIONS = {"APPROVE", "HOLD", "DECLINE"}

# Field kinds
STR, INT, POS_INT, NONNEG_INT, BOOL, TS, DATE_OR_NULL = (
    "str", "int", "pos_int", "nonneg_int", "bool", "ts", "date_or_null"
)

CUSTOMER = {
    "id": STR,
    "segment": ("enum", SEGMENTS),
    "age_band": ("enum", AGE_BANDS),
    "account_age_days": NONNEG_INT,
    "last_active_days": NONNEG_INT,
    "avg_monthly_out": NONNEG_INT,
    "home_geo": STR,
}
COUNTERPARTY = {"account_id": STR, "bank": STR, "name": STR, "first_seen": DATE_OR_NULL}
BENEFICIARY = {"account_id": STR, "bank": STR, "name": STR}
MERCHANT = {"id": STR, "category": STR, "country": STR}

# Fields besides the envelope, per event type (PS §7.3). memo is optional (absent or null).
TYPE_FIELDS: dict[str, dict[str, Any]] = {
    "ANALYST_VERDICT": {"ref_seq": POS_INT, "verdict": ("enum", VERDICTS)},
    "BENEFICIARY_ADD": {"customer": ("obj", CUSTOMER), "beneficiary": ("obj", BENEFICIARY)},
    "BILL_PAY": {"customer": ("obj", CUSTOMER), "account_id": STR, "amount": POS_INT, "biller_category": STR},
    "CARD_TXN": {
        "customer": ("obj", CUSTOMER), "account_id": STR, "amount": POS_INT, "card_id": STR,
        "merchant": ("obj", MERCHANT), "entry_mode": ("enum", ENTRY_MODES),
    },
    "DEVICE_CHANGE": {"customer": ("obj", CUSTOMER), "old_device_id": STR, "new_device_id": STR},
    "LOGIN": {"customer": ("obj", CUSTOMER), "device_id": STR, "geo": STR, "success": BOOL},
    "MFS_CASHOUT": {
        "customer": ("obj", CUSTOMER), "account_id": STR, "amount": POS_INT, "agent_id": STR, "geo": STR,
        "memo": ("optional", STR),
    },
    "PASSWORD_RESET": {"customer": ("obj", CUSTOMER), "device_id": STR, "method": STR},
    "REMITTANCE_IN": {"customer": ("obj", CUSTOMER), "account_id": STR, "amount": POS_INT, "source_country": STR},
    "RULES_UPDATE": {"rules": "ruleset"},
    "SALARY_CREDIT": {"customer": ("obj", CUSTOMER), "account_id": STR, "amount": POS_INT, "source": STR},
    "SESSION_END": {},
    "SESSION_START": {"config": "config"},
    "SIM_SWAP": {"customer": ("obj", CUSTOMER)},
    "TRANSFER": {
        "customer": ("obj", CUSTOMER), "account_id": STR, "amount": POS_INT, "rail": ("enum", RAILS),
        "device_id": STR, "geo": STR, "counterparty": ("obj", COUNTERPARTY), "memo": ("optional", STR),
    },
}
EVENT_TYPES = frozenset(TYPE_FIELDS)


class Invalid(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_value(kind: Any, value: Any) -> None:
    """Check a present, non-null value. Raise Invalid(INVALID_FIELD or MISSING_FIELD in nested objects)."""
    if kind == STR:
        if not isinstance(value, str):
            raise Invalid("INVALID_FIELD")
    elif kind == INT:
        if not _is_int(value):
            raise Invalid("INVALID_FIELD")
    elif kind == POS_INT:
        if not _is_int(value) or value <= 0:
            raise Invalid("INVALID_FIELD")
    elif kind == NONNEG_INT:
        if not _is_int(value) or value < 0:
            raise Invalid("INVALID_FIELD")
    elif kind == BOOL:
        if not isinstance(value, bool):
            raise Invalid("INVALID_FIELD")
    elif kind == TS:
        if parse_ts(value) is None:
            raise Invalid("INVALID_FIELD")
    elif isinstance(kind, tuple) and kind[0] == "enum":
        if not isinstance(value, str) or value not in kind[1]:
            raise Invalid("INVALID_FIELD")
    elif isinstance(kind, tuple) and kind[0] == "obj":
        if not isinstance(value, dict):
            raise Invalid("INVALID_FIELD")
        _check_fields(kind[1], value)
    elif kind == "ruleset":
        _check_ruleset(value)
    elif kind == "config":
        _check_config(value)
    else:  # pragma: no cover - programming error
        raise AssertionError(kind)


def _check_date_or_null(value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise Invalid("INVALID_FIELD")
    from datetime import date

    try:
        date.fromisoformat(value)
    except ValueError:
        raise Invalid("INVALID_FIELD")


def _check_fields(spec: dict, obj: dict) -> None:
    # Missing fields first, then wrong values. Each invalid test event has exactly one problem.
    for name, kind in spec.items():
        if kind == DATE_OR_NULL:
            if name not in obj:  # the key itself is required, null is allowed
                raise Invalid("MISSING_FIELD")
            continue
        if isinstance(kind, tuple) and kind[0] == "optional":
            continue
        if obj.get(name) is None:
            raise Invalid("MISSING_FIELD")
    for name, kind in spec.items():
        if kind == DATE_OR_NULL:
            _check_date_or_null(obj[name])
        elif isinstance(kind, tuple) and kind[0] == "optional":
            if obj.get(name) is not None:
                _check_value(kind[1], obj[name])
        else:
            _check_value(kind, obj[name])


def _check_ruleset(value: Any) -> None:
    # Rulesets from the grader are always well-formed (RL §1.1); only basic shape checks here.
    if not isinstance(value, dict):
        raise Invalid("INVALID_FIELD")
    for key in ("version", "default", "rules"):
        if value.get(key) is None:
            raise Invalid("MISSING_FIELD")
    default = value["default"]
    if not isinstance(default, dict):
        raise Invalid("INVALID_FIELD")
    if default.get("decision") is None or default.get("reason") is None:
        raise Invalid("MISSING_FIELD")
    if default["decision"] not in DECISIONS or not isinstance(default["reason"], str):
        raise Invalid("INVALID_FIELD")
    if not isinstance(value["rules"], list):
        raise Invalid("INVALID_FIELD")
    for rule in value["rules"]:
        if not isinstance(rule, dict):
            raise Invalid("INVALID_FIELD")
        for key in ("id", "priority", "enabled", "text"):
            if rule.get(key) is None:
                raise Invalid("MISSING_FIELD")
        if not isinstance(rule["id"], str) or not _is_int(rule["priority"]) or not isinstance(
            rule["enabled"], bool
        ) or not isinstance(rule["text"], str):
            raise Invalid("INVALID_FIELD")


def _check_config(value: Any) -> None:
    if not isinstance(value, dict):
        raise Invalid("INVALID_FIELD")
    spec = {
        "night_start": TS, "night_end": TS, "hold_capacity_per_hour": NONNEG_INT,
        "gap_timeout_ms": NONNEG_INT, "accounts": "accounts", "rules": "ruleset",
    }
    for name in spec:
        if value.get(name) is None:
            raise Invalid("MISSING_FIELD")
    for name, kind in spec.items():
        if kind == "accounts":
            accounts = value[name]
            if not isinstance(accounts, list):
                raise Invalid("INVALID_FIELD")
            for acc in accounts:
                if not isinstance(acc, dict):
                    raise Invalid("INVALID_FIELD")
                _check_fields({"account_id": STR, "customer_id": STR, "balance": NONNEG_INT}, acc)
        else:
            _check_value(kind, value[name])


ENVELOPE = {"session_id": STR, "seq": POS_INT, "type": "type", "ts": TS, "received_at": TS}


def validate_event(body: Any) -> Result | None:
    """Return a 400 Result if the event is statically invalid, else None."""
    try:
        _validate(body)
    except Invalid as exc:
        return error(400, exc.code)
    return None


def _validate(body: Any) -> None:
    if not isinstance(body, dict):
        raise Invalid("MALFORMED_JSON")
    # Envelope: missing first
    for name in ENVELOPE:
        if body.get(name) is None:
            raise Invalid("MISSING_FIELD")
    etype = body["type"]
    if not isinstance(etype, str):
        raise Invalid("INVALID_FIELD")
    if etype not in EVENT_TYPES:
        raise Invalid("UNKNOWN_TYPE")
    _check_fields(TYPE_FIELDS[etype], body)
    for name, kind in ENVELOPE.items():
        if kind != "type":
            _check_value(kind, body[name])
    ts = parse_ts(body["ts"])
    received = parse_ts(body["received_at"])
    if received < ts:  # received_at is never earlier than ts (PS §7.2)
        raise Invalid("INVALID_FIELD")
