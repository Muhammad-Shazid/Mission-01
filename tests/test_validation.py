"""Door-guard tests: every event type passes when valid, and each error code fires (PS §7, §8.4)."""
import copy

import pytest

from app.validation import validate_event

CUSTOMER = {
    "id": "C-1", "segment": "SALARIED", "age_band": "26-35", "account_age_days": 10,
    "last_active_days": 1, "avg_monthly_out": 0, "home_geo": "Rajshahi",
}
ENV = {"session_id": "S-1", "seq": 2, "ts": "2026-12-10T23:00:00+06:00", "received_at": "2026-12-10T23:00:01+06:00"}
RULESET = {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"},
           "rules": [{"id": "R1", "priority": 1, "enabled": True, "text": "x"}]}

VALID = {
    "ANALYST_VERDICT": {"ref_seq": 1, "verdict": "FRAUD"},
    "BENEFICIARY_ADD": {"customer": CUSTOMER, "beneficiary": {"account_id": "X-1", "bank": "B", "name": "N"}},
    "BILL_PAY": {"customer": CUSTOMER, "account_id": "A-1", "amount": 10, "biller_category": "ELECTRICITY"},
    "CARD_TXN": {"customer": CUSTOMER, "account_id": "A-1", "amount": 10, "card_id": "K-1",
                 "merchant": {"id": "M", "category": "GROCERY", "country": "BD"}, "entry_mode": "POS"},
    "DEVICE_CHANGE": {"customer": CUSTOMER, "old_device_id": "D1", "new_device_id": "D2"},
    "LOGIN": {"customer": CUSTOMER, "device_id": "D1", "geo": "Dhaka", "success": False},
    "MFS_CASHOUT": {"customer": CUSTOMER, "account_id": "A-1", "amount": 10, "agent_id": "AG", "geo": "Dhaka"},
    "PASSWORD_RESET": {"customer": CUSTOMER, "device_id": "D1", "method": "SMS_OTP"},
    "REMITTANCE_IN": {"customer": CUSTOMER, "account_id": "A-1", "amount": 10, "source_country": "AE"},
    "RULES_UPDATE": {"rules": RULESET},
    "SALARY_CREDIT": {"customer": CUSTOMER, "account_id": "A-1", "amount": 10, "source": "ACME"},
    "SESSION_END": {},
    "SESSION_START": {"config": {"night_start": ENV["ts"], "night_end": ENV["ts"], "hold_capacity_per_hour": 5,
                                 "gap_timeout_ms": 1500, "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 5}],
                                 "rules": RULESET}},
    "SIM_SWAP": {"customer": CUSTOMER},
    "TRANSFER": {"customer": CUSTOMER, "account_id": "A-1", "amount": 10, "rail": "NPSB", "device_id": "D1",
                 "geo": "Dhaka", "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
                 "memo": None},
}


def ev(etype, **changes):
    e = {**copy.deepcopy(ENV), "type": etype, **copy.deepcopy(VALID[etype])}
    e.update(changes)
    return e


def code(e):
    r = validate_event(e)
    return None if r is None else (r.status, r.body["error"])


@pytest.mark.parametrize("etype", sorted(VALID))
def test_every_type_valid(etype):
    assert code(ev(etype)) is None


@pytest.mark.parametrize("etype", sorted(VALID))
def test_extra_fields_ignored(etype):
    assert code(ev(etype, something_new={"a": 1})) is None


def test_malformed():
    assert code([1, 2]) == (400, "MALFORMED_JSON")
    assert code("x") == (400, "MALFORMED_JSON")


@pytest.mark.parametrize("field", ["session_id", "seq", "type", "ts", "received_at"])
def test_envelope_missing_or_null(field):
    e = ev("SIM_SWAP"); del e[field]
    assert code(e) == (400, "MISSING_FIELD")
    e = ev("SIM_SWAP"); e[field] = None
    assert code(e) == (400, "MISSING_FIELD")


def test_unknown_type():
    assert code(ev("SIM_SWAP", type="TELEPORT")) == (400, "UNKNOWN_TYPE")


@pytest.mark.parametrize("change", [
    {"seq": "2"}, {"seq": 0}, {"seq": True}, {"seq": 2.0}, {"ts": "2026-12-10 23:00:00"},
    {"ts": "2026-12-10T23:00:00Z"}, {"received_at": "2026-12-10T22:59:59+06:00"}, {"session_id": 5},
])
def test_envelope_invalid(change):
    assert code(ev("SIM_SWAP", **change)) == (400, "INVALID_FIELD")


@pytest.mark.parametrize("amount", [0, -5, 1.5, "10", True])
def test_amount_invalid(amount):
    assert code(ev("TRANSFER", amount=amount)) == (400, "INVALID_FIELD")


def test_transfer_specifics():
    assert code(ev("TRANSFER", rail="SWIFT")) == (400, "INVALID_FIELD")
    e = ev("TRANSFER"); del e["counterparty"]["first_seen"]
    assert code(e) == (400, "MISSING_FIELD")
    e = ev("TRANSFER"); e["counterparty"]["first_seen"] = "2026-13-01"
    assert code(e) == (400, "INVALID_FIELD")
    e = ev("TRANSFER"); e["counterparty"]["first_seen"] = "2026-01-05"
    assert code(e) is None
    e = ev("TRANSFER"); del e["memo"]
    assert code(e) is None
    assert code(ev("TRANSFER", memo=5)) == (400, "INVALID_FIELD")
    e = ev("TRANSFER"); del e["amount"]
    assert code(e) == (400, "MISSING_FIELD")


def test_nested_customer():
    e = ev("LOGIN"); del e["customer"]["home_geo"]
    assert code(e) == (400, "MISSING_FIELD")
    e = ev("LOGIN"); e["customer"]["segment"] = "VIP"
    assert code(e) == (400, "INVALID_FIELD")
    assert code(ev("LOGIN", success="false")) == (400, "INVALID_FIELD")
    assert code(ev("CARD_TXN", entry_mode="ATM")) == (400, "INVALID_FIELD")
    assert code(ev("ANALYST_VERDICT", verdict="MAYBE")) == (400, "INVALID_FIELD")


def test_config():
    e = ev("SESSION_START"); del e["config"]["accounts"]
    assert code(e) == (400, "MISSING_FIELD")
    e = ev("SESSION_START"); e["config"]["gap_timeout_ms"] = "1500"
    assert code(e) == (400, "INVALID_FIELD")
