"""Facts: compute the value of one keyword (event field, built-in or feature) for the current event.

Plain words: a rule asks questions like "how many failed logins in the last 45 minutes?".
This file answers each question from the current event and the night's history.
Spec: Rule Language §1.5, §1.6 and the §2 keyword table. Anything unknown is MISSING.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable

from app import keywords
from app.models import DHAKA, MISSING, MONEY_OUT_TYPES, HistEvent


@dataclass
class FactContext:
    event: dict  # current validated event (JSON as received)
    ts: datetime  # parsed ts of the current event (aware, +06:00)
    history: list[HistEvent]  # earlier processed events of this night, seq order, without the current one
    available_balance: int | None = None  # available balance of account_id just before this event (money-out)
    confirmed_fraud_payees: set[str] = field(default_factory=set)  # payees confirmed FRAUD by analysts


# ---------------------------------------------------------------- small helpers

def is_number(v: Any) -> bool:
    """JSON number: int or float, but never a boolean (booleans are not numbers)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def is_amount(v: Any) -> bool:
    """An amount we can add or compare: a whole number that is not a boolean."""
    return isinstance(v, int) and not isinstance(v, bool)


def get_path(obj: Any, path: str) -> Any:
    """Walk a dotted path through nested objects. Absent, null or through a list -> MISSING."""
    if not isinstance(path, str) or path == "":
        return MISSING
    cur = obj
    for part in path.split("."):
        if part == "" or not isinstance(cur, dict) or part not in cur:
            return MISSING
        cur = cur[part]
    if cur is None:
        return MISSING
    return cur


def typed_key(v: Any) -> Any:
    """A hashable key where values of different JSON types never collide (True != 1, "1" != 1)."""
    if isinstance(v, bool):
        return ("bool", v)
    if is_number(v):
        return ("num", v)
    if isinstance(v, str):
        return ("str", v)
    try:
        return ("json", json.dumps(v, sort_keys=True, ensure_ascii=False))
    except (TypeError, ValueError):
        return ("other", repr(v))


def floor_minutes(later: datetime, earlier: datetime) -> int:
    """Whole minutes from earlier to later, rounded down."""
    return int((later - earlier).total_seconds() // 60)


# ---------------------------------------------------------------- feature table (RL §2)

OUT = frozenset(MONEY_OUT_TYPES)  # TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY


def _f_success(value: bool) -> Callable[[dict], bool]:
    return lambda e: get_path(e, "success") is value


def _f_amount_at_least(n: int) -> Callable[[dict], bool]:
    def check(e: dict) -> bool:
        a = get_path(e, "amount")
        return is_amount(a) and a >= n
    return check


def _f_amount_at_most(n: int) -> Callable[[dict], bool]:
    def check(e: dict) -> bool:
        a = get_path(e, "amount")
        return is_amount(a) and a <= n
    return check


def _f_first_seen_missing(e: dict) -> bool:
    return get_path(e, "counterparty.first_seen") is MISSING


@dataclass(frozen=True)
class FeatureSpec:
    types: frozenset  # event types that count
    key: str  # path shared with the current event
    agg: str  # count | sum | max | distinct | latest | since
    window: int | None = None  # minutes, None for latest/since (no window)
    include_current: bool = False  # "the current event also counts if it qualifies"
    field: str | None = None  # field for distinct / latest
    filter: Callable[[dict], bool] | None = None


ACC, CUST, CARD, DEV, PAYEE = "account_id", "customer.id", "card_id", "device_id", "counterparty.account_id"
T = frozenset

FEATURE_SPECS: dict[str, FeatureSpec] = {
    "f.agents_90m": FeatureSpec(T({"MFS_CASHOUT"}), ACC, "distinct", 90, True, field="agent_id"),
    "f.bills_20m": FeatureSpec(T({"BILL_PAY"}), ACC, "count", 20),
    "f.card_30m": FeatureSpec(T({"CARD_TXN"}), CARD, "count", 30),
    "f.card_cnt_5m": FeatureSpec(T({"CARD_TXN"}), CARD, "count", 5),
    "f.card_count_10m": FeatureSpec(T({"CARD_TXN"}), CARD, "count", 10),
    "f.card_max_120m": FeatureSpec(T({"CARD_TXN"}), CARD, "max", 120, True),
    "f.card_max_30m": FeatureSpec(T({"CARD_TXN"}), CARD, "max", 30),
    "f.card_txn_15m": FeatureSpec(T({"CARD_TXN"}), CARD, "count", 15),
    "f.cash_count_60m": FeatureSpec(T({"MFS_CASHOUT"}), CUST, "count", 60),
    "f.cash_max_45m": FeatureSpec(T({"MFS_CASHOUT"}), ACC, "max", 45),
    "f.cashouts_10m": FeatureSpec(T({"MFS_CASHOUT"}), ACC, "count", 10),
    "f.cp_senders_30m": FeatureSpec(T({"TRANSFER"}), PAYEE, "distinct", 30, True, field="account_id"),
    "f.cust_amt_60m": FeatureSpec(T({"TRANSFER", "LOGIN"}), CUST, "sum", 60),
    "f.dev_big_60m": FeatureSpec(T({"TRANSFER", "MFS_CASHOUT"}), DEV, "count", 60, filter=_f_amount_at_least(10000)),
    "f.dev_fail_30m": FeatureSpec(T({"LOGIN"}), DEV, "count", 30, filter=_f_success(False)),
    "f.dev_people_60m": FeatureSpec(T({"LOGIN", "TRANSFER"}), DEV, "distinct", 60, field="customer.id"),
    "f.devices_60m": FeatureSpec(T({"LOGIN"}), CUST, "distinct", 60, field="device_id"),
    "f.failed_25m": FeatureSpec(T({"LOGIN"}), CUST, "count", 25, filter=_f_success(False)),
    "f.last_memo": FeatureSpec(T({"TRANSFER"}), ACC, "latest", field="memo"),
    "f.last_out_memo": FeatureSpec(T({"TRANSFER", "MFS_CASHOUT"}), ACC, "latest", field="memo"),
    "f.last_reset_method": FeatureSpec(T({"PASSWORD_RESET"}), CUST, "latest", field="method"),
    "f.mins_since_device_change": FeatureSpec(T({"DEVICE_CHANGE"}), CUST, "since"),
    "f.mins_since_fail": FeatureSpec(T({"LOGIN"}), CUST, "since", filter=_f_success(False)),
    "f.mins_since_login": FeatureSpec(T({"LOGIN"}), CUST, "since", filter=_f_success(True)),
    "f.mins_since_out": FeatureSpec(OUT, ACC, "since"),
    "f.mins_since_reset": FeatureSpec(T({"PASSWORD_RESET"}), CUST, "since"),
    "f.mins_since_sim_swap": FeatureSpec(T({"SIM_SWAP"}), CUST, "since"),
    "f.new_device": FeatureSpec(T({"DEVICE_CHANGE"}), CUST, "latest", field="new_device_id"),
    "f.out_cnt_60m": FeatureSpec(OUT, ACC, "count", 60),
    "f.out_new_sum_90m": FeatureSpec(T({"TRANSFER"}), ACC, "sum", 90, filter=_f_first_seen_missing),
    "f.out_sum_30m_inc": FeatureSpec(OUT, ACC, "sum", 30, True),
    "f.payers_60m": FeatureSpec(T({"TRANSFER"}), PAYEE, "distinct", 60, field="account_id"),
    "f.senders_15m": FeatureSpec(T({"TRANSFER"}), PAYEE, "distinct", 15, True, field="account_id"),
    "f.senders_to_cp_60m": FeatureSpec(T({"TRANSFER"}), PAYEE, "distinct", 60, True, field="account_id"),
    "f.small_card_10m": FeatureSpec(T({"CARD_TXN"}), CARD, "count", 10, filter=_f_amount_at_most(100)),
    "f.tr_max_60m": FeatureSpec(T({"TRANSFER"}), ACC, "max", 60),
}
for _n in (20, 30, 45, 60):
    FEATURE_SPECS[f"f.failed_logins_{_n}m"] = FeatureSpec(T({"LOGIN"}), CUST, "count", _n, filter=_f_success(False))
for _n in (10, 15, 20, 25, 30):
    FEATURE_SPECS[f"f.out_count_{_n}m"] = FeatureSpec(OUT, ACC, "count", _n)
for _n in (15, 30, 60, 90):
    FEATURE_SPECS[f"f.out_sum_{_n}m"] = FeatureSpec(OUT, ACC, "sum", _n)


def _qualifies(spec: FeatureSpec, etype: Any, event: dict) -> bool:
    if etype not in spec.types:
        return False
    return spec.filter is None or bool(spec.filter(event))


def compute_feature(spec: FeatureSpec, ctx: FactContext) -> Any:
    cur_key = get_path(ctx.event, spec.key)
    if cur_key is MISSING:
        return MISSING
    want = typed_key(cur_key)
    t = ctx.ts

    # Past events that qualify: right type, filter passes, same key value.
    matches: list[HistEvent] = []
    lo = t - timedelta(minutes=spec.window) if spec.window is not None else None
    for h in ctx.history:
        if not _qualifies(spec, h.type, h.event):
            continue
        k = get_path(h.event, spec.key)
        if k is MISSING or typed_key(k) != want:
            continue
        if lo is not None and not (lo <= h.ts <= t):
            continue
        matches.append(h)

    if spec.agg in ("latest", "since"):
        if not matches:
            return MISSING
        last = max(matches, key=lambda h: (h.ts, h.seq))
        if spec.agg == "since":
            return floor_minutes(t, last.ts)
        return get_path(last.event, spec.field)

    events = [h.event for h in matches]
    if spec.include_current and _qualifies(spec, ctx.event.get("type"), ctx.event):
        events.append(ctx.event)

    if spec.agg == "count":
        return len(events)
    if spec.agg == "sum":
        return sum(a for a in (get_path(e, "amount") for e in events) if is_amount(a))
    if spec.agg == "max":
        amounts = [a for a in (get_path(e, "amount") for e in events) if is_amount(a)]
        return max(amounts) if amounts else MISSING
    if spec.agg == "distinct":
        seen = set()
        for e in events:
            v = get_path(e, spec.field)
            if v is not MISSING:
                seen.add(typed_key(v))
        return len(seen)
    return MISSING


# ---------------------------------------------------------------- built-in facts (RL §1.5)

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _builtin(name: str, ctx: FactContext) -> Any:
    e = ctx.event
    etype = e.get("type")
    money_out = etype in MONEY_OUT_TYPES
    transfer = etype == "TRANSFER"

    if name == "account.balance":
        if not money_out or ctx.available_balance is None or not is_amount(ctx.available_balance):
            return MISSING
        return ctx.available_balance
    if name == "txn.hour":
        return ctx.ts.astimezone(DHAKA).hour if money_out else MISSING
    if name == "txn.geo_is_home":
        if etype not in ("TRANSFER", "MFS_CASHOUT"):
            return MISSING
        geo, home = get_path(e, "geo"), get_path(e, "customer.home_geo")
        if geo is MISSING or home is MISSING:
            return MISSING
        return typed_key(geo) == typed_key(home)
    if name == "txn.amount_pct_of_monthly_avg":
        if not money_out:
            return MISSING
        amount, avg = get_path(e, "amount"), get_path(e, "customer.avg_monthly_out")
        if not is_amount(amount) or not is_amount(avg):
            return MISSING
        return (amount * 100) // max(1, avg)

    if not transfer:
        return MISSING
    cp = e.get("counterparty")
    if not isinstance(cp, dict):
        return MISSING

    if name == "counterparty.is_new":
        return cp.get("first_seen") is None
    if name == "counterparty.first_seen_days":
        fs = cp.get("first_seen")
        if not isinstance(fs, str) or not _DATE_RE.fullmatch(fs):
            return MISSING
        try:
            d = date.fromisoformat(fs)
        except ValueError:
            return MISSING
        return (ctx.ts.astimezone(DHAKA).date() - d).days
    payee = get_path(e, "counterparty.account_id")
    if payee is MISSING:
        return MISSING
    if name == "counterparty.confirmed_fraud":
        return isinstance(payee, str) and payee in ctx.confirmed_fraud_payees
    if name == "counterparty.mins_since_beneficiary_add":
        cust = get_path(e, "customer.id")
        if cust is MISSING:
            return MISSING
        best: HistEvent | None = None
        for h in ctx.history:
            if h.type != "BENEFICIARY_ADD":
                continue
            hc = get_path(h.event, "customer.id")
            hb = get_path(h.event, "beneficiary.account_id")
            if hc is MISSING or hb is MISSING:
                continue
            if typed_key(hc) != typed_key(cust) or typed_key(hb) != typed_key(payee):
                continue
            if best is None or (h.ts, h.seq) >= (best.ts, best.seq):
                best = h
        return MISSING if best is None else floor_minutes(ctx.ts, best.ts)
    return MISSING


# ---------------------------------------------------------------- entry point

def compute_fact(name: str, ctx: FactContext) -> Any:
    """Value of one keyword for the current event, or MISSING. Never raises."""
    try:
        if not isinstance(name, str) or not keywords.is_known(name):
            return MISSING
        if name.startswith("event."):
            return get_path(ctx.event, name[len("event."):])
        if name in keywords.BUILTINS:
            return _builtin(name, ctx)
        spec = FEATURE_SPECS.get(name)
        if spec is None:
            return MISSING
        return compute_feature(spec, ctx)
    except Exception:  # never let a fact crash a decision
        return MISSING
