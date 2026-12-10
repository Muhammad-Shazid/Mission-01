"""Tests for facts (app/facts.py) and the rule engine (app/rule_engine.py)."""
from __future__ import annotations

import unicodedata

import pytest

from app import keywords
from app.facts import FEATURE_SPECS, FactContext, compute_fact
from app.models import MISSING, CompiledRule, HistEvent, Ruleset, parse_ts
from app.rule_engine import combine, eval_condition, evaluate, facts_read

CUST = {"id": "C-113", "segment": "SALARIED", "age_band": "26-35", "account_age_days": 1460,
        "last_active_days": 1, "avg_monthly_out": 30000, "home_geo": "Rajshahi"}


def ts(hms: str) -> str:
    return f"2026-12-10T{hms}+06:00"


def ev(seq: int, typ: str, at: str, **kw) -> dict:
    e = {"session_id": "S-1", "seq": seq, "type": typ, "ts": ts(at), "received_at": ts(at)}
    if typ not in ("SESSION_START", "RULES_UPDATE", "ANALYST_VERDICT"):
        e["customer"] = dict(CUST)
    e.update(kw)
    return e


def hist(*events: dict) -> list[HistEvent]:
    return [HistEvent(e["seq"], e["type"], parse_ts(e["ts"]), e) for e in events]


def ctx_for(current: dict, history=(), balance=None, fraud=()) -> FactContext:
    return FactContext(event=current, ts=parse_ts(current["ts"]), history=hist(*history),
                       available_balance=balance, confirmed_fraud_payees=set(fraud))


def transfer(seq, at, amount=1000, account="A-113", payee="X-771", first_seen=None, **kw):
    return ev(seq, "TRANSFER", at, account_id=account, amount=amount, rail="NPSB", device_id="D-1",
              geo="Dhaka", counterparty={"account_id": payee, "bank": "EBL", "name": "R", "first_seen": first_seen},
              **kw)


def leaf(fact, op, value=None):
    return {"fact": fact, "op": op, "value": value}


def rule(id, when, decision="HOLD", reason="ACCOUNT_TAKEOVER", priority=10, enabled=True, freeze=False, stop=False):
    return CompiledRule(id=id, priority=priority, enabled=enabled, when=when, decision=decision,
                        reason=reason, freeze=freeze, stop=stop)


def ruleset(*rules, default=("APPROVE", "NONE")):
    return Ruleset(version="T", default_decision=default[0], default_reason=default[1],
                   rules=Ruleset.sort_rules(rules))


# ================================================================ Night 0

def test_night0_r2():
    r2 = ruleset(
        rule("R-ATO-02", {"all": [
            leaf("f.mins_since_sim_swap", "lte", 60),
            leaf("counterparty.is_new", "eq", True),
            {"any": [leaf("event.amount", "gte", 50000), leaf("f.out_count_10m", "gte", 1)]}]},
            decision="DECLINE", freeze=True, stop=True, priority=10),
        rule("R-ATO-03", {"all": [
            leaf("f.failed_logins_45m", "gte", 2), leaf("f.mins_since_sim_swap", "lte", 60)]},
            decision="HOLD", priority=20),
    )
    history = [
        {"session_id": "S-014", "seq": 1, "type": "SESSION_START", "ts": ts("22:30:00")},
        ev(2, "LOGIN", "22:40:00", device_id="D-ff02", geo="Dhaka", success=False),
        ev(3, "LOGIN", "23:03:00", device_id="D-ff02", geo="Dhaka", success=False),
        ev(4, "SIM_SWAP", "23:05:00"),
        {"session_id": "S-014", "seq": 5, "type": "RULES_UPDATE", "ts": ts("23:10:00")},
    ]
    cur = transfer(6, "23:20:00", amount=15000, memo="invest bonus")
    res = evaluate(r2, ctx_for(cur, history, balance=80000))
    assert res.decision == "HOLD"
    assert res.reason_codes == ["ACCOUNT_TAKEOVER"]
    assert res.matched_rules == ["R-ATO-03"]
    assert res.freeze is False
    assert res.facts == {"f.mins_since_sim_swap": 15, "counterparty.is_new": True,
                         "f.out_count_10m": 0, "f.failed_logins_45m": 2}
    assert list(res.facts) == ["f.mins_since_sim_swap", "counterparty.is_new", "f.out_count_10m",
                               "f.failed_logins_45m"]


# ================================================================ operators and types

CUR = transfer(10, "23:00:00", amount=5000, memo="Urgent PAYMENT", flag=True, zero=0, empty="")


def check(cond) -> bool:
    return eval_condition(cond, ctx_for(CUR), {})


@pytest.mark.parametrize("cond,expected", [
    (leaf("event.amount", "eq", 5000), True),
    (leaf("event.amount", "eq", 5000.0), True),
    (leaf("event.amount", "eq", "5000"), False),
    (leaf("event.flag", "eq", True), True),
    (leaf("event.flag", "eq", 1), False),          # bool is not a number
    (leaf("event.zero", "eq", False), False),
    (leaf("counterparty.is_new", "eq", 1), False),
    (leaf("event.flag", "neq", 1), False),         # type mismatch -> false, even for neq
    (leaf("event.amount", "neq", 4000), True),
    (leaf("event.amount", "neq", "x"), False),
    (leaf("event.nothing", "neq", 1), False),      # missing -> false for neq
    (leaf("event.nothing", "not_in", [1]), False),  # missing -> false for not_in
    (leaf("event.flag", "gt", 0), False),          # bool not numeric
    (leaf("event.amount", "gt", True), False),
    (leaf("event.amount", "gte", 5000), True),
    (leaf("event.amount", "gt", 5000), False),
    (leaf("event.amount", "lt", 5001), True),
    (leaf("event.amount", "lte", 4999), False),
    (leaf("event.amount", "gt", 2 ** 40), False),
    (leaf("event.rail", "gt", 1), False),
    (leaf("event.rail", "eq", "npsb"), False),     # case-sensitive
    (leaf("event.rail", "in", ["RTGS", "NPSB"]), True),
    (leaf("event.rail", "in", []), False),
    (leaf("event.rail", "not_in", []), True),
    (leaf("event.rail", "not_in", ["RTGS"]), True),
    (leaf("event.rail", "not_in", ["NPSB"]), False),
    (leaf("event.flag", "in", [1]), False),
    (leaf("event.flag", "not_in", [1]), True),
    (leaf("event.amount", "in", [True, "5000"]), False),
    (leaf("event.rail", "in", "NPSB"), False),     # value not a list
    (leaf("event.memo", "contains_any", ["payment"]), True),
    (leaf("event.memo", "contains_any", ["zzz", "URGENT"]), True),
    (leaf("event.memo", "contains_any", []), False),
    (leaf("event.memo", "contains_any", [""]), True),
    (leaf("event.empty", "contains_any", [""]), True),
    (leaf("event.nothing", "contains_any", [""]), False),
    (leaf("event.amount", "contains_any", ["5"]), False),
    (leaf("event.nothing", "is_missing"), True),
    (leaf("event.memo", "is_missing"), False),
    (leaf("event.empty", "is_missing"), False),    # "" is present
    (leaf("f.not_a_feature", "is_missing"), True),
    (leaf("risk.score", "gte", 0), False),
    (leaf("event.counterparty.first_seen", "is_missing"), True),  # null counts as missing
    (leaf("event.counterparty.account_id", "eq", "X-771"), True),
    (leaf("event.amount", "bogus_op", 1), False),
    ({"not": leaf("event.nothing", "neq", 1)}, True),
    ({"not": leaf("event.nothing", "eq", 1)}, True),
    ({"all": []}, True),
    ({"any": []}, False),
    ({"not": {"all": []}}, False),
    ({"any": [leaf("event.amount", "eq", 1), leaf("event.amount", "eq", 5000)]}, True),
    ({"all": [leaf("event.amount", "eq", 5000), leaf("event.nothing", "eq", 1)]}, False),
])
def test_operator_matrix(cond, expected):
    assert check(cond) is expected


def test_contains_any_nfc_bangla():
    decomposed = unicodedata.normalize("NFD", "টাকা পাঠাও বিকাশ")
    cur = transfer(1, "23:00:00", memo=decomposed)
    composed_word = unicodedata.normalize("NFC", "বিকাশ")
    assert eval_condition(leaf("event.memo", "contains_any", [composed_word]), ctx_for(cur), {}) is True
    cur2 = transfer(1, "23:00:00", memo="Ami BKASH e pathabo")
    assert eval_condition(leaf("event.memo", "contains_any", ["bkash"]), ctx_for(cur2), {}) is True


def test_array_paths_and_null():
    cur = transfer(1, "23:00:00", tags=["a", "b"], nested={"x": None})
    c = ctx_for(cur)
    assert compute_fact("event.tags.0", c) is MISSING
    assert compute_fact("event.nested.x", c) is MISSING
    assert compute_fact("event.tags", c) == ["a", "b"]
    assert compute_fact("event.", c) is MISSING
    assert compute_fact("event.customer..id", c) is MISSING


# ================================================================ built-ins

def test_builtins_transfer():
    cur = transfer(5, "23:20:00", amount=15000, first_seen="2026-11-30")
    cur["geo"] = "Rajshahi"
    c = ctx_for(cur, balance=80000, fraud={"X-771"})
    assert compute_fact("account.balance", c) == 80000
    assert compute_fact("txn.hour", c) == 23
    assert compute_fact("txn.geo_is_home", c) is True
    assert compute_fact("txn.amount_pct_of_monthly_avg", c) == 50
    assert compute_fact("counterparty.is_new", c) is False
    assert compute_fact("counterparty.first_seen_days", c) == 10
    assert compute_fact("counterparty.confirmed_fraud", c) is True
    assert compute_fact("counterparty.mins_since_beneficiary_add", c) is MISSING


def test_builtins_not_applicable():
    login = ev(1, "LOGIN", "23:00:00", device_id="D-1", geo="Rajshahi", success=True)
    c = ctx_for(login, balance=500)
    for name in keywords.BUILTINS:
        assert compute_fact(name, c) is MISSING, name
    card = ev(2, "CARD_TXN", "01:05:00", account_id="A-113", amount=7, card_id="K-1",
              merchant={"id": "M", "category": "GROCERY", "country": "BD"}, entry_mode="POS")
    c = ctx_for(card, balance=100)
    assert compute_fact("txn.hour", c) == 1
    assert compute_fact("txn.geo_is_home", c) is MISSING
    assert compute_fact("counterparty.is_new", c) is MISSING
    assert compute_fact("txn.amount_pct_of_monthly_avg", c) == 0


def test_amount_pct_zero_avg_and_floor():
    cur = transfer(1, "23:00:00", amount=333)
    cur["customer"] = dict(CUST, avg_monthly_out=0)
    assert compute_fact("txn.amount_pct_of_monthly_avg", ctx_for(cur)) == 33300
    cur["customer"] = dict(CUST, avg_monthly_out=1000)
    assert compute_fact("txn.amount_pct_of_monthly_avg", ctx_for(cur)) == 33


def test_first_seen_days_dhaka_calendar():
    cur = transfer(1, "00:10:00", first_seen="2026-12-09")
    assert compute_fact("counterparty.first_seen_days", ctx_for(cur)) == 1
    cur = transfer(1, "00:10:00", first_seen=None)
    assert compute_fact("counterparty.first_seen_days", ctx_for(cur)) is MISSING
    assert compute_fact("counterparty.is_new", ctx_for(cur)) is True


def test_mins_since_beneficiary_add():
    add1 = ev(1, "BENEFICIARY_ADD", "22:00:00", beneficiary={"account_id": "X-771", "bank": "B", "name": "N"})
    add_other = ev(2, "BENEFICIARY_ADD", "22:50:00", beneficiary={"account_id": "X-999", "bank": "B", "name": "N"})
    add2 = ev(3, "BENEFICIARY_ADD", "22:30:30", beneficiary={"account_id": "X-771", "bank": "B", "name": "N"})
    other_cust = ev(4, "BENEFICIARY_ADD", "22:55:00", beneficiary={"account_id": "X-771", "bank": "B", "name": "N"})
    other_cust["customer"] = dict(CUST, id="C-999")
    cur = transfer(5, "23:00:00")
    assert compute_fact("counterparty.mins_since_beneficiary_add",
                        ctx_for(cur, [add1, add_other, add2, other_cust])) == 29


# ================================================================ features

def test_all_features_have_specs():
    assert set(FEATURE_SPECS) == set(keywords.FEATURES)


def test_window_boundary_inclusive():
    cur = transfer(3, "23:30:00")
    exactly = transfer(1, "23:20:00")      # exactly 10 min before -> counts
    too_old = transfer(2, "23:19:59")      # 10 min + 1 s -> does not count
    assert compute_fact("f.out_count_10m", ctx_for(cur, [exactly])) == 1
    assert compute_fact("f.out_count_10m", ctx_for(cur, [too_old])) == 0
    same_time = transfer(2, "23:30:00")
    assert compute_fact("f.out_count_10m", ctx_for(cur, [same_time])) == 1


def test_missing_key_vs_empty_history():
    cur = transfer(1, "23:00:00")
    assert compute_fact("f.out_count_10m", ctx_for(cur)) == 0
    assert compute_fact("f.out_sum_30m", ctx_for(cur)) == 0
    assert compute_fact("f.tr_max_60m", ctx_for(cur)) is MISSING
    assert compute_fact("f.mins_since_out", ctx_for(cur)) is MISSING
    assert compute_fact("f.card_count_10m", ctx_for(cur)) is MISSING   # transfer has no card_id
    login = ev(2, "LOGIN", "23:00:00", device_id="D-1", success=True)
    assert compute_fact("f.out_count_10m", ctx_for(login)) is MISSING  # login has no account_id
    del login["customer"]
    assert compute_fact("f.failed_logins_20m", ctx_for(login)) is MISSING


def test_past_event_without_key_never_counts():
    cur = ev(3, "LOGIN", "23:00:00", device_id="D-1", success=True)
    no_dev = ev(1, "LOGIN", "22:50:00", success=False)
    other_dev = ev(2, "LOGIN", "22:55:00", device_id="D-2", success=False)
    assert compute_fact("f.dev_fail_30m", ctx_for(cur, [no_dev, other_dev])) == 0
    assert compute_fact("f.failed_logins_20m", ctx_for(cur, [no_dev, other_dev])) == 2


def test_current_event_inclusion():
    p1 = transfer(1, "22:50:00", amount=100, account="A-1", payee="X-9")
    p2 = transfer(2, "22:55:00", amount=200, account="A-2", payee="X-9")
    p3 = transfer(3, "22:58:00", amount=300, account="A-1", payee="X-9")
    cur = transfer(4, "23:00:00", amount=400, account="A-3", payee="X-9")
    c = ctx_for(cur, [p1, p2, p3])
    assert compute_fact("f.cp_senders_30m", c) == 3
    assert compute_fact("f.senders_15m", c) == 3
    assert compute_fact("f.senders_to_cp_60m", c) == 3
    assert compute_fact("f.payers_60m", c) == 2            # current not counted
    cur_a1 = transfer(4, "23:00:00", amount=400, account="A-1", payee="X-9")
    c = ctx_for(cur_a1, [p1, p2, p3])
    assert compute_fact("f.cp_senders_30m", c) == 2
    assert compute_fact("f.out_sum_30m_inc", c) == 800     # 100 + 300 + 400
    assert compute_fact("f.out_sum_30m", c) == 400
    assert compute_fact("f.out_count_10m", c) == 2
    assert compute_fact("f.tr_max_60m", c) == 300


def test_card_features():
    def card(seq, at, amount, card_id="K-1"):
        return ev(seq, "CARD_TXN", at, account_id="A-113", amount=amount, card_id=card_id,
                  merchant={"id": "M", "category": "G", "country": "BD"}, entry_mode="ONLINE")
    h = [card(1, "21:30:00", 9000), card(2, "22:52:00", 50), card(3, "22:58:00", 100), card(4, "22:59:00", 101),
         card(5, "22:59:30", 5, card_id="K-2")]
    cur = card(6, "23:00:00", 20000)
    c = ctx_for(cur, h)
    assert compute_fact("f.card_max_120m", c) == 20000     # current counts
    assert compute_fact("f.card_max_30m", c) == 101
    assert compute_fact("f.card_count_10m", c) == 3
    assert compute_fact("f.card_cnt_5m", c) == 2
    assert compute_fact("f.small_card_10m", c) == 2
    assert compute_fact("f.card_30m", c) == 3
    assert compute_fact("f.card_txn_15m", c) == 3
    assert compute_fact("f.mins_since_out", c) == 0
    # card_max_120m: current not a card payment -> nothing qualifies when history empty
    cur2 = transfer(7, "23:00:00")
    cur2["card_id"] = "K-9"
    assert compute_fact("f.card_max_120m", ctx_for(cur2)) is MISSING


def test_mfs_features():
    def cash(seq, at, amount, agent, account="A-113", cust="C-113"):
        e = ev(seq, "MFS_CASHOUT", at, account_id=account, amount=amount, agent_id=agent, geo="Dhaka")
        e["customer"] = dict(CUST, id=cust)
        return e
    h = [cash(1, "22:00:00", 1000, "AG-1"), cash(2, "22:40:00", 3000, "AG-2"), cash(3, "22:55:00", 2000, "AG-2"),
         cash(4, "22:56:00", 9999, "AG-3", account="A-2", cust="C-2")]
    cur = cash(5, "23:00:00", 500, "AG-4")
    c = ctx_for(cur, h)
    assert compute_fact("f.agents_90m", c) == 3           # AG-1, AG-2 (twice), AG-4 (current)
    assert compute_fact("f.cash_count_60m", c) == 3        # 22:00 is exactly 60 min before: counts
    assert compute_fact("f.cash_max_45m", c) == 3000
    assert compute_fact("f.cashouts_10m", c) == 1
    assert compute_fact("f.last_out_memo", c) is MISSING  # latest has no memo


def test_agents_distinct_types():
    def cash(seq, at, agent):
        return ev(seq, "MFS_CASHOUT", at, account_id="A-113", amount=10, agent_id=agent)
    h = [cash(1, "22:50:00", 1), cash(2, "22:51:00", "1"), cash(3, "22:52:00", True), cash(4, "22:53:00", 1)]
    cur = cash(5, "23:00:00", "1")
    assert compute_fact("f.agents_90m", ctx_for(cur, h)) == 3


def test_device_and_customer_features():
    t1 = transfer(1, "22:10:00", amount=12000)
    t1["device_id"] = "D-1"
    t2 = transfer(2, "22:20:00", amount=9999)
    t2["device_id"] = "D-1"
    l1 = ev(3, "LOGIN", "22:30:00", device_id="D-1", success=False)
    l2 = ev(4, "LOGIN", "22:40:00", device_id="D-2", success=True)
    l3 = ev(5, "LOGIN", "22:45:00", device_id="D-1", success=True)
    l3["customer"] = dict(CUST, id="C-200")
    cur = transfer(6, "23:00:00")
    cur["device_id"] = "D-1"
    c = ctx_for(cur, [t1, t2, l1, l2, l3])
    assert compute_fact("f.dev_big_60m", c) == 1
    assert compute_fact("f.dev_fail_30m", c) == 1
    assert compute_fact("f.dev_people_60m", c) == 2       # C-113, C-200
    assert compute_fact("f.devices_60m", c) == 2          # D-1, D-2 for C-113 logins
    assert compute_fact("f.cust_amt_60m", c) == 21999     # logins have no amount -> skipped
    assert compute_fact("f.mins_since_login", c) == 20
    assert compute_fact("f.mins_since_fail", c) == 30
    assert compute_fact("f.failed_25m", c) == 0
    assert compute_fact("f.failed_logins_30m", c) == 1


def test_latest_and_since_features():
    t1 = transfer(1, "22:10:00", memo="first")
    t2 = transfer(2, "22:20:00")                          # no memo
    m1 = ev(3, "MFS_CASHOUT", "22:30:00", account_id="A-113", amount=10, agent_id="AG", memo="cash memo")
    r1 = ev(4, "PASSWORD_RESET", "22:31:00", device_id="D-1", method="SMS_OTP")
    r2 = ev(5, "PASSWORD_RESET", "22:35:30", device_id="D-1", method="CALL_CENTER")
    d1 = ev(6, "DEVICE_CHANGE", "22:40:00", old_device_id="D-1", new_device_id="D-9")
    cur = transfer(7, "23:00:00")
    c = ctx_for(cur, [t1, t2, m1, r1, r2, d1])
    assert compute_fact("f.last_memo", c) is MISSING      # latest transfer has no memo
    assert compute_fact("f.last_out_memo", c) == "cash memo"
    assert compute_fact("f.last_reset_method", c) == "CALL_CENTER"
    assert compute_fact("f.mins_since_reset", c) == 24    # 24.5 min rounded down
    assert compute_fact("f.mins_since_device_change", c) == 20
    assert compute_fact("f.new_device", c) == "D-9"
    assert compute_fact("f.mins_since_sim_swap", c) is MISSING


def test_out_new_sum_and_windows():
    a = transfer(1, "21:40:00", amount=1000)                          # 80 min before
    b = transfer(2, "22:30:00", amount=2000, first_seen="2025-01-01")  # known payee
    c_ = transfer(3, "22:45:00", amount=4000)
    bill = ev(4, "BILL_PAY", "22:50:00", account_id="A-113", amount=500, biller_category="GAS")
    cur = transfer(5, "23:00:00", amount=7)
    c = ctx_for(cur, [a, b, c_, bill])
    assert compute_fact("f.out_new_sum_90m", c) == 5000
    assert compute_fact("f.out_sum_90m", c) == 7500
    assert compute_fact("f.out_sum_60m", c) == 6500
    assert compute_fact("f.out_sum_15m", c) == 4500
    assert compute_fact("f.out_cnt_60m", c) == 3
    assert compute_fact("f.bills_20m", c) == 1
    assert compute_fact("f.out_count_30m", c) == 3


def test_bool_amount_never_summed():
    bad = transfer(1, "22:59:00", amount=True)
    cur = transfer(2, "23:00:00", amount=10)
    c = ctx_for(cur, [bad])
    assert compute_fact("f.out_sum_30m", c) == 0
    assert compute_fact("f.tr_max_60m", c) is MISSING
    assert compute_fact("f.out_count_10m", c) == 1


# ================================================================ evaluation

ALWAYS = {"all": []}
NEVER = {"any": []}


def test_priority_order_stop_and_default():
    cur = transfer(1, "23:00:00")
    rs = ruleset(rule("B", ALWAYS, decision="HOLD", priority=5),
                 rule("A", ALWAYS, decision="APPROVE", reason="NONE", priority=5, stop=True),
                 rule("C", ALWAYS, decision="DECLINE", priority=1, enabled=False),
                 rule("D", ALWAYS, decision="DECLINE", priority=9))
    res = evaluate(rs, ctx_for(cur))
    assert res.matched_rules == ["A"]                       # A < B by code point; A stops
    assert res.decision == "APPROVE" and res.reason_codes == ["NONE"]

    rs = ruleset(rule("X", NEVER, stop=True, priority=1), rule("Y", NEVER, priority=2),
                 default=("HOLD", "MULE_ACTIVITY"))
    res = evaluate(rs, ctx_for(cur))
    assert res.matched_rules == [] and res.decision == "HOLD" and res.reason_codes == ["MULE_ACTIVITY"]
    assert res.freeze is False

    res = evaluate(ruleset(), ctx_for(cur))
    assert (res.decision, res.reason_codes, res.matched_rules, res.facts) == ("APPROVE", ["NONE"], [], {})


def test_combine_policy_and_freeze():
    cur = transfer(1, "23:00:00")
    rs = ruleset(rule("R1", ALWAYS, decision="HOLD", reason="MULE_ACTIVITY", priority=1),
                 rule("R2", ALWAYS, decision="DECLINE", reason="ACCOUNT_TAKEOVER", freeze=True, priority=2),
                 rule("R3", ALWAYS, decision="APPROVE", reason="NONE", priority=3),
                 rule("R4", ALWAYS, decision="HOLD", reason="MULE_ACTIVITY", priority=4))
    res = evaluate(rs, ctx_for(cur))
    assert res.decision == "DECLINE"
    assert res.reason_codes == ["MULE_ACTIVITY", "ACCOUNT_TAKEOVER"]
    assert res.matched_rules == ["R1", "R2", "R3", "R4"]
    assert res.freeze is True
    assert combine([rule("a", ALWAYS, decision="APPROVE", reason="NONE")], rs) == ("APPROVE", ["NONE"])
    # freeze on a HOLD rule does not count
    res = evaluate(ruleset(rule("H", ALWAYS, decision="HOLD", freeze=True)), ctx_for(cur))
    assert res.freeze is False


def test_facts_read_order_and_stopped_rules():
    cur = transfer(1, "23:00:00", amount=100)
    rs = ruleset(
        rule("R1", {"all": [leaf("event.amount", "gt", 0), {"not": leaf("txn.hour", "eq", 3)}]}, stop=True, priority=1),
        rule("R2", {"any": [leaf("f.out_count_10m", "gte", 1), leaf("txn.hour", "eq", 23),
                            leaf("risk.score", "gt", 1), leaf("f.tr_max_60m", "gt", 1)]}, priority=2),
        rule("R3", leaf("f.mins_since_out", "is_missing"), priority=3, enabled=False),
    )
    assert facts_read(rs) == ["txn.hour", "f.out_count_10m", "f.tr_max_60m"]
    res = evaluate(rs, ctx_for(cur))
    assert res.matched_rules == ["R1"]
    assert res.facts == {"txn.hour": 23, "f.out_count_10m": 0, "f.tr_max_60m": None}


def test_never_raises_on_garbage():
    cur = transfer(1, "23:00:00")
    c = ctx_for(cur)
    for cond in (None, 5, {}, {"all": "x"}, {"any": None}, {"not": None}, {"fact": None, "op": "eq"},
                 {"fact": 3, "op": "is_missing"}):
        assert eval_condition(cond, c, {}) in (True, False)
