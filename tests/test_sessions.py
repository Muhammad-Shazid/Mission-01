"""Tests for app/sessions.py and app/ledger.py with a fake compiler and a fake rule engine."""
from __future__ import annotations

import asyncio
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.models import CompilationFailed, CompiledRule, Ruleset
from app.sessions import SessionManager

NIGHT0 = Path(__file__).resolve().parents[2] / "Night_Watch_Night_0.json"
ACK = {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}


# ----------------------------------------------------------------------------- fakes
class FakeCompiler:
    """Rules in tests carry fake 'decision'/'reason'/'freeze' keys; text 'FAIL' fails."""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls = 0

    async def __call__(self, rules_json: dict, deadline: float) -> Ruleset:
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        rules = []
        for r in rules_json.get("rules", []):
            if r.get("text") == "FAIL":
                raise CompilationFailed("cannot compile")
            rules.append(CompiledRule(
                id=r["id"], priority=r["priority"], enabled=r.get("enabled", True), when={},
                decision=r.get("decision", "APPROVE"), reason=r.get("reason", "NONE"),
                freeze=r.get("freeze", False), stop=True))
        return Ruleset(rules_json["version"], rules_json["default"]["decision"],
                       rules_json["default"]["reason"], Ruleset.sort_rules(rules))


class FakeEngine:
    """First enabled rule decides (only for money-out events); records every context it saw."""

    def __init__(self):
        self.ctxs = []

    def __call__(self, ruleset: Ruleset, ctx):
        self.ctxs.append(ctx)
        for r in ruleset.rules:
            if r.enabled:
                facts = {"f.x": 1, "counterparty.is_new": True}
                return SimpleNamespace(decision=r.decision, reason_codes=[r.reason],
                                       matched_rules=[r.id], freeze=r.freeze, facts=facts)
        return SimpleNamespace(decision=ruleset.default_decision,
                               reason_codes=[ruleset.default_reason],
                               matched_rules=[], freeze=False, facts={})


def make_ctx(**kw):
    return SimpleNamespace(**kw)


def manager(delay: float = 0.0):
    eng = FakeEngine()
    return SessionManager(FakeCompiler(delay), eng, make_ctx), eng


def dl():
    return time.monotonic() + 7.5


def rules(*rs, version="R-1", default=("APPROVE", "NONE")):
    return {"version": version, "default": {"decision": default[0], "reason": default[1]},
            "rules": [dict(id=r[0], priority=i + 1, enabled=True, text=r[4] if len(r) > 4 else "t",
                           decision=r[1], reason=r[2], freeze=r[3]) for i, r in enumerate(rs)]}


def start(sid, accounts=None, rs=None, cap=5, gap_ms=100):
    accounts = accounts or [("A-1", "C-1", 1000)]
    return {"session_id": sid, "seq": 1, "type": "SESSION_START",
            "ts": "2026-12-10T22:30:00+06:00", "received_at": "2026-12-10T22:30:00+06:00",
            "config": {"night_start": "2026-12-10T22:30:00+06:00",
                       "night_end": "2026-12-11T04:00:00+06:00",
                       "hold_capacity_per_hour": cap, "gap_timeout_ms": gap_ms,
                       "accounts": [{"account_id": a, "customer_id": c, "balance": b}
                                    for a, c, b in accounts],
                       "rules": rs if rs is not None else rules()}}


def ev(sid, seq, typ, minute=0, hour=None, **fields):
    """ts = 22:30 + minute (default) or hour:minute on the clock (hour 24 = next day 00)."""
    from datetime import datetime, timedelta
    if hour is None:
        t = datetime(2026, 12, 10, 22, 30) + timedelta(minutes=minute)
    else:
        t = datetime(2026, 12, 10) + timedelta(hours=hour, minutes=minute)
    ts = t.strftime("%Y-%m-%dT%H:%M:%S+06:00")
    e = {"session_id": sid, "seq": seq, "type": typ, "ts": ts, "received_at": ts}
    e.update(fields)
    return e


def transfer(sid, seq, amount, account="A-1", payee="X-9", rail="NPSB", **kw):
    return ev(sid, seq, "TRANSFER", account_id=account, amount=amount, rail=rail,
              device_id="D-1", geo="Dhaka",
              counterparty={"account_id": payee, "bank": "B", "name": "N", "first_seen": None},
              **kw)


def money(sid, seq, typ, amount, account="A-1", **kw):
    return ev(sid, seq, typ, account_id=account, amount=amount, **kw)


def verdict(sid, seq, ref, v, **kw):
    return ev(sid, seq, "ANALYST_VERDICT", ref_seq=ref, verdict=v, **kw)


def bal(mgr, sid, acct="A-1"):
    return mgr.sessions[sid].ledger.balance(acct)


# ----------------------------------------------------------------------------- Night 0
async def test_night0_flow():
    data = json.loads(NIGHT0.read_text(encoding="utf-8"))
    deliveries = {d["event"]["seq"]: d for d in data["deliveries"]}

    class Night0Engine(FakeEngine):
        def __call__(self, ruleset, ctx):
            self.ctxs.append(ctx)
            assert ruleset.version == "R-2"
            return SimpleNamespace(decision="HOLD", reason_codes=["ACCOUNT_TAKEOVER"],
                                   matched_rules=["R-ATO-03"], freeze=False,
                                   facts={"f.mins_since_sim_swap": 15, "counterparty.is_new": True,
                                          "f.out_count_10m": 0, "f.failed_logins_45m": 2})

    eng = Night0Engine()
    mgr = SessionManager(FakeCompiler(), eng, make_ctx)
    got = {}
    for seq in (1, 2):
        got[seq] = await mgr.handle(copy.deepcopy(deliveries[seq]["event"]), dl())
    r4, r3 = await asyncio.gather(mgr.handle(copy.deepcopy(deliveries[4]["event"]), dl()),
                                  mgr.handle(copy.deepcopy(deliveries[3]["event"]), dl()))
    got[3], got[4] = r3, r4
    for seq in (5, 6, 7):
        got[seq] = await mgr.handle(copy.deepcopy(deliveries[seq]["event"]), dl())
    for seq, d in deliveries.items():
        assert got[seq].status == d["status"], seq
        exp = dict(d["body"])
        body = dict(got[seq].body)
        if seq == 6:
            assert body.pop("explanation") == exp.pop("explanation")
        assert body == exp, seq
    sid = deliveries[1]["event"]["session_id"]
    assert bal(mgr, sid, "A-113") == 65000
    ctx = eng.ctxs[0]
    assert [h.seq for h in ctx.history] == [1, 2, 3, 4, 5]  # earlier events only
    assert ctx.available_balance == 80000
    assert ctx.confirmed_fraud_payees == set()


# ----------------------------------------------------------------------------- idempotency
async def test_duplicate_returns_stored_result_even_after_rules_change():
    mgr, _ = manager()
    await mgr.handle(start("S1", rs=rules(("R-H", "HOLD", "ACCOUNT_TAKEOVER", False))), dl())
    first = await mgr.handle(transfer("S1", 2, 100), dl())
    assert first.body["decision"] == "HOLD"
    upd = ev("S1", 3, "RULES_UPDATE", minute=5,
             rules=rules(("R-D", "DECLINE", "MULE_ACTIVITY", True), version="R-2"))
    assert (await mgr.handle(upd, dl())).body == ACK
    again = await mgr.handle(transfer("S1", 2, 100), dl())
    assert again.status == 200 and again.body == first.body
    # different received_at is still the same payload
    dup = transfer("S1", 2, 100)
    dup["received_at"] = "2026-12-10T23:59:59+06:00"
    assert (await mgr.handle(dup, dl())).body == first.body
    assert bal(mgr, "S1") == 900  # nothing applied twice
    # duplicate SESSION_START gets its ACK again
    assert (await mgr.handle(start("S1", rs=rules(("R-H", "HOLD", "ACCOUNT_TAKEOVER", False))),
                             dl())).body == ACK


async def test_payload_mismatch_stored_and_pending():
    mgr, _ = manager()
    await mgr.handle(start("S1"), dl())
    await mgr.handle(transfer("S1", 2, 100), dl())
    r = await mgr.handle(transfer("S1", 2, 101), dl())
    assert (r.status, r.body) == (409, {"error": "PAYLOAD_MISMATCH"})
    # strict types: True vs 1
    a = ev("S1", 3, "LOGIN", minute=1, device_id="D", geo="G", success=True)
    await mgr.handle(a, dl())
    b = dict(a, success=1)
    assert (await mgr.handle(b, dl())).status == 409
    # pending (buffered behind a gap)
    t5 = asyncio.create_task(mgr.handle(ev("S1", 5, "LOGIN", minute=3, success=True), dl()))
    await asyncio.sleep(0.01)
    r = await mgr.handle(ev("S1", 5, "LOGIN", minute=3, success=False), dl())
    assert (r.status, r.body) == (409, {"error": "PAYLOAD_MISMATCH"})
    # same payload while pending awaits the same answer
    t5b = asyncio.create_task(mgr.handle(ev("S1", 5, "LOGIN", minute=3, success=True), dl()))
    await mgr.handle(ev("S1", 4, "LOGIN", minute=2, success=True), dl())
    assert (await t5).body == ACK and (await t5b).body == ACK


async def test_concurrent_duplicates_during_compilation():
    mgr, _ = manager(delay=0.05)
    s = start("S1")
    results = await asyncio.gather(*(mgr.handle(copy.deepcopy(s), dl()) for _ in range(5)))
    assert all(r.status == 200 and r.body == ACK for r in results)
    assert mgr.compiler.calls == 1


# ----------------------------------------------------------------------------- gaps
async def test_given_up_seq_is_stale_later():
    mgr, _ = manager()
    await mgr.handle(start("S1", gap_ms=100), dl())
    t0 = time.monotonic()
    r3 = await mgr.handle(ev("S1", 3, "LOGIN", minute=2, success=True), dl())
    waited = time.monotonic() - t0
    assert r3.body == ACK and 0.09 <= waited < 1.0
    r2 = await mgr.handle(ev("S1", 2, "LOGIN", minute=1, success=True), dl())
    assert (r2.status, r2.body) == (409, {"error": "STALE_SEQ"})
    assert [h.seq for h in mgr.sessions["S1"].history] == [1, 3]
    # verdict on a given-up seq: no effect, still ACK
    assert (await mgr.handle(verdict("S1", 4, 2, "FRAUD", minute=3), dl())).body == ACK


async def test_missing_seq_within_wait_closes_gap():
    mgr, eng = manager()
    await mgr.handle(start("S1", gap_ms=300), dl())
    t3 = asyncio.create_task(mgr.handle(transfer("S1", 3, 50, minute=2), dl()))
    await asyncio.sleep(0.03)
    t0 = time.monotonic()
    r2 = await mgr.handle(ev("S1", 2, "SIM_SWAP", minute=1), dl())
    r3 = await t3
    assert time.monotonic() - t0 < 0.1
    assert r2.body == ACK and r3.body["decision"] == "APPROVE"
    assert [h.seq for h in eng.ctxs[0].history] == [1, 2]


async def test_second_gap_gets_its_own_timer():
    mgr, _ = manager()
    await mgr.handle(start("S1", gap_ms=100), dl())
    t3 = asyncio.create_task(mgr.handle(ev("S1", 3, "LOGIN", minute=2, success=True), dl()))
    t5 = asyncio.create_task(mgr.handle(ev("S1", 5, "LOGIN", minute=4, success=True), dl()))
    await asyncio.sleep(0.02)
    await mgr.handle(ev("S1", 2, "LOGIN", minute=1, success=True), dl())
    assert (await t3).body == ACK
    assert (await t5).body == ACK  # seq 4 given up after its own timer
    assert (await mgr.handle(ev("S1", 4, "LOGIN", minute=3, success=True), dl())).status == 409
    assert mgr.sessions["S1"].next_seq == 6


# ----------------------------------------------------------------------------- 422
async def test_failed_session_start_uses_default():
    mgr, _ = manager()
    s = start("S1", rs=rules(("R-1", "DECLINE", "MULE_ACTIVITY", True, "FAIL"),
                             default=("HOLD", "NONE")))
    r = await mgr.handle(s, dl())
    assert (r.status, r.body) == (422, {"error": "COMPILATION_FAILED"})
    assert (await mgr.handle(copy.deepcopy(s), dl())).status == 422  # duplicate replays 422
    t = await mgr.handle(transfer("S1", 2, 100), dl())  # 422 took seq 1's turn
    assert t.body["decision"] == "HOLD" and t.body["reason_codes"] == ["NONE"]
    assert t.body["matched_rules"] == [] and t.body["balance_after"] == 900


async def test_failed_update_keeps_previous_ruleset():
    mgr, _ = manager()
    await mgr.handle(start("S1", rs=rules(("R-H", "HOLD", "ACCOUNT_TAKEOVER", False))), dl())
    upd = ev("S1", 2, "RULES_UPDATE", minute=1,
             rules=rules(("R-X", "DECLINE", "MULE_ACTIVITY", False, "FAIL"), version="R-2"))
    assert (await mgr.handle(upd, dl())).status == 422
    assert (await mgr.handle(copy.deepcopy(upd), dl())).status == 422
    t = await mgr.handle(transfer("S1", 3, 100, minute=2), dl())
    assert t.body["decision"] == "HOLD" and t.body["matched_rules"] == ["R-H"]


async def test_compiler_timeout_is_422():
    async def slow(rules_json, deadline):
        await asyncio.sleep(5)

    mgr = SessionManager(slow, FakeEngine(), make_ctx)
    r = await mgr.handle(start("S1"), time.monotonic() + 0.1)
    assert r.status == 422


# ----------------------------------------------------------------------------- 400
async def test_unknown_session_and_account_do_not_take_seq():
    mgr, _ = manager()
    r = await mgr.handle(ev("NOPE", 2, "LOGIN", success=True), dl())
    assert (r.status, r.body) == (400, {"error": "UNKNOWN_SESSION"})
    await mgr.handle(start("S1", accounts=[("A-1", "C-1", 1000), ("A-2", "C-2", 0)]), dl())
    r = await mgr.handle(transfer("S1", 2, 10, account="A-404"), dl())
    assert (r.status, r.body) == (400, {"error": "UNKNOWN_ACCOUNT"})
    r = await mgr.handle(transfer("S1", 2, 10, rail="INTERNAL", payee="A-404"), dl())
    assert (r.status, r.body) == (400, {"error": "UNKNOWN_ACCOUNT"})
    r = await mgr.handle(transfer("S1", 2, 10, rail="INTERNAL", payee="A-2"), dl())
    assert r.status == 200 and r.body["decision"] == "APPROVE"
    assert bal(mgr, "S1", "A-2") == 10 and bal(mgr, "S1") == 990


# ----------------------------------------------------------------------------- ledger
async def test_thirty_concurrent_transfers_one_funded():
    mgr, _ = manager()
    await mgr.handle(start("S1", accounts=[("A-1", "C-1", 500)]), dl())
    rs = await asyncio.gather(*(mgr.handle(transfer("S1", q, 500, minute=q), dl())
                                for q in range(31, 1, -1)))
    decisions = [r.body["decision"] for r in rs]
    assert decisions.count("APPROVE") == 1
    declined = [r.body for r in rs if r.body["decision"] == "DECLINE"]
    assert len(declined) == 29
    assert all(b["reason_codes"] == ["INSUFFICIENT_FUNDS"] and b["balance_after"] == 0
               and b["matched_rules"] == [] and b["actions"] == [] for b in declined)
    approved = [r.body for r in rs if r.body["decision"] == "APPROVE"][0]
    assert approved["balance_after"] == 0
    assert rs[-1].body["decision"] == "APPROVE"  # seq 2 got the money


async def test_freeze_declines_out_but_credits_in():
    mgr, _ = manager()
    await mgr.handle(start("S1", rs=rules(("R-F", "DECLINE", "ACCOUNT_TAKEOVER", True))), dl())
    r = await mgr.handle(transfer("S1", 2, 100), dl())
    assert r.body["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
    assert r.body["balance_after"] == 1000
    r = await mgr.handle(money("S1", 3, "SALARY_CREDIT", 300, minute=1, source="Co"), dl())
    assert r.body == {"decision": "APPROVE", "reason_codes": ["NONE"], "matched_rules": [],
                      "actions": [], "balance_after": 1300, "facts": {},
                      "explanation": r.body["explanation"]}
    r = await mgr.handle(money("S1", 4, "BILL_PAY", 10, minute=2, biller_category="GAS"), dl())
    assert r.body["decision"] == "DECLINE" and r.body["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert r.body["actions"] == [] and r.body["balance_after"] == 1300


async def test_hold_capacity_per_hour():
    mgr, _ = manager()
    await mgr.handle(start("S1", cap=2, rs=rules(("R-H", "HOLD", "MULE_ACTIVITY", False))), dl())
    out = []
    for q, (h, m) in enumerate([(23, 1), (23, 5), (23, 59), (0, 0), (0, 10), (0, 20)], start=2):
        out.append((await mgr.handle(transfer("S1", q, 10, hour=h if h else 24, minute=m), dl())).body)
    assert [b["decision"] for b in out] == ["HOLD", "HOLD", "APPROVE", "HOLD", "HOLD", "APPROVE"]
    assert out[2]["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
    assert out[2]["matched_rules"] == ["R-H"]
    assert bal(mgr, "S1") == 1000 - 60
    # releasing a hold does not give capacity back
    await mgr.handle(verdict("S1", 8, 5, "FRAUD", hour=24, minute=30), dl())
    r = await mgr.handle(transfer("S1", 9, 10, hour=24, minute=40), dl())
    assert r.body["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]


async def test_verdicts_release_capture_internal_and_confirmed_fraud():
    mgr, eng = manager()
    await mgr.handle(start("S1", accounts=[("A-1", "C-1", 1000), ("A-2", "C-2", 0)],
                           rs=rules(("R-H", "HOLD", "ACCOUNT_TAKEOVER", False))), dl())
    await mgr.handle(transfer("S1", 2, 100, payee="X-1"), dl())                 # hold
    await mgr.handle(transfer("S1", 3, 200, rail="INTERNAL", payee="A-2", minute=1), dl())  # hold
    await mgr.handle(transfer("S1", 4, 300, payee="X-3", minute=2), dl())       # hold
    assert bal(mgr, "S1") == 400
    assert (await mgr.handle(verdict("S1", 5, 2, "FRAUD", minute=3), dl())).body == ACK
    assert bal(mgr, "S1") == 500
    await mgr.handle(verdict("S1", 6, 3, "LEGIT", minute=4), dl())
    assert bal(mgr, "S1") == 500 and bal(mgr, "S1", "A-2") == 200
    await mgr.handle(verdict("S1", 7, 3, "LEGIT", minute=5), dl())   # repeated: nothing
    await mgr.handle(verdict("S1", 8, 3, "FRAUD", minute=6), dl())   # already resolved
    assert bal(mgr, "S1") == 500 and bal(mgr, "S1", "A-2") == 200
    await mgr.handle(verdict("S1", 9, 1, "FRAUD", minute=7), dl())   # not money
    await mgr.handle(verdict("S1", 10, 99, "FRAUD", minute=8), dl())  # future
    assert bal(mgr, "S1") == 500
    assert mgr.sessions["S1"].confirmed_fraud_payees == {"X-1", "A-2"}
    await mgr.handle(transfer("S1", 11, 1, payee="X-1", minute=9), dl())
    assert eng.ctxs[-1].confirmed_fraud_payees == {"X-1", "A-2"}
    assert eng.ctxs[-1].available_balance == 500


async def test_fraud_on_approved_transfer_marks_payee():
    mgr, _ = manager()
    await mgr.handle(start("S1"), dl())
    await mgr.handle(transfer("S1", 2, 100, payee="X-7"), dl())
    await mgr.handle(verdict("S1", 3, 2, "FRAUD", minute=1), dl())
    assert bal(mgr, "S1") == 900
    assert mgr.sessions["S1"].confirmed_fraud_payees == {"X-7"}


# ----------------------------------------------------------------------------- isolation
async def test_sessions_isolated_and_gap_does_not_block_others():
    mgr, _ = manager()
    await mgr.handle(start("S1", gap_ms=400), dl())
    await mgr.handle(start("S2", gap_ms=400), dl())
    blocked = asyncio.create_task(mgr.handle(transfer("S1", 3, 100, minute=2), dl()))
    await asyncio.sleep(0.01)
    t0 = time.monotonic()
    r = await mgr.handle(transfer("S2", 2, 700), dl())
    assert time.monotonic() - t0 < 0.1
    assert r.body["balance_after"] == 300 and bal(mgr, "S1") == 1000
    assert not blocked.done()
    assert (await blocked).body["balance_after"] == 900


async def test_slow_compile_does_not_block_other_sessions():
    mgr, _ = manager(delay=0.3)
    s1 = asyncio.create_task(mgr.handle(start("S1"), dl()))
    await asyncio.sleep(0.01)
    mgr.compiler.delay = 0.0
    t0 = time.monotonic()
    await mgr.handle(start("S2"), dl())
    assert (await mgr.handle(transfer("S2", 2, 1), dl())).status == 200
    assert time.monotonic() - t0 < 0.15
    assert (await s1).body == ACK


async def test_explanation_format():
    mgr, _ = manager()
    await mgr.handle(start("S1", rs=rules(("R-H", "HOLD", "ACCOUNT_TAKEOVER", False))), dl())
    r = await mgr.handle(transfer("S1", 2, 100), dl())
    assert r.body["explanation"] == \
        "HOLD by R-H (ACCOUNT_TAKEOVER); facts: f.x=1, counterparty.is_new=true."
    r = await mgr.handle(transfer("S1", 3, 5000, minute=1), dl())
    assert r.body["explanation"] == "DECLINE: INSUFFICIENT_FUNDS (available 900 < amount 5000)."
