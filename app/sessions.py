"""Sessions: ordering, duplicates, gaps, rulesets and the money pipeline for each night.

Plain words: every night (session) has its own state. Events may arrive out of order, so we
keep them in a waiting room until every earlier seq is done, then process them one by one in
seq order. A missing seq is waited for at most gap_timeout_ms; then it is given up. Every
processed answer is stored so a duplicate gets exactly the same answer back.
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from app.ledger import Ledger
from app.models import (
    EMPTY_RULESET_DEFAULT,
    MISSING,
    MONEY_IN_TYPES,
    MONEY_TYPES,
    HistEvent,
    Result,
    Ruleset,
    ack,
    error,
    parse_ts,
)

log = logging.getLogger("night_watch.sessions")


def canonical(event: dict) -> str:
    """The payload used for duplicate checks: the event without received_at, strict JSON types."""
    body = {k: v for k, v in event.items() if k != "received_at"}
    return json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _copy(result: Result) -> Result:
    return Result(result.status, copy.deepcopy(result.body))


def _json_value(value: Any) -> Any:
    return None if value is MISSING else value


def _fmt(value: Any) -> str:
    try:
        return json.dumps(_json_value(value), ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def default_ruleset(rules_json: Any) -> Ruleset:
    """A ruleset with only the default outcome (used when compilation fails at SESSION_START)."""
    version, decision, reason = "", EMPTY_RULESET_DEFAULT[0], EMPTY_RULESET_DEFAULT[1]
    if isinstance(rules_json, dict):
        if isinstance(rules_json.get("version"), str):
            version = rules_json["version"]
        default = rules_json.get("default")
        if isinstance(default, dict):
            if isinstance(default.get("decision"), str):
                decision = default["decision"]
            if isinstance(default.get("reason"), str):
                reason = default["reason"]
    return Ruleset(version=version, default_decision=decision, default_reason=reason, rules=())


@dataclass
class _Pending:
    canon: str
    event: dict
    future: asyncio.Future
    deadline: float


@dataclass
class Session:
    session_id: str
    accounts: set[str]
    ledger: Ledger
    gap_timeout: float  # seconds
    ruleset: Ruleset
    next_seq: int = 1
    results: dict[int, Result] = field(default_factory=dict)
    canons: dict[int, str] = field(default_factory=dict)
    processed: dict[int, dict] = field(default_factory=dict)  # seq -> event
    given_up: set[int] = field(default_factory=set)
    pending: dict[int, _Pending] = field(default_factory=dict)
    history: list[HistEvent] = field(default_factory=list)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    running: bool = False
    runner: asyncio.Task | None = None
    gap_task: asyncio.Task | None = None
    gap_for: int | None = None


def _default_make_ctx(**kwargs):
    from app.facts import FactContext  # lazy: written by another part of the team

    return FactContext(**kwargs)


class SessionManager:
    def __init__(self, compiler: Callable, evaluate: Callable, make_ctx: Callable | None = None):
        self.compiler = compiler
        self.evaluate = evaluate
        self.make_ctx = make_ctx or _default_make_ctx
        self.sessions: dict[str, Session] = {}

    # ------------------------------------------------------------------ entry point
    async def handle(self, event: dict, deadline: float) -> Result:
        sid = event["session_id"]
        seq = event["seq"]
        s = self.sessions.get(sid)
        if s is None:
            if event.get("type") != "SESSION_START":
                return error(400, "UNKNOWN_SESSION")
            s = self._create(event)

        canon = canonical(event)

        # 1. replay store
        if seq in s.results:
            if s.canons.get(seq) == canon:
                return _copy(s.results[seq])
            return error(409, "PAYLOAD_MISMATCH")

        # 2. already waiting in the buffer
        pend = s.pending.get(seq)
        if pend is not None:
            if pend.canon != canon:
                return error(409, "PAYLOAD_MISMATCH")
            return _copy(await asyncio.shield(pend.future))

        # 3. the night already moved past this seq without it
        if seq < s.next_seq:
            return error(409, "STALE_SEQ")

        # 4. account checks (400 stores nothing and does not take the seq)
        if event.get("type") in MONEY_TYPES:
            if event.get("account_id") not in s.accounts:
                return error(400, "UNKNOWN_ACCOUNT")
            if event.get("type") == "TRANSFER" and event.get("rail") == "INTERNAL":
                cp = event.get("counterparty")
                if not isinstance(cp, dict) or cp.get("account_id") not in s.accounts:
                    return error(400, "UNKNOWN_ACCOUNT")

        # 5. buffer it and let the session's processor run
        fut = asyncio.get_running_loop().create_future()
        s.pending[seq] = _Pending(canon, event, fut, deadline)
        self._kick(s)
        return _copy(await asyncio.shield(fut))

    # ------------------------------------------------------------------ session setup
    def _create(self, event: dict) -> Session:
        config = event.get("config") or {}
        balances: dict[str, int] = {}
        for acc in config.get("accounts") or []:
            if isinstance(acc, dict) and "account_id" in acc:
                balances[acc["account_id"]] = acc.get("balance", 0)
        cap = config.get("hold_capacity_per_hour", 0)
        gap_ms = config.get("gap_timeout_ms", 1500)
        if not isinstance(gap_ms, (int, float)) or isinstance(gap_ms, bool) or gap_ms < 0:
            gap_ms = 1500
        s = Session(
            session_id=event["session_id"],
            accounts=set(balances),
            ledger=Ledger(balances, cap if isinstance(cap, int) else 0),
            gap_timeout=gap_ms / 1000.0,
            ruleset=default_ruleset(config.get("rules")),
        )
        self.sessions[s.session_id] = s
        return s

    # ------------------------------------------------------------------ processor
    def _kick(self, s: Session) -> None:
        if s.running:
            return  # the running processor picks up new events by itself
        s.running = True
        s.runner = asyncio.get_running_loop().create_task(self._run(s))

    async def _run(self, s: Session) -> None:
        try:
            while s.next_seq in s.pending:
                seq = s.next_seq
                pend = s.pending[seq]
                try:
                    result = await self._process(s, seq, pend)
                except Exception:  # never stall the night or leave waiters hanging
                    log.exception("processing failed for %s seq %s", s.session_id, seq)
                    result = self._safe_fallback(s, pend.event)
                self._commit(s, seq, pend, result)
        finally:
            s.running = False
            self._check_gap(s)

    def _commit(self, s: Session, seq: int, pend: _Pending, result: Result) -> None:
        event = pend.event
        s.results[seq] = result
        s.canons[seq] = pend.canon
        s.processed[seq] = event
        ts = parse_ts(event.get("ts"))
        if ts is not None:
            s.history.append(HistEvent(seq=seq, type=event.get("type"), ts=ts, event=event))
        s.next_seq = seq + 1
        s.pending.pop(seq, None)
        if not pend.future.done():
            pend.future.set_result(result)

    def _safe_fallback(self, s: Session, event: dict) -> Result:
        typ = event.get("type")
        if typ in MONEY_TYPES:
            acct = event.get("account_id")
            return Result(200, {
                "decision": "APPROVE" if typ in MONEY_IN_TYPES else s.ruleset.default_decision,
                "reason_codes": ["NONE"] if typ in MONEY_IN_TYPES else [s.ruleset.default_reason],
                "matched_rules": [],
                "actions": [],
                "balance_after": s.ledger.balance(acct),
                "facts": {},
                "explanation": "Internal error; default outcome used.",
            })
        return ack()

    # ------------------------------------------------------------------ gap timer (D5)
    def _check_gap(self, s: Session) -> None:
        if s.running or not s.pending or s.next_seq in s.pending:
            return
        if s.gap_for == s.next_seq and s.gap_task is not None and not s.gap_task.done():
            return  # this gap already has its timer
        if s.gap_task is not None and not s.gap_task.done():
            s.gap_task.cancel()
        s.gap_for = s.next_seq
        s.gap_task = asyncio.get_running_loop().create_task(self._gap_timer(s, s.next_seq))

    async def _gap_timer(self, s: Session, at_seq: int) -> None:
        await asyncio.sleep(s.gap_timeout)
        if s.running or s.next_seq != at_seq or not s.pending or at_seq in s.pending:
            return
        lowest = min(s.pending)
        if lowest <= at_seq:
            return
        for q in range(at_seq, lowest):
            if q not in s.results:
                s.given_up.add(q)
        log.info("session %s: gave up seq %s..%s", s.session_id, at_seq, lowest - 1)
        s.next_seq = lowest
        s.gap_for = None
        self._kick(s)

    # ------------------------------------------------------------------ one event
    async def _process(self, s: Session, seq: int, pend: _Pending) -> Result:
        event = pend.event
        typ = event.get("type")
        if typ == "SESSION_START":
            rules_json = (event.get("config") or {}).get("rules")
            return await self._compile(s, rules_json, pend.deadline, start=True)
        if typ == "RULES_UPDATE":
            return await self._compile(s, event.get("rules"), pend.deadline, start=False)
        if typ in MONEY_TYPES:
            return await self._money(s, seq, event)
        if typ == "ANALYST_VERDICT":
            self._verdict(s, event)
        return ack()

    async def _compile(self, s: Session, rules_json: Any, deadline: float, start: bool) -> Result:
        try:
            remaining = deadline - time.monotonic()
            ruleset = await asyncio.wait_for(
                self.compiler(rules_json, deadline), timeout=max(0.25, remaining + 0.25)
            )
            if not isinstance(ruleset, Ruleset):
                raise TypeError(f"compiler returned {type(ruleset).__name__}")
        except Exception as exc:  # CompilationFailed, timeout, anything
            log.warning("compilation failed for %s: %r", s.session_id, exc)
            if start:
                s.ruleset = default_ruleset(rules_json)
            return error(422, "COMPILATION_FAILED")
        s.ruleset = ruleset  # one assignment: atomic swap
        return ack()

    # ------------------------------------------------------------------ money (§10.2)
    async def _money(self, s: Session, seq: int, event: dict) -> Result:
        typ = event["type"]
        acct = event["account_id"]
        amount = event["amount"]
        led = s.ledger

        def body(decision, reasons, matched, actions, facts, explanation):
            return Result(200, {
                "decision": decision,
                "reason_codes": reasons,
                "matched_rules": matched,
                "actions": actions,
                "balance_after": led.balance(acct),
                "facts": facts,
                "explanation": explanation,
            })

        # 1. money coming in
        if typ in MONEY_IN_TYPES:
            led.credit(acct, amount)
            return body("APPROVE", ["NONE"], [], [], {},
                        f"APPROVE: money in ({typ}), {amount} credited to {acct}.")
        # 2. frozen account
        if led.is_frozen(acct):
            return body("DECLINE", ["ACCOUNT_FROZEN"], [], [], {},
                        f"DECLINE: ACCOUNT_FROZEN ({acct} is frozen).")
        # 3. funds
        available = led.balance(acct)
        if available < amount:
            return body("DECLINE", ["INSUFFICIENT_FUNDS"], [], [], {},
                        f"DECLINE: INSUFFICIENT_FUNDS (available {available} < amount {amount}).")
        # 4. rule engine
        ts = parse_ts(event["ts"])
        ctx = self.make_ctx(
            event=event,
            ts=ts,
            history=list(s.history),
            available_balance=available,
            confirmed_fraud_payees=set(s.confirmed_fraud_payees),
        )
        try:
            res = self.evaluate(s.ruleset, ctx)
            if inspect.isawaitable(res):
                res = await res
            decision = res.decision
            reasons = list(res.reason_codes)
            matched = list(res.matched_rules)
            freeze = bool(res.freeze)
            facts = {k: _json_value(v) for k, v in dict(res.facts or {}).items()}
        except Exception:
            log.exception("engine failed for %s seq %s", s.session_id, seq)
            decision = s.ruleset.default_decision
            reasons = [s.ruleset.default_reason]
            matched, freeze, facts = [], False, {}

        rule_reasons = reasons
        # 5. hold capacity
        capped = False
        if decision == "HOLD":
            if led.hold_capacity_left(ts):
                led.use_hold_capacity(ts)
            else:
                decision, reasons, capped = "APPROVE", ["HOLD_CAPACITY_EXCEEDED"], True
        # 6. freeze
        actions = []
        if decision == "DECLINE" and freeze:
            actions = [{"type": "FREEZE", "account_id": acct}]
            led.freeze(acct)
        # 7. apply
        receiver = None
        if typ == "TRANSFER" and event.get("rail") == "INTERNAL":
            receiver = (event.get("counterparty") or {}).get("account_id")
        if decision == "APPROVE":
            led.debit(acct, amount)
            if receiver is not None:
                led.credit(receiver, amount)
        elif decision == "HOLD":
            led.reserve(seq, acct, amount, receiver)

        # explanation
        if capped:
            head = (f"APPROVE: HOLD_CAPACITY_EXCEEDED (rules said HOLD by {', '.join(matched) or 'default'}"
                    f" ({', '.join(rule_reasons)}), but this hour's analyst capacity is used up)")
        elif matched:
            head = f"{decision} by {', '.join(matched)} ({', '.join(reasons)})"
        else:
            head = f"{decision} by default ({', '.join(reasons)})"
        if actions:
            head += f"; account {acct} frozen"
        if facts:
            head += "; facts: " + ", ".join(f"{k}={_fmt(v)}" for k, v in facts.items())
        return body(decision, reasons, matched, actions, facts, head + ".")

    # ------------------------------------------------------------------ verdicts (§10.4)
    def _verdict(self, s: Session, event: dict) -> None:
        ref = event.get("ref_seq")
        verdict = event.get("verdict")
        if not isinstance(ref, int) or isinstance(ref, bool):
            return
        if ref in s.results and s.ledger.open_hold(ref) is not None:
            stored = s.results[ref]
            if stored.body.get("decision") == "HOLD":
                if verdict == "FRAUD":
                    s.ledger.release(ref)
                elif verdict == "LEGIT":
                    s.ledger.capture(ref)
        if verdict == "FRAUD":
            ref_event = s.processed.get(ref)
            if ref_event is not None and ref_event.get("type") == "TRANSFER":
                cp = ref_event.get("counterparty")
                if isinstance(cp, dict) and isinstance(cp.get("account_id"), str):
                    s.confirmed_fraud_payees.add(cp["account_id"])
