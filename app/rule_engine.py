"""Rule engine: run a compiled ruleset on one event (Rule Language §1.3, §1.4).

Plain words: each rule is a tree of yes/no questions about facts. We answer the questions
in priority order, collect the rules that match, then pick the final decision.
Every condition is exactly true or false; nothing here ever raises.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any

from app import keywords
from app.facts import FactContext, compute_fact, is_number
from app.models import FRAUD_REASONS, MISSING, CompiledRule, Ruleset


@dataclass
class EngineResult:
    decision: str  # APPROVE / HOLD / DECLINE
    reason_codes: list[str]
    matched_rules: list[str]
    freeze: bool  # True if any matched DECLINE rule has freeze true (pipeline applies it only on final DECLINE)
    facts: dict = field(default_factory=dict)  # reportable fact -> value (None for MISSING)


# ---------------------------------------------------------------- facts read by the live rules

def _leaf_facts(cond: Any, out: list[str]) -> None:
    if not isinstance(cond, dict):
        return
    if "fact" in cond:
        out.append(cond.get("fact"))
        return
    for k in ("all", "any"):
        if k in cond and isinstance(cond[k], list):
            for child in cond[k]:
                _leaf_facts(child, out)
            return
    if "not" in cond:
        _leaf_facts(cond["not"], out)


def facts_read(ruleset: Ruleset) -> list[str]:
    """Reportable facts (built-ins and features) read by enabled rules, first-seen order, no repeats."""
    names: list[str] = []
    seen: set[str] = set()
    for rule in ruleset.rules:
        if not rule.enabled:
            continue
        found: list[str] = []
        _leaf_facts(rule.when, found)
        for n in found:
            if isinstance(n, str) and keywords.is_reportable(n) and n not in seen:
                seen.add(n)
                names.append(n)
    return names


# ---------------------------------------------------------------- operators

def _get(name: Any, ctx: FactContext, cache: dict) -> Any:
    if not isinstance(name, str):
        return MISSING
    if name not in cache:
        cache[name] = compute_fact(name, ctx)
    v = cache[name]
    return MISSING if v is None else v


def strict_eq(a: Any, b: Any) -> bool:
    """Equality with JSON types kept apart: booleans are not numbers, "1" is not 1."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if is_number(a) or is_number(b):
        return is_number(a) and is_number(b) and a == b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(strict_eq(a[k], b[k]) for k in a)
    return False


def _same_type(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool)
    if is_number(a) or is_number(b):
        return is_number(a) and is_number(b)
    for t in (str, list, dict):
        if isinstance(a, t) or isinstance(b, t):
            return isinstance(a, t) and isinstance(b, t)
    return False


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def compare(fact: Any, op: Any, value: Any) -> bool:
    """One leaf comparison (RL §1.4). MISSING or a wrong type gives false, except is_missing."""
    if op == "is_missing":
        return fact is MISSING or fact is None
    if fact is MISSING or fact is None:
        return False
    if op == "eq":
        return _same_type(fact, value) and strict_eq(fact, value)
    if op == "neq":
        return _same_type(fact, value) and not strict_eq(fact, value)
    if op in ("gt", "gte", "lt", "lte"):
        if not (is_number(fact) and is_number(value)):
            return False
        if op == "gt":
            return fact > value
        if op == "gte":
            return fact >= value
        if op == "lt":
            return fact < value
        return fact <= value
    if op in ("in", "not_in"):
        if not isinstance(value, list):
            return False
        hit = any(strict_eq(fact, el) for el in value)
        return hit if op == "in" else not hit
    if op == "contains_any":
        if not isinstance(fact, str) or not isinstance(value, list) or not value:
            return False
        if not all(isinstance(el, str) for el in value):
            return False
        text = _norm(fact)
        return any(_norm(el) in text for el in value)
    return False  # unknown operator


def eval_condition(cond: dict, ctx: FactContext, cache: dict) -> bool:
    """True or false for a condition tree. Malformed nodes are false. Never raises."""
    try:
        if not isinstance(cond, dict):
            return False
        if "fact" in cond:
            return compare(_get(cond.get("fact"), ctx, cache), cond.get("op"), cond.get("value"))
        if "all" in cond:
            children = cond["all"]
            if not isinstance(children, list):
                return False
            return all(eval_condition(c, ctx, cache) for c in children)
        if "any" in cond:
            children = cond["any"]
            if not isinstance(children, list):
                return False
            return any(eval_condition(c, ctx, cache) for c in children)
        if "not" in cond:
            return not eval_condition(cond["not"], ctx, cache)
        return False
    except Exception:
        return False


# ---------------------------------------------------------------- decision

_SEVERITY = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}


def combine(matched: list[CompiledRule], ruleset: Ruleset) -> tuple[str, list[str]]:
    """Team policy for the final decision and reason codes (kept in one place on purpose).

    No match: the ruleset default. Otherwise the most severe decision among matched rules
    (DECLINE > HOLD > APPROVE) and the unique fraud reasons in match order, or ["NONE"].
    """
    if not matched:
        return ruleset.default_decision, [ruleset.default_reason]
    decision = max((r.decision for r in matched), key=lambda d: _SEVERITY.get(d, -1))
    reasons: list[str] = []
    for r in matched:
        if r.reason in FRAUD_REASONS and r.reason not in reasons:
            reasons.append(r.reason)
    return decision, reasons or ["NONE"]


def evaluate(ruleset: Ruleset, ctx: FactContext) -> EngineResult:
    cache: dict = {}
    matched: list[CompiledRule] = []
    for rule in ruleset.rules:
        if not rule.enabled:
            continue
        if eval_condition(rule.when, ctx, cache):
            matched.append(rule)
            if rule.stop:
                break
    decision, reasons = combine(matched, ruleset)
    freeze = any(r.decision == "DECLINE" and r.freeze for r in matched)
    facts: dict = {}
    for name in facts_read(ruleset):
        v = _get(name, ctx, cache)
        facts[name] = None if v is MISSING else v
    return EngineResult(
        decision=decision,
        reason_codes=reasons,
        matched_rules=[r.id for r in matched],
        freeze=freeze,
        facts=facts,
    )
