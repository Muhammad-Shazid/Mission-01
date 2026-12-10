"""Tests for the rule compiler with FAKE providers (no network)."""
import asyncio
import json
import time

import pytest

from app import rule_compiler as rc
from app.ai_clients import ProviderError, load_env_file
from app.models import CompilationFailed, Ruleset
from app.rule_compiler import RuleCompiler

R1 = rc._R1_TEXT
ATO02 = rc._R2_ATO02_TEXT
ATO03 = rc._R2_ATO03_TEXT

PUBLISHED_ATO02 = {"all": [
    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
    {"fact": "counterparty.is_new", "op": "eq", "value": True},
    {"any": [{"fact": "event.amount", "op": "gte", "value": 50000},
             {"fact": "f.out_count_10m", "op": "gte", "value": 1}]}]}
PUBLISHED_ATO03 = {"all": [
    {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}]}

# recorded model outputs per text (without the key)
RECORDED = {
    R1: {"when": PUBLISHED_ATO02, "decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True, "stop": True},
    ATO02: {"when": PUBLISHED_ATO02, "decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True, "stop": True},
    ATO03: {"when": PUBLISHED_ATO03, "decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False, "stop": False},
    "Approve it with no fraud reason when the memo contains any of these, ignoring case: \"Salary\", \"বেতন\", and keep checking the rest.": {
        "when": {"fact": "event.memo", "op": "contains_any", "value": ["Salary", "বেতন"]},
        "decision": "APPROVE", "reason": "NONE", "freeze": False, "stop": False},
    "If the amount is more than 1000, hold it as mule activity and keep checking the rest.": {
        "when": {"fact": "event.amount", "op": "gt", "value": 1000},
        "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False},
}


def _payload(user: str) -> list[dict]:
    return json.loads(user[user.index("{"):])["texts"]


def answer_for(user: str, table=RECORDED, override=None) -> str:
    items = []
    for t in _payload(user):
        out = dict((override or {}).get(t["text"]) or table[t["text"]])
        out["key"] = t["key"]
        items.append(out)
    return json.dumps({"rules": items}, ensure_ascii=False)


class FakeProvider:
    """Each call takes the next behaviour: "ok", "badjson", "timeout", ProviderError, or a callable(user)->str."""

    def __init__(self, name, behaviours, attempt_timeout=4.5, delay=0.0):
        self.name = name
        self.model = name + "-model"
        self.attempt_timeout = attempt_timeout
        self.behaviours = list(behaviours)
        self.calls = 0
        self.delay = delay
        self.users = []

    async def complete(self, system, user, deadline):
        self.calls += 1
        self.users.append(user)
        b = self.behaviours.pop(0) if self.behaviours else "ok"
        if self.delay:
            await asyncio.sleep(self.delay)
        if b == "ok":
            return answer_for(user)
        if b == "badjson":
            return "Sure! here is {not json"
        if b == "timeout":
            await asyncio.sleep(max(0.0, deadline - time.monotonic()) + 5)
            return answer_for(user)
        if isinstance(b, Exception):
            raise b
        return b(user)


def ruleset(*rules, version="R-2"):
    return {"version": version, "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [{"id": i, "priority": p, "enabled": e, "text": t} for i, p, e, t in rules]}


def dl(sec=7.0):
    return time.monotonic() + sec


# ------------------------------------------------------------------ happy paths

async def test_good_output_sorted_and_metadata_from_input():
    g = FakeProvider("groq", ["ok"])
    c = RuleCompiler([g])
    rs = await c.compile_ruleset(ruleset(("R-B", 20, True, ATO03), ("R-A", 20, True, ATO02),
                                         ("R-0", 5, True, R1)), dl())
    assert isinstance(rs, Ruleset)
    assert [r.id for r in rs.rules] == ["R-0", "R-A", "R-B"]
    assert rs.version == "R-2" and rs.default_decision == "APPROVE" and rs.default_reason == "NONE"
    assert g.calls == 1  # one batched request
    assert len(_payload(g.users[0])) == 3


async def test_night0_trees_equal_published():
    c = RuleCompiler([FakeProvider("groq", ["ok", "ok"])])
    rs1 = await c.compile_ruleset(ruleset(("R-ATO-02", 10, True, R1), version="R-1"), dl())
    r = rs1.rules[0]
    assert r.when == PUBLISHED_ATO02 and (r.decision, r.reason, r.freeze, r.stop) == ("DECLINE", "ACCOUNT_TAKEOVER", True, True)
    rs2 = await c.compile_ruleset(ruleset(("R-ATO-02", 10, True, ATO02), ("R-ATO-03", 20, True, ATO03)), dl())
    a, b = rs2.rules
    assert a.id == "R-ATO-02" and a.when == PUBLISHED_ATO02 and a.freeze and a.stop
    assert b.id == "R-ATO-03" and b.when == PUBLISHED_ATO03
    assert (b.decision, b.reason, b.freeze, b.stop) == ("HOLD", "ACCOUNT_TAKEOVER", False, False)


async def test_disabled_rules_omitted_and_not_sent():
    g = FakeProvider("groq", ["ok"])
    c = RuleCompiler([g])
    rs = await c.compile_ruleset(ruleset(("A", 1, True, ATO03), ("B", 2, False, "garbage text")), dl())
    assert [r.id for r in rs.rules] == ["A"]
    assert [t["text"] for t in _payload(g.users[0])] == [ATO03]


async def test_zero_enabled_rules_no_network():
    g = FakeProvider("groq", [ProviderError("should not be called")])
    c = RuleCompiler([g])
    rs = await c.compile_ruleset(ruleset(("B", 2, False, "x")), dl())
    assert rs.rules == () and g.calls == 0
    rs = await c.compile_ruleset({"version": "E", "default": {"decision": "HOLD", "reason": "NONE"}, "rules": []}, dl())
    assert rs.rules == () and rs.default_decision == "HOLD"


async def test_no_providers_fails_only_when_needed():
    c = RuleCompiler([])
    assert (await c.compile_ruleset(ruleset(), dl())).rules == ()
    with pytest.raises(CompilationFailed):
        await c.compile_ruleset(ruleset(("A", 1, True, ATO03)), dl())


async def test_bangla_quoted_values_kept():
    text = "Approve it with no fraud reason when the memo contains any of these, ignoring case: \"Salary\", \"বেতন\", and keep checking the rest."
    c = RuleCompiler([FakeProvider("groq", ["ok"])])
    rs = await c.compile_ruleset(ruleset(("S", 1, True, text)), dl())
    assert rs.rules[0].when["value"] == ["Salary", "বেতন"]


# ------------------------------------------------------------------ fallback

async def test_429_then_fallback():
    g = FakeProvider("groq", [ProviderError("HTTP 429: rate", status=429)])
    m = FakeProvider("gemini", ["ok"])
    c = RuleCompiler([g, m])
    rs = await c.compile_ruleset(ruleset(("R-ATO-03", 20, True, ATO03)), dl())
    assert rs.rules[0].when == PUBLISHED_ATO03 and g.calls == 1 and m.calls == 1
    assert c.last_provider == "gemini/gemini-model"


async def test_invalid_json_then_success():
    g = FakeProvider("groq", ["badjson"])
    m = FakeProvider("gemini", ["ok"])
    rs = await RuleCompiler([g, m]).compile_ruleset(ruleset(("A", 1, True, ATO02)), dl())
    assert rs.rules[0].when == PUBLISHED_ATO02


async def test_timeout_then_fallback():
    g = FakeProvider("groq", ["timeout"], attempt_timeout=0.3)
    m = FakeProvider("gemini", ["ok"])
    t0 = time.monotonic()
    rs = await RuleCompiler([g, m]).compile_ruleset(ruleset(("A", 1, True, ATO02)), dl(5))
    assert rs.rules[0].when == PUBLISHED_ATO02
    assert time.monotonic() - t0 < 1.5


async def test_all_fail():
    g = FakeProvider("groq", [ProviderError("HTTP 500", status=500)] * 2)
    m = FakeProvider("gemini", ["badjson"] * 2)
    with pytest.raises(CompilationFailed):
        await RuleCompiler([g, m]).compile_ruleset(ruleset(("A", 1, True, ATO02)), dl())
    assert m.calls == 2  # one second pass, then it gives up


async def test_deadline_near_fails_fast():
    g = FakeProvider("groq", ["ok"])
    t0 = time.monotonic()
    with pytest.raises(CompilationFailed):
        await RuleCompiler([g]).compile_ruleset(ruleset(("A", 1, True, ATO02)), time.monotonic() + 0.1)
    assert time.monotonic() - t0 < 0.2 and g.calls == 0


async def test_overall_deadline_bounds_slow_providers():
    g = FakeProvider("groq", ["timeout"], attempt_timeout=10)
    m = FakeProvider("gemini", ["timeout"], attempt_timeout=10)
    t0 = time.monotonic()
    with pytest.raises(CompilationFailed):
        await RuleCompiler([g, m]).compile_ruleset(ruleset(("A", 1, True, ATO02)), dl(0.8))
    assert time.monotonic() - t0 < 1.1
    assert m.calls == 0  # less than 0.3 s was left after groq used the budget


# ------------------------------------------------------------------ cache and dedupe

async def test_cache_hit_with_new_id_priority():
    g = FakeProvider("groq", ["ok", ProviderError("no more calls expected")])
    c = RuleCompiler([g])
    await c.compile_ruleset(ruleset(("R-ATO-03", 20, True, ATO03)), dl())
    rs = await c.compile_ruleset(ruleset(("NEW-ID", 3, True, ATO03)), dl())
    assert g.calls == 1
    r = rs.rules[0]
    assert (r.id, r.priority, r.enabled) == ("NEW-ID", 3, True) and r.when == PUBLISHED_ATO03


async def test_only_uncached_texts_sent():
    g = FakeProvider("groq", ["ok", "ok"])
    c = RuleCompiler([g])
    await c.compile_ruleset(ruleset(("A", 1, True, ATO03)), dl())
    await c.compile_ruleset(ruleset(("A", 1, True, ATO03), ("B", 2, True, ATO02)), dl())
    assert [t["text"] for t in _payload(g.users[1])] == [ATO02]


async def test_same_text_twice_in_ruleset():
    g = FakeProvider("groq", ["ok"])
    rs = await RuleCompiler([g]).compile_ruleset(ruleset(("A", 1, True, ATO03), ("B", 2, True, ATO03)), dl())
    assert [r.id for r in rs.rules] == ["A", "B"] and len(_payload(g.users[0])) == 1


async def test_concurrent_identical_compiles_share_one_request():
    g = FakeProvider("groq", ["ok", "ok"], delay=0.2)
    c = RuleCompiler([g])
    a, b = await asyncio.gather(c.compile_ruleset(ruleset(("A", 1, True, ATO02)), dl()),
                                c.compile_ruleset(ruleset(("X", 9, True, ATO02)), dl()))
    assert g.calls == 1 and a.rules[0].id == "A" and b.rules[0].id == "X"


async def test_waiter_timeout_does_not_cancel_shared_request():
    g = FakeProvider("groq", ["ok"], delay=0.5)
    c = RuleCompiler([g])
    long_task = asyncio.ensure_future(c.compile_ruleset(ruleset(("A", 1, True, ATO02)), dl(3)))
    await asyncio.sleep(0.05)
    with pytest.raises(CompilationFailed):
        await c.compile_ruleset(ruleset(("B", 1, True, ATO02)), time.monotonic() + 0.35)
    rs = await long_task
    assert rs.rules[0].when == PUBLISHED_ATO02 and g.calls == 1


# ------------------------------------------------------------------ validation

def _one(text, item):
    return lambda user: json.dumps({"rules": [dict(item, key=_payload(user)[0]["key"])]})


TEXT_X = "If the amount is more than 1000, hold it as mule activity and keep checking the rest."


@pytest.mark.parametrize("bad", [
    {"when": {"fact": "event.amount", "op": "gt", "value": 1000}, "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": True, "stop": False},
    {"when": {"fact": "event.amount", "op": "greater", "value": 1000}, "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False},
    {"when": {"fact": "event.amount", "op": "gt", "value": True}, "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False},
    {"when": {"fact": "event.amount", "op": "gt", "value": "1000"}, "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False},
    {"when": {"fact": "event.amount", "op": "gt", "value": 1000}, "decision": "BLOCK", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False},
    {"when": {"fact": "event.amount", "op": "gt", "value": 1000}, "decision": "HOLD", "reason": "FRAUD", "freeze": False, "stop": False},
    {"when": {"fact": "event.amount", "op": "gt", "value": 1000}, "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
    {"when": {"fact": "event.memo", "op": "contains_any", "value": "cash"}, "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False},
    {"when": {"fact": "event.rail", "op": "in", "value": "RTGS"}, "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False},
    {"when": {"all": [], "any": []}, "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False},
    {"when": {"fact": "event.amount", "op": "gt", "value": 1000, "extra": 1}, "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False},
    {"when": [], "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False},
])
async def test_validation_rejects_then_falls_back(bad):
    g = FakeProvider("groq", [_one(TEXT_X, bad)])
    m = FakeProvider("gemini", ["ok"])
    rs = await RuleCompiler([g, m]).compile_ruleset(ruleset(("X", 1, True, TEXT_X)), dl())
    assert m.calls == 1 and rs.rules[0].when == {"fact": "event.amount", "op": "gt", "value": 1000}


async def test_validation_rejects_missing_or_extra_keys():
    def missing(user):
        return json.dumps({"rules": []})

    def dup(user):
        k = _payload(user)[0]["key"]
        item = dict(RECORDED[TEXT_X], key=k)
        return json.dumps({"rules": [item, item]})

    for beh in (missing, dup):
        with pytest.raises(CompilationFailed):
            await RuleCompiler([FakeProvider("groq", [beh, beh])]).compile_ruleset(ruleset(("X", 1, True, TEXT_X)), dl())


def test_validate_condition_details():
    v = rc.validate_condition
    assert v({"fact": "event.memo", "op": "is_missing"}) == {"fact": "event.memo", "op": "is_missing", "value": None}
    assert v({"fact": "event.amount", "op": "gte", "value": 50000.0})["value"] == 50000
    assert v({"fact": "counterparty.is_new", "op": "eq", "value": 1})["value"] == 1  # "the number 1" kept as int
    assert v({"fact": "undefined.risk_score", "op": "gt", "value": 5})["fact"] == "undefined.risk_score"
    assert v({"not": {"any": []}}) == {"not": {"any": []}}
    deep = {"fact": "event.amount", "op": "gt", "value": 1}
    for _ in range(8):
        deep = {"not": deep}
    with pytest.raises(rc.InvalidOutput):
        v(deep)
    with pytest.raises(rc.InvalidOutput):
        v({"fact": "event.amount", "op": "eq", "value": 1.5})


async def test_doubtful_quotes_prefers_next_provider_but_falls_back_to_it():
    text = "Approve it with no fraud reason when the memo contains any of these, ignoring case: \"Salary\", \"বেতন\", and keep checking the rest."
    wrong = {"when": {"fact": "event.memo", "op": "contains_any", "value": ["salary", "বেতন"]},
             "decision": "APPROVE", "reason": "NONE", "freeze": False, "stop": False}
    g = FakeProvider("groq", [_one(text, wrong)])
    m = FakeProvider("gemini", ["ok"])
    rs = await RuleCompiler([g, m]).compile_ruleset(ruleset(("S", 1, True, text)), dl())
    assert rs.rules[0].when["value"] == ["Salary", "বেতন"]
    # only provider gives doubtful output -> still used (better than a 422), but not cached
    c = RuleCompiler([FakeProvider("groq", [_one(text, wrong), _one(text, wrong)])])
    rs = await c.compile_ruleset(ruleset(("S", 1, True, text)), dl())
    assert rs.rules[0].when["value"] == ["salary", "বেতন"]
    assert (rc.COMPILER_VERSION, text) not in c._cache


def test_prompt_contains_essentials():
    p = rc.SYSTEM_PROMPT
    for needle in ("contains_any", "is_missing", "f.out_count_10m", "undefined.", "60+", "ELDERLY",
                   "RTGS", "don't check any further rules", "keep checking the rest", "DATA",
                   "f.failed_logins_45m", "with no fraud reason"):
        assert needle in p
    user, keys = rc.build_user_prompt(("a \"বেতন\"",))
    assert keys == ["t1"] and "বেতন" in user


def test_env_parser(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# c\nNW_TEST_A=1\nNW_TEST_B=\"two\"\nexport NW_TEST_C='3'\nNW_TEST_D=keep\n", encoding="utf-8")
    monkeypatch.setenv("NW_TEST_D", "real")
    for k in ("NW_TEST_A", "NW_TEST_B", "NW_TEST_C"):
        monkeypatch.delenv(k, raising=False)
    load_env_file(f)
    import os
    assert (os.environ["NW_TEST_A"], os.environ["NW_TEST_B"], os.environ["NW_TEST_C"], os.environ["NW_TEST_D"]) == ("1", "two", "3", "real")
    for k in ("NW_TEST_A", "NW_TEST_B", "NW_TEST_C"):
        monkeypatch.delenv(k, raising=False)


# ------------------------------------------------------------------ real client code path with a mock transport

async def test_openai_compat_provider_with_mock_transport(monkeypatch):
    import httpx
    from app import ai_clients

    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["authorization"] == "Bearer test-key"
        if "reasoning_effort" in body:
            return httpx.Response(400, json={"error": {"message": "Unknown parameter: reasoning_effort"}})
        user = body["messages"][1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": answer_for(user)}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(ai_clients, "get_client", lambda: client)
    p = ai_clients.OpenAICompatProvider("gemini", "https://x.test/v1", "m", "test-key", 4.5, "minimal")
    rs = await RuleCompiler([p]).compile_ruleset(ruleset(("A", 1, True, ATO03)), dl())
    assert rs.rules[0].when == PUBLISHED_ATO03
    assert seen[0]["reasoning_effort"] == "minimal" and "reasoning_effort" not in seen[1]
    assert seen[0]["temperature"] == 0 and seen[0]["response_format"] == {"type": "json_object"}
    assert "test-key" not in repr(p)

    def h429(request):
        return httpx.Response(429, json={"error": "rate"})

    monkeypatch.setattr(ai_clients, "get_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(h429)))
    with pytest.raises(ProviderError) as ei:
        await p.complete("s", "u", dl())
    assert ei.value.status == 429


# ------------------------------------------------------------------ cooldowns and model lists

async def test_rate_limited_provider_is_skipped_until_its_cooldown_ends():
    g = FakeProvider("groq", [ProviderError("HTTP 429: Please try again in 20.9s.", status=429)])
    m = FakeProvider("gemini", ["ok", "ok"])
    c = RuleCompiler([g, m])
    await c.compile_ruleset(ruleset(("R-A", 10, True, ATO02)), dl())
    await c.compile_ruleset(ruleset(("R-B", 10, True, ATO03)), dl())
    assert g.calls == 1 and m.calls == 2  # the second compile never waited on the rate-limited one


async def test_overloaded_then_next_model_answers():
    a = FakeProvider("gemini", [ProviderError("HTTP 503: high demand", status=503)])
    b = FakeProvider("gemini2", ["ok"])
    rs = await RuleCompiler([a, b]).compile_ruleset(ruleset(("R-A", 10, True, ATO02)), dl())
    assert [r.id for r in rs.rules] == ["R-A"] and b.calls == 1


def test_cooldown_times():
    assert 20 < rc.cooldown_for(429, "Please try again in 20.9025s.") < 22
    assert rc.cooldown_for(503, "") == 2.0
    assert rc.cooldown_for(404, "") == 300.0
    assert rc.cooldown_for(400, "") == 0.0


def test_model_lists_and_order(monkeypatch):
    from app import ai_clients
    monkeypatch.setattr(ai_clients, "load_env_file", lambda *a, **k: None)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("GEMINI_API_KEY", "m")
    monkeypatch.setenv("GROQ_MODEL", "big,small")
    monkeypatch.setenv("GEMINI_MODEL", "fast,slow")
    monkeypatch.delenv("AI_PROVIDER_ORDER", raising=False)
    names = [p.model for p in ai_clients.build_providers_from_env()]
    assert names == ["big", "fast", "slow", "small"]
    monkeypatch.setenv("AI_PROVIDER_ORDER", "gemini,groq")
    assert [p.model for p in ai_clients.build_providers_from_env()] == ["fast", "big", "small", "slow"]


async def test_second_pass_after_short_overload():
    a = FakeProvider("gemini", [ProviderError("HTTP 503: high demand", status=503), "ok"])
    rs = await RuleCompiler([a]).compile_ruleset(ruleset(("R-A", 10, True, ATO02)), dl(7.0))
    assert [r.id for r in rs.rules] == ["R-A"] and a.calls == 2


async def test_no_second_pass_when_time_is_short():
    a = FakeProvider("gemini", [ProviderError("HTTP 503: high demand", status=503), "ok"])
    with pytest.raises(CompilationFailed):
        await RuleCompiler([a]).compile_ruleset(ruleset(("R-A", 10, True, ATO02)), dl(3.0))
    assert a.calls == 1


async def test_gemini_thinking_level_rejection_retries_without_it(monkeypatch):
    import httpx
    from app import ai_clients
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append("reasoning_effort" in body)
        if "reasoning_effort" in body:
            return httpx.Response(400, json=[{"error": {"code": 400, "message":
                "Thinking level MINIMAL is not supported for this model. Please retry with other thinking level."}}])
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    p = ai_clients.OpenAICompatProvider("gemini", "https://x.test", "m", "fake-test-key-123", 3.0, "minimal")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(ai_clients, "get_client", lambda: client)
    try:
        assert await p.complete("s", "u", time.monotonic() + 3) == "{}"
    finally:
        await client.aclose()
    assert seen == [True, False] and p.reasoning_effort is None
