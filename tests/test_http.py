"""End-to-end over HTTP: real validation, sessions, ledger and engine; the AI compiler is replaced
by a fake that returns the trees published in Rule Language §1.7 for the Night 0 texts."""
import asyncio
import copy
import json
import sys
import uuid
from pathlib import Path

import httpx
import pytest

from app import main
from app.models import CompilationFailed, CompiledRule, Ruleset
from app.rule_engine import evaluate
from app.sessions import SessionManager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from replay import compare  # noqa: E402

NIGHT0 = ROOT.parent / "Night_Watch_Night_0.json"

ATO02 = {"when": {"all": [
    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
    {"fact": "counterparty.is_new", "op": "eq", "value": True},
    {"any": [{"fact": "event.amount", "op": "gte", "value": 50000},
             {"fact": "f.out_count_10m", "op": "gte", "value": 1}]}]},
    "decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True, "stop": True}
ATO03 = {"when": {"all": [
    {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}]},
    "decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False, "stop": False}


def fake_tree(text: str) -> dict:
    if text.startswith("If the customer has failed"):
        return ATO03
    if "account takeover" in text and "freeze" in text:
        return ATO02
    raise CompilationFailed(text)


async def fake_compiler(rs: dict, deadline: float) -> Ruleset:
    rules = []
    for r in rs["rules"]:
        if not r["enabled"]:
            continue
        t = fake_tree(r["text"])
        rules.append(CompiledRule(r["id"], r["priority"], r["enabled"], t["when"], t["decision"], t["reason"],
                                  t["freeze"], t["stop"]))
    return Ruleset(rs["version"], rs["default"]["decision"], rs["default"]["reason"], Ruleset.sort_rules(rules))


@pytest.fixture
def client():
    main.set_manager(SessionManager(fake_compiler, evaluate))
    yield httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t")
    main.set_manager(None)


def night0(session=None):
    data = json.loads(NIGHT0.read_text(encoding="utf-8"))
    session = session or f"T-{uuid.uuid4().hex[:6]}"
    for d in data["deliveries"]:
        d["event"]["session_id"] = session
    return data["deliveries"]


async def post(client, event):
    r = await client.post("/decide", content=json.dumps(event).encode(), headers={"content-type": "application/json"})
    return r.status_code, r.json()


async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


async def test_night0_end_to_end(client):
    ds = night0()
    by_seq = {d["event"]["seq"]: d for d in ds}
    results = {}
    for seq in (1, 2):
        results[seq] = await post(client, by_seq[seq]["event"])

    async def later(seq, delay):
        await asyncio.sleep(delay)
        return seq, await post(client, by_seq[seq]["event"])

    for seq, res in await asyncio.gather(later(4, 0), later(3, 0.05)):
        results[seq] = res
    for seq in (5, 6, 7):
        results[seq] = await post(client, by_seq[seq]["event"])
    for seq, (status, body) in results.items():
        d = by_seq[seq]
        assert compare(d["status"], d["body"], status, body) == [], (seq, body)
    # a duplicate after the night gets the same answer
    assert await post(client, by_seq[6]["event"]) == results[6]


async def test_errors_over_http(client):
    r = await client.post("/decide", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}
    ds = night0()
    e = copy.deepcopy(ds[1]["event"])
    assert await post(client, e) == (400, {"error": "UNKNOWN_SESSION"})
    assert await post(client, ds[0]["event"]) == (200, ds[0]["body"])
    e = copy.deepcopy(ds[5]["event"]); e["account_id"] = "A-999"
    assert await post(client, e) == (400, {"error": "UNKNOWN_ACCOUNT"})
    e = copy.deepcopy(ds[1]["event"]); e["type"] = "NOPE"
    assert await post(client, e) == (400, {"error": "UNKNOWN_TYPE"})
    assert await post(client, ds[1]["event"]) == (200, ds[1]["body"])
    e = copy.deepcopy(ds[1]["event"]); e["geo"] = "Khulna"
    assert await post(client, e) == (409, {"error": "PAYLOAD_MISMATCH"})
    r = await client.get("/nope")
    assert r.status_code == 404 and r.json() == {"error": "NOT_FOUND"}


async def test_compile_failure_is_422_and_replayed(client):
    ds = night0()
    start = copy.deepcopy(ds[0]["event"])
    start["config"]["rules"]["rules"][0]["text"] = "gibberish the fake cannot compile"
    assert await post(client, start) == (422, {"error": "COMPILATION_FAILED"})
    assert await post(client, start) == (422, {"error": "COMPILATION_FAILED"})
    # the night goes on with the default
    assert (await post(client, ds[1]["event"]))[0] == 200
