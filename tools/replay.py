"""Replay a night file (Night 0 format, PS §14) against Night Watch and compare every graded field.

Plain words: this plays the practice night the way the grader does (one at a time, or a
whole out-of-order wave at once), then checks our answers field by field.

Usage:
  python tools/replay.py ../Night_Watch_Night_0.json                 # in-process (no server)
  python tools/replay.py ../Night_Watch_Night_0.json --url https://x  # against a running service
A fresh session id is used each run, so replays never hit cached answers.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
import time
import uuid
from pathlib import Path

import httpx

GRADED = ("decision", "reason_codes", "matched_rules", "actions", "balance_after")


def same(a, b) -> bool:
    """Strict JSON equality: booleans are not numbers, arrays keep order."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


def compare(expected_status, expected, got_status, got) -> list[str]:
    problems = []
    if got_status != expected_status:
        problems.append(f"status {got_status} != {expected_status}")
    if not isinstance(got, dict):
        return problems + ["body is not a JSON object"]
    if "error" in expected:
        if got.get("error") != expected["error"]:
            problems.append(f"error {got.get('error')!r} != {expected['error']!r}")
        return problems
    for field in GRADED:
        if field == "balance_after" and expected.get(field) is None:
            if got.get(field) is not None:
                problems.append(f"balance_after should be absent/null, got {got.get(field)!r}")
            continue
        if not same(expected.get(field), got.get(field)):
            problems.append(f"{field}: got {got.get(field)!r}, expected {expected.get(field)!r}")
    for name, value in (expected.get("facts") or {}).items():
        gv = (got.get("facts") or {}).get(name, None)
        if not same(value, gv):
            problems.append(f"facts[{name}]: got {gv!r}, expected {value!r}")
    if expected.get("explanation") is not None and not isinstance(got.get("explanation"), str):
        problems.append("explanation missing on a money event")
    return problems


async def run(path: Path, url: str | None) -> int:
    night = json.loads(path.read_text(encoding="utf-8"))
    session = f"REPLAY-{uuid.uuid4().hex[:8]}"
    deliveries = copy.deepcopy(night["deliveries"])
    for d in deliveries:
        d["event"]["session_id"] = session

    if url:
        client = httpx.AsyncClient(base_url=url.rstrip("/"), timeout=10)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from app.main import app

        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local", timeout=10)

    results = []

    async def send(d, delay=0.0):
        await asyncio.sleep(delay)
        t0 = time.perf_counter()
        r = await client.post("/decide", content=json.dumps(d["event"], ensure_ascii=False).encode("utf-8"),
                              headers={"content-type": "application/json"})
        ms = (time.perf_counter() - t0) * 1000
        try:
            body = r.json()
        except ValueError:
            body = r.text
        return d, r.status_code, body, ms

    async with client:
        i = 0
        while i < len(deliveries):
            d = deliveries[i]
            if d.get("wave") == "seq":
                results.append(await send(d))
                i += 1
                continue
            # an out-of-order wave: all deliveries of the same wave and block go at once, 50 ms apart
            group = [d]
            j = i + 1
            while j < len(deliveries) and deliveries[j].get("wave") == d.get("wave") and deliveries[j].get("block") == d.get("block"):
                group.append(deliveries[j]); j += 1
            results.extend(await asyncio.gather(*(send(g, k * 0.05) for k, g in enumerate(group))))
            i = j

    failures = 0
    print(f"Night {night.get('night')} replayed as session {session} against {url or 'in-process app'}")
    for d, status, body, ms in results:
        problems = compare(d["status"], d["body"], status, body)
        mark = "PASS" if not problems else "FAIL"
        failures += bool(problems)
        print(f"  seq {d['event']['seq']:>3} {d['event']['type']:<15} {status} {ms:7.0f} ms  {mark}")
        for p in problems:
            print(f"        - {p}")
        if problems:
            print(f"        got: {json.dumps(body, ensure_ascii=False)}")
    print(f"{len(results) - failures}/{len(results)} deliveries match")
    return 1 if failures else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("night", type=Path)
    ap.add_argument("--url")
    args = ap.parse_args()
    sys.exit(asyncio.run(run(args.night, args.url)))
