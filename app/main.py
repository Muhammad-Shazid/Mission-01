"""HTTP layer: GET /health and POST /decide (Problem Statement §5).

Plain words: this file receives each request, reads the JSON, runs the door guard
(validation.py), then hands the event to the session manager, which keeps each
night's order, money and rules. It always answers JSON.
"""
from __future__ import annotations

import json
import logging
import os
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .models import ACK_BODY, MONEY_TYPES
from .validation import validate_event

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("night_watch")

# Whole-request budget, under the grader's 8 s limit (PS §5.1, §12).
REQUEST_BUDGET_S = float(os.environ.get("REQUEST_BUDGET_S", "7.3"))

app = FastAPI(
    title="Night Watch",
    description="Byte City Bank real-time fraud rule engine (Byte City AI Hackathon, Mission 01).",
    version="1.0.0",
)

_manager = None


def build_manager():
    """Wire the parts together: rule compiler (AI), rule engine and session manager."""
    from .rule_compiler import RuleCompiler
    from .rule_engine import evaluate
    from .sessions import SessionManager

    compiler = RuleCompiler()
    return SessionManager(compiler.compile_ruleset, evaluate)


def get_manager():
    global _manager
    if _manager is None:
        _manager = build_manager()
    return _manager


def set_manager(manager) -> None:
    """Used by tests to inject a manager with fake parts."""
    global _manager
    _manager = manager


def _reject_constant(name: str):
    raise ValueError(f"invalid JSON constant {name}")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request):
    deadline = time.monotonic() + REQUEST_BUDGET_S
    raw = await request.body()
    try:
        body = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (ValueError, UnicodeDecodeError):
        return JSONResponse({"error": "MALFORMED_JSON"}, status_code=400)
    bad = validate_event(body)
    if bad is not None:
        return JSONResponse(bad.body, status_code=bad.status)
    try:
        result = await get_manager().handle(body, deadline)
    except Exception:  # never let a crash escape as a non-JSON answer
        log.exception("unexpected error on seq=%s type=%s", body.get("seq"), body.get("type"))
        if body.get("type") not in MONEY_TYPES:
            return JSONResponse(dict(ACK_BODY), status_code=200)
        return JSONResponse({"error": "INTERNAL"}, status_code=500)
    return JSONResponse(result.body, status_code=result.status)


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    codes = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}
    return JSONResponse({"error": codes.get(exc.status_code, "HTTP_ERROR")}, status_code=exc.status_code)


@app.on_event("startup")
async def _startup() -> None:
    try:
        get_manager()
    except Exception:  # parts not importable yet: still serve /health
        log.exception("could not build the session manager at startup")
