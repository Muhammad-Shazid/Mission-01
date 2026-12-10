# Night Watch — Byte City Bank real-time fraud rule engine

Byte City AI Hackathon (RUET CSE Fest 2K27), **Mission 01: online preliminary**, 10 December 2026.

Night Watch is an HTTP JSON service. The grader streams the events of simulated banking "nights" to it.
For every event it:

1. puts the event back in its place in the night's order;
2. keeps the bank's state for that night: balances, holds, freezes and history;
3. reads the live fraud rules, which the risk desk sends as spoken English, turns them into exact rules with the
   help of an AI model, and evaluates them;
4. answers with the one correct decision.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Returns `{"status":"ok"}` with HTTP 200 |
| `POST` | `/decide` | Takes one event (any type) and returns one decision |

FastAPI's interactive docs are at `/docs`.

## How it works

```
POST /decide
  → app/main.py         read the JSON (400 MALFORMED_JSON if broken)
  → app/validation.py   door guard: required fields, types, enums, timestamps (400 codes)
  → app/sessions.py     per-night state: unknown session/account (400), duplicates (stored reply),
                        PAYLOAD_MISMATCH / STALE_SEQ (409), reorder buffer, gap timeout
      ├─ SESSION_START / RULES_UPDATE → app/rule_compiler.py (AI: English → exact rules; 422 if impossible)
      └─ money events → app/ledger.py pipeline:
           money in → frozen → funds → rule engine → hold capacity → freeze → apply & store
                            app/rule_engine.py + app/facts.py (keyword table features)
```

- **AI step: the rule compiler.** Each rule text is translated into a condition tree, using the keyword table
  (`app/keywords.py`) and the desk's conventions (Rule Language §1.7). The AI's answer is never trusted blindly. Code
  checks every id, operator, value type, decision, reason, freeze and stop. If the output is bad, the next provider
  is tried, still within the 8-second limit. A model that is rate-limited (HTTP 429) is skipped for
  the time the server asks; an overloaded one (503) for 2 s; a wrong model name or key (401/403/404) for 5 minutes. If every model is busy, the compiler waits for the first
  one to free up and tries once more, if at least 2 s of the request's time is left. Translations are cached by their exact text. Customer memos are data
  only and are never sent to the AI.
- **The rules are applied by plain code, not by the AI.** It uses strict typing (booleans are not numbers),
  missing-fact semantics, and NFC with lower case for `contains_any`.
- **Ordering and concurrency.** Each night has its own ordered processor. Events wait for missing earlier ones for
  `gap_timeout_ms`. A duplicate gets the stored reply. Concurrent requests for one account cannot spend the same
  money twice.

## Run locally

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env      # then put your own keys in .env (never commit it)
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Tests, and a replay of the practice night (Night 0) against the app:

```powershell
.venv\Scripts\python -m pytest -q
.venv\Scripts\python tools\replay.py ..\Night_Watch_Night_0.json
.venv\Scripts\python tools\replay.py ..\Night_Watch_Night_0.json --url https://<deployed-url>
```

## Configuration (environment variables)

| Variable | Meaning |
|---|---|
| `GROQ_API_KEY` | Groq key (primary AI provider). Secret: set it in the host's variables only |
| `GEMINI_API_KEY` | Google AI Studio key (fallback provider). Secret |
| `GROQ_MODEL` | comma-separated list, default `openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b` |
| `GEMINI_MODEL` | comma-separated list, default `gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.8-flash` |
| `AI_PROVIDER_ORDER` | which provider's first model is tried first, default `groq,gemini` |
| `AI_ATTEMPT_TIMEOUT` | seconds for one AI attempt (default 3.8) |
| `REQUEST_BUDGET_S` | whole-request budget in seconds (default 7.3, under the 8 s limit) |

## Assumptions where the problem statement is silent

1. **Several matching rules without a stop:** the strictest decision wins (DECLINE > HOLD > APPROVE). Fraud reasons
   are listed once each, in match order. `NONE` is used only when no fraud reason is present. This lives in one
   function (`combine` in `app/rule_engine.py`).
2. **Gap timer:** the `gap_timeout_ms` wait starts when a later event is waiting on a missing one. When it expires,
   the missing events up to the waiting one are given up. A late copy then gets `409 STALE_SEQ`.
3. **Duplicate identity:** a re-delivery is compared with the stored event ignoring `received_at`, which is the
   network's arrival time. Any other difference returns `409 PAYLOAD_MISMATCH`.
4. **Uptime:** the service stays deployed and unchanged until 14 December 2026, 10 PM. That covers both the problem
   statement's 48-hour window and the rulebook's date.

## Tech stack

Python 3.13, FastAPI, Uvicorn, httpx; pytest and pytest-asyncio for tests. One process with in-memory state per
night. Hosted on Railway.

## AI tools used

- **Claude Code** (Anthropic, model Claude Opus 5.5): AI coding assistant used to plan, write and test this code
  with the team.
- **Groq** `openai/gpt-oss-120b` (primary; `openai/gpt-oss-20b` and `qwen/qwen3.8-27b` as last resorts) and **Google Gemini**
  `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` / `gemini-3.8-flash` (fallbacks): hosted models
  that translate the risk desk's English rules into exact rules at run time.

## Credits

- [FastAPI](https://fastapi.tiangolo.com/) (MIT), [Starlette](https://www.starlette.io/) (BSD-3),
  [Uvicorn](https://www.uvicorn.org/) (BSD-3), [httpx](https://www.python-httpx.org/) (BSD-3),
  [pytest](https://pytest.org/) (MIT), [pytest-asyncio](https://github.com/pytest-dev/pytest-asyncio) (Apache-2.0).
- Groq API and Google Gemini API, used under their terms of service.
- Problem statement, Rule Language and the Night 0 practice file: Byte City AI Hackathon organisers (Dept. of CSE,
  RUET). Night 0 is used only as a test; no answers are hard-coded.
- No datasets were used.
