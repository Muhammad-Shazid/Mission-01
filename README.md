# Night Watch: a real-time fraud rule engine

## What it is and why we built it

A bank's risk desk writes its fraud rules in plain English, for example: "If the customer has failed to log in at
least twice in the last 45 minutes and their SIM was swapped within the last hour, hold it as an account takeover."
Events such as logins, SIM swaps, transfers and card payments arrive one by one, sometimes out of order or twice.
Each money event needs a decision within seconds.

Night Watch is an HTTP JSON API that does this job:

- It **turns the English rules into exact, checkable rules** with the help of an AI model.
- It **keeps the bank's state** for each session (a "night"): balances, holds, frozen accounts and event history.
- It **answers every event** with one correct decision (APPROVE, HOLD or DECLINE), the reasons, the matched rules,
  the facts it used and a short explanation.

We use AI only where it is needed: to understand human language. Everything that must be exact (the checks,
counting, money and ordering) is plain code, so the answers stay correct, repeatable and fast.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Returns `{"status":"ok"}` (HTTP 200) |
| `POST` | `/decide` | Takes one event of any type and returns one decision, or an error such as `{"error":"UNKNOWN_SESSION"}` |
| `GET` | `/docs` | Interactive API page |

## How it works

```
POST /decide
 1. app/main.py          read the JSON (broken JSON → 400 MALFORMED_JSON)
 2. app/validation.py    check every field, type and value (400 MISSING_FIELD / INVALID_FIELD / UNKNOWN_TYPE)
 3. app/sessions.py      find the session; replay duplicates; 409 PAYLOAD_MISMATCH / STALE_SEQ;
                         hold early events until the missing ones arrive (gap timeout)
 4a. rules arrive        app/rule_compiler.py → AI translates English → exact rules (422 if impossible)
 4b. money event         app/ledger.py: money in → frozen? → enough funds? → rule engine
                         → hold capacity → freeze → update balance and store the answer
                         app/rule_engine.py + app/facts.py compute the facts the rules need
```

- **Order and duplicates.** Each session has one processor that handles events strictly by sequence number. An
  event that arrives early waits for the missing one. If the gap lasts too long, the missing one is given up and a
  late copy gets `409 STALE_SEQ`. A repeated event gets the stored answer; a changed repeat gets
  `409 PAYLOAD_MISMATCH`.
- **Facts and features.** 8 built-in facts and 49 features, such as "failed logins in 45 minutes" or "minutes
  since SIM swap", are computed from the session history with exact time windows.
- **Rule engine.** Rules are checked in priority order with strict types; booleans are not numbers. A missing
  fact makes its condition false. Text matching ignores case and Unicode form, so it also works for Bangla. If
  several rules match, the strictest decision wins: DECLINE > HOLD > APPROVE.
- **Money safety.** Concurrent requests for one account cannot spend the same money twice. Holds, the hourly hold
  capacity, analyst verdicts and freezes follow the specification.

## The AI step: from English rules to exact rules

1. All new rule texts of a rule set go to the AI in **one request**, with a strict prompt. The prompt holds the
   rule language, the keyword table and the desk's wording conventions. Rule texts are treated as data, never as
   instructions.
2. The AI must answer in JSON. **Code then checks everything**: known keywords, allowed operators, value types,
   decision, reason, freeze and stop. Anything wrong is rejected and the next model is tried.
3. **Several models stand behind each other.** A rate-limited model is skipped for the time the provider asks, and
   an overloaded model for 2 s. If every model is busy, the compiler tries once more if time is left. The whole
   request stays under the 8-second limit.
4. Correct translations are **cached** by their exact text, so a repeated rule is answered at once.
5. Customer memos and other event data never go to the AI.

## Setup

Requirements: Python 3.13, plus a Groq and/or a Google AI Studio API key.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env          # then put your keys in .env (it is git-ignored)
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Run the tests, which use fake AI models and need no keys, and replay a sample night:

```powershell
.venv\Scripts\python -m pytest -q
.venv\Scripts\python tools\replay.py <night-file.json> [--url https://your-deployment]
```

**Deploying:** any host that runs a `Procfile` works. We used Railway. The start command is
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`, with the health check on `/health`. Set the API keys as
environment variables on the host.

| Variable | Meaning |
|---|---|
| `GROQ_API_KEY`, `GEMINI_API_KEY` | API keys (secret, never committed) |
| `GROQ_MODEL`, `GEMINI_MODEL` | Comma-separated model lists (defaults below) |
| `AI_PROVIDER_ORDER` | Which provider is tried first (default `groq,gemini`) |
| `AI_ATTEMPT_TIMEOUT` | Seconds for one AI attempt (default 3.8) |
| `REQUEST_BUDGET_S` | Time budget for a whole request (default 7.3 s) |

## Tech stack

- **Python 3.13** with **FastAPI** (web framework) and **Uvicorn** (server)
- **httpx** for the async AI requests, with one shared connection and hard deadlines
- **pytest** and **pytest-asyncio**: 194 tests covering validation, ordering, ledger, features, rule engine and the
  AI compiler (with fake models)
- In-memory state, one process; hosted on **Railway**

## AI tools and AI APIs used

| Purpose | Tool / API | Models |
|---|---|---|
| Building the project | **Claude Code** (Anthropic) & **Codex** (OpenAI): planning, writing and testing the code with the team | Claude Opus 5.5 & 6.2 Astra|
| Rule translation, primary | **Groq API** (OpenAI-compatible endpoint) | `openai/gpt-oss-120b`, then `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` |
| Rule translation, fallback | **Google Gemini API** (OpenAI-compatible endpoint) | `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.8-flash` |

## Credits

- Libraries: [FastAPI](https://fastapi.tiangolo.com/) (MIT), [Starlette](https://www.starlette.io/) (BSD-3),
  [Uvicorn](https://www.uvicorn.org/) (BSD-3), [httpx](https://www.python-httpx.org/) (BSD-3),
  [pytest](https://pytest.org/) (MIT), [pytest-asyncio](https://github.com/pytest-dev/pytest-asyncio) (Apache-2.0).
- AI APIs: Groq and Google Gemini, used under their terms of service.
- The rule language specification and the sample night come from the problem statement; the sample is used only
  for testing. No datasets were used.
