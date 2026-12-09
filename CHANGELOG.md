# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0] - 2026-12-10

Four reproduced fixes on the accounting path itself: the pre-call estimate read
the wrong prompt, an abandoned stream released the ledger but not the provider
connection, the trip verdict omitted the in-flight reservation that caused it,
and `agentfuse status --log` crashed on a log containing a non-UTF-8 byte. No
new features and no API removals; pinned by `tests/test_v011_fixes.py`,
`tests/test_version.py` and `tests/test_changelog.py`.

### Fixed

- **The pre-call estimate counts the `tools` schema payload** (`agentfuse.pricing`,
  `agentfuse.fuse`, `agentfuse.wrap`). `count_prompt_tokens` called
  `litellm.token_counter(model=..., messages=...)` without `tools`, and
  `wrap._extract_call_args` dropped the payload entirely, so a tools-using call
  was priced on its messages alone while LiteLLM serialised the schemas into the
  billed prompt. Reproduced on v0.10.0 with a ~4 KB two-tool payload and
  `max_tokens=1`: the counted prompt was 8 tokens where
  `litellm.token_counter(..., tools=...)` measured 1044, `estimate_call` returned
  a 9-token / $0.000030 bound, and one admitted call committed $0.002710 against
  a $0.001 ceiling — a single call 2.7x over budget with no trip (the fuse only
  gates the next call). The tools payload is now passed from the call kwargs
  through `gate` / `gate_with_reservation` into
  `estimate_call` / `count_prompt_tokens` (and into the tiktoken/char fallback so
  the bound stays honest when LiteLLM counting fails). Calls without `tools`
  keep a bit-identical estimate.
- **An abandoned metered stream closes the wrapped provider stream**
  (`agentfuse.stream`). `_MeteredSyncStream.close`, `_MeteredAsyncStream.aclose`
  and `__del__` settled the ledger but never closed the wrapped iterator, so a
  caller who broke out of a gated stream held the LiteLLM HTTP response open
  until GC while the spend was already booked (LiteLLM's stream type does expose
  `close()` / `aclose()`). Reproduced on v0.10.0 with a stream that counts close
  calls: `meter_sync_stream(...).close()` left the counter at 0 while
  `budget.spent` advanced. The wrappers now forward `close()` / `aclose()` to the
  source exactly once (idempotent, never raises) on explicit close and on drop;
  sources without a close hook (list iterators, exhausted generators) are
  unaffected.
- **The trip verdict reports the in-flight reservation that caused the trip**
  (`agentfuse.budget`, `agentfuse.exceptions`, `agentfuse.fuse`). The gate trips
  on `spent + pending + estimate`, but `BudgetExceeded` carried only `spent`,
  `ceiling` and `would_spend`, so both the message and the stderr banner claimed
  "task halted at $0.00 / $1.00 ceiling (next call est. +$0.20 would cross it)"
  for a trip actually caused by a $0.90 in-flight reservation — an arithmetic
  that does not cross, with the real cause unmentioned. Reproduced on v0.10.0:
  `Budget(1.0)` → `reserve(0.90)` → `check(0.20)` prints that banner. The
  exception now carries `pending_usd` / `pending_tokens` (keyword-only, default
  0) and both renderers name the in-flight reserve when it is non-zero, so the
  reported invariant (`spent + pending + would_spend > ceiling`) is true. Trips
  with no pending work keep the previous wording.
- **`agentfuse status --log` survives a log with undecodable bytes**
  (`agentfuse.store`). `read_records` documented that a partially-written or
  hand-edited log never raises, but `path.read_text(encoding="utf-8")` sat in a
  `try` that caught only `OSError`; a single non-UTF-8 byte (a crash mid-write, a
  foreign encoding) raised `UnicodeDecodeError` out of the reader and out of
  `_status_from_log`, so `agentfuse status --log <path>` died with a traceback
  instead of summarising the records it could read. Reproduced on v0.10.0 with
  one valid record plus a garbled line. The read now decodes leniently
  (`errors="replace"`), so the existing per-line parse guard drops the damaged
  line and keeps every intact record.

## [0.10.0] - 2026-11-03

Four reproduced fixes: two silent bypasses on the enforcement path (one reachable
with correct configuration) and two release-surface drifts. No new features and no
API removals; pinned by `tests/test_v010_fixes.py`, `tests/test_version.py` and
`tests/test_changelog.py`.

### Fixed

- **`@fuse` / `@fused` keeps the task budget bound for generator and
  async-generator functions** (`agentfuse.fuse`). The v0.5.0 fix made the
  decorator await a coroutine *inside* the task scope, but the dispatch only
  special-cased `inspect.iscoroutinefunction`: a generator function fell through
  to the sync path, whose `with task(...): return func(...)` returned the
  generator object and exited the scope before the body ever started. By the time
  the caller iterated, the `ContextVar` had been reset, so `current_budget()` was
  `None` inside the decorated body and every wrapped call took the ungated
  pass-through — a streaming agent written as `@fuse(...)` spent with no ceiling
  at all. Reproduced on v0.9.0: both a decorated sync generator and a decorated
  async generator printed `current_budget() = None` and still yielded their
  chunks. Generator functions now get a wrapper that creates one `Budget` per
  invocation and binds it around each `next()` / `__anext__()` step, so the body
  is gated while the binding is restored before each chunk reaches the caller
  (no leak between yields). Plain-function and coroutine behaviour is unchanged.
- **A mistyped `on_unpriced` policy now raises instead of failing open**
  (`agentfuse.budget`, `agentfuse.pricing`). `estimate_call` implemented the
  policy as two equality checks plus an implicit catch-all, so any unrecognised
  value — `'fallbak'`, an empty string, `'BLOCK'` — selected the `warn-pass`
  pass-through: a $0.00 pre-call estimate for an unpriced model, a gate that can
  never block on USD, and only a warning log as evidence. Reproduced on v0.9.0
  through the real wrapper (20 calls under `Fuse(max_spend_usd=0.05)`): the
  correct default `'block'` tripped on call 1 with `UnpricedModelError`, while
  `'fallbak'` sent all 20 calls, left `spent_usd` at `$0.000000` and never
  tripped. The allowed set now has one authoritative definition
  (`ON_UNPRICED_POLICIES` / `validate_on_unpriced`) next to the `Budget`
  constructor; `Budget.__init__` rejects a bad policy at configuration time
  (covering `task`, `Fuse`, `fuse` and direct use) and `estimate_call` validates
  on entry, so the old catch-all is gone.
- **Both README locales announce the current release again**
  (`README.md`, `README.en.md`). The v0.9.0 tag shipped with a `v0.8.0` release
  note in both locales (the line was added by an ancestor commit and never
  updated), and nothing guarded the README or `web/site.json`. Both paragraphs
  now describe v0.10.0, and `tests/test_version.py` gains durable guards: the
  newest `vX.Y.Z` mentioned in each README must equal the package version, and
  `web/site.json`'s `content_version` must be `v<package version>`.
- **`agentfuse status` reports the ceiling the demo actually uses**
  (`agentfuse.cli`). It printed `default ceiling : $5.00 per task (used by
  \`agentfuse demo\` and the docs)` while `agentfuse demo` halts at `$0.50`
  (`DEMO_DEFAULT_CEILING_USD` now feeds both the option default and the status
  line). The unreferenced `$5.00` claim is gone; the status output says
  `demo ceiling : $0.50 per task (override with \`agentfuse demo --ceiling\`)`.

## [0.9.0] - 2026-09-24

Three reproduced correctness fixes that finish the job v0.8.0 started: every
remaining path that let real spend stay invisible to the cumulative ledger is
now closed. All stay *executive* guardrails — no dashboard, no monitoring
service. Pinned by `tests/test_v090_fixes.py`.

### Fixed

- **A finished response that carries NO usage block no longer commits $0.00**
  (`agentfuse.pricing.resolve_commit_cost`, wired through
  `agentfuse.fuse.commit_actual`). The v0.8.0 fix covered responses whose
  `Usage` reports real tokens; the last member of the family slipped through: a
  non-stream response with no `.usage` attribute at all made `actual_tokens`
  return 0, so the fallback guard (`tokens > 0`) never fired and the pre-call
  estimate was discarded — the USD fuse never tripped. 50 no-usage calls under
  `on_unpriced='fallback'` pinned `spent_usd` at $0.000000 with 0 trips, for
  unpriced models AND for priced `gpt-4o` (any provider that omits usage).
  Such a response now commits the conservative pre-call estimate for both the
  USD and token ledgers (mirroring the streaming no-usage fallback); a usage
  block that is present but reports zero tokens still commits an honest 0.0.
- **A metered stream the caller never consumes now settles the ledger**
  (`agentfuse.stream`). `meter_sync_stream` / `meter_async_stream` were lazy
  generators whose commit + reservation release lived in a `try/finally` — but
  a generator that is never started runs no body code on close/deallocation, so
  a zero-consumption stream never settled: the pre-call `Reservation` stayed
  pinned in `pending` for the life of the Budget and the abandoned call (whose
  delegate ran and was billed) committed nothing. The metering wrappers are now
  settle-explicit objects with identical iteration semantics: settlement runs
  exactly once on exhaustion, on a provider error, on explicit
  `close()` / `aclose()`, and in `__del__` — i.e. as soon as the caller drops
  the stream, GC or not.
- **The pre-call estimate now includes litellm's `n` (choices) parameter**
  (`agentfuse.wrap`, `agentfuse.fuse`, `agentfuse.pricing.estimate_call`).
  `max_tokens` applies per choice, so an `n=4` call bills up to `4 x
  max_tokens` completion tokens while the gate priced one completion: a
  `$0.02`-ceiling task with `max_tokens=1000, n=4` overshot to $0.040025
  post-commit with no retroactive trip. `n` is threaded from the call kwargs
  into the estimate and multiplies the completion half of both bounds; the
  n=1 / omitted-n estimate is bit-identical to v0.8.0.

## [0.8.0] - 2026-09-08

Two fixes that close a silent USD-fuse bypass on the exact audience the
`on_unpriced='fallback'` policy protects, and repair the headline demo on the
wheel install path. Both stay *executive* guardrails / first-run fixes — no
dashboard, no monitoring service. Pinned by `tests/test_v080_fixes.py`.

### Fixed

- **Under `on_unpriced='fallback'` the cumulative USD fuse no longer silently
  bypasses for unpriced/self-hosted models** (`agentfuse.pricing.resolve_commit_cost`,
  wired through `agentfuse.fuse.commit_actual` and `agentfuse.stream._commit_from_chunks`).
  The pre-call gate conservatively reserved a non-zero USD estimate for an
  unpriced model, but the post-call commit threw it away: `pricing.actual_cost`
  returns `0.0` for a model missing from `litellm.model_cost` (both
  `litellm.completion_cost` and the `cost_per_token` fallback fail), so
  `commit_actual` committed `0.0` USD — freezing the cumulative USD ledger so
  the USD ceiling never tripped for the self-hosted / ollama / watsonx agent
  audience `fallback` was marketed to bound. This is the USD-cost half of the
  same bug class the v0.6.0 `fix-stream-meter-drops-token-estimate` milestone
  corrected on the streaming-no-usage path (committing the pre-call estimate
  instead of 0); the USD half was never fixed on the non-stream `commit_actual`
  path or the stream-with-usage `_commit_from_chunks` path. `resolve_commit_cost`
  now falls back to the pre-call `estimated_usd` when the real USD cost resolves
  to `0.0` but the call carried real usage (tokens > 0), mirroring the existing
  no-usage fallback; the `estimated_usd > 0` guard preserves `warn-pass`'s
  documented opt-out (its estimate is `0.0`, so the USD fuse still cannot bound
  it by design). Verified: 50 unpriced-model non-stream calls under `fallback`
  left `spent_usd` pinned at ~$0 and the `$0.50` USD ceiling NEVER tripped on the
  unfixed v0.7.0 source; after the fix the ledger climbs and the fuse trips.
- **`agentfuse demo` now runs from a `pip install` of the wheel**
  (`agentfuse._runaway_demo`, `agentfuse.cli._load_runaway_agent`,
  `examples/runaway_agent.py`). The README quickstart (`pip install agentfuse`
  → `agentfuse demo`) was broken on the wheel install path:
  `[tool.hatch.build.targets.wheel] packages = ["src/agentfuse"]` ships only
  `src/agentfuse`, so `examples/runaway_agent.py` (repo root) was absent from
  the wheel and `_load_runaway_agent` raised `ClickException("Bundled demo not
  found")`. The demo is now vendored inside the installed package as
  `agentfuse._runaway_demo` (always importable from the wheel), with
  `examples/runaway_agent.py` a thin re-export so `python examples/runaway_agent.py`
  from a source checkout still works. The CLI loads the package module first.

## [0.7.0] - 2026-08-29

Two maintenance fixes that close the version/release-notes drift the v0.6.0 ship
introduced. No behavior change to the enforcement core; both stay *executive*
metadata/doc fixes. Pinned by `tests/test_version.py` and `tests/test_changelog.py`.

### Fixed

- **Package version no longer lies about its own release.** The v0.6.0 tag
  shipped with `__version__ = "0.5.0"` in `src/agentfuse/__init__.py` and
  `version = "0.5.0"` in `pyproject.toml` (every prior release bumped it; the
  v0.6.0 ship forgot), so `agentfuse --version` reported `0.5.0` on a v0.6.0
  install and `pip install` of v0.6.0 installed `agentfuse-0.5.0`; `web/site.json`
  `content_version` was `v0.5.0` for the same reason. Bumped all to `0.7.0` and
  added `tests/test_version.py` pinning `agentfuse.__version__ == "0.7.0"` (red on
  the unfixed source) and asserting it matches the `[project] version` in
  `pyproject.toml` so the two sources can't drift apart again.
- **CHANGELOG + README release notes back in step with the shipped releases.**
  The v0.6.0 fixes shipped with NO `## [0.6.0]` CHANGELOG section and the
  `[Unreleased]` compare was still based at `v0.5.0...HEAD` (the exact drift the
  v0.4.0 `fix-changelog-missing-v030-link-and-stale-unreleased-base` milestone
  corrected, recurring). Backfilled the `[0.6.0]` section (below), added this
  `[0.7.0]` section, added the `[0.6.0]`/`[0.7.0]` link references, re-based
  `[Unreleased]` at `v0.7.0...HEAD`, and appended `v0.5.0`/`v0.6.0`/`v0.7.0`
  entries to the README roadmap. `tests/test_changelog.py` pins the structure.

## [0.6.0] - 2026-07-29

Two correctness fixes that keep the streaming fuse honest where it was quietly
leaking. Both stay *executive* guardrails; pinned by `tests/test_v060_fixes.py`.

### Fixed

- **The stream detector no longer misclassifies a usage-less litellm
  `ModelResponse` as a stream (`agentfuse.stream.is_stream_response`).** litellm's
  finished `ModelResponse` is iterable (pydantic `__iter__`) and, when a provider
  (ollama / watsonx self-hosted models) emits no token usage, arrives WITHOUT
  `.usage`. The v0.5.0 detector only treated a response as finished when it
  carried a truthy `.usage`, so such a finished `ModelResponse` was classified as
  a stream: the wrapper returned the metering GENERATOR instead of the
  `ModelResponse` (`resp.choices[0].message.content` raised `AttributeError`)
  and, because the generator was never iterated, its `finally` never ran, so the
  pre-call `Reservation` leaked into the budget's `pending` balance forever,
  pinning the budget. `is_stream_response` now rejects litellm's finished
  `ModelResponse` (it exposes `.choices`) BEFORE the iterable check.
- **The streaming meter no longer drops the pre-call token estimate
  (`agentfuse.stream.meter_sync_stream` / `meter_async_stream`).** The v0.5.0
  streaming meter took `estimated_usd` but NOT `estimated_tokens`; the no-usage
  fallback committed `0` tokens, so the cumulative token ledger stayed frozen at
  `0` for every streamed no-usage call and the `ceiling_tokens` fuse never tripped
  on the dominant streamed no-usage call mode. `estimated_tokens` is now threaded
  through both meter functions (and the `wrap.py` call sites) and committed in the
  no-usage fallback, mirroring the existing USD-estimate fallback on the same
  path.

## [0.5.0] - 2026-07-25

Three correctness fixes that close the last ways the fuse could silently fail to
break. All three stay *executive* guardrails (they halt / reserve / gate) — no
dashboard, no monitoring service, no new surface. Each was empirically verified
end-to-end and is pinned by adversarial red→green tests (`tests/test_v050_fixes.py`).

### Fixed

- **`@fuse` / `@fused` no longer silently bypass the fuse for `async def`
  functions.** The decorator's `wrapper` was a sync `def`: for a coroutine `func`,
  `func(*args)` returned the coroutine object without starting the body, then the
  `with task(...)` block exited (resetting the `contextvars` budget binding) BEFORE
  the caller ever `await`ed the returned coroutine. When the async body finally
  ran, `current_budget()` was `None`, so `acompletion` took the no-budget
  pass-through path — `gate()` returned `0.0` and `commit_actual` was a no-op.
  The fuse was completely inert for every decorated async function, with no error
  and no warning (a circuit-breaker that silently did not break) — exactly the
  async-agent audience the GTM targets (hermes-agent / OpenViking runtimes). The
  decorator now branches on `inspect.iscoroutinefunction(func)`: for async, an
  `async def wrapper` does `return await func(...)` INSIDE the `with task(...)`
  block so the budget stays bound while the coroutine runs; the sync path is
  unchanged. `functools.wraps` preserves metadata in both branches.
- **The pre-call budget gate is now atomic across the awaited LLM call so
  concurrent fan-out cannot overshoot the ceiling.** `Budget.check` released the
  lock before `acompletion` awaited the delegate, so two concurrent calls both
  gated against the still-uncommitted ledger (`spent` unchanged because neither
  had committed yet), both passed, and both committed — overshooting the ceiling
  by up to `(concurrency * per-call estimate)`. Any async agent that fans out
  (`asyncio.gather` of tool calls / parallel completions) could silently overspend.
  `Budget` now keeps a `pending_usd` / `pending_tokens` reserve held under the
  existing lock: a new `Budget.reserve(estimate)` is the mutating gate that adds
  the estimate to `pending` (so the gate considers `spent + pending + estimate`
  against the ceiling) and returns a `Reservation` handle; `Budget.commit(...,
  reservation=)` releases the reservation and adds the real cost (success path);
  `Budget.release(reservation)` releases it without committing (error path).
  Threading the reservation handle through `check → commit/release` makes the
  gate atomic across the awaited call WITHOUT holding the lock across the HTTP
  call, and concurrent releases are attributable to the specific call that
  reserved them (the handle carries the reserved estimate). The litellm wrapper
  (`wrap.completion` / `wrap.acompletion`, and the streamed metering path
  `meter_sync_stream` / `meter_async_stream`) thread the reservation
  end-to-end and `release` on the delegate-exception path so no reservation leaks
  into `pending`. `Budget.check` / `would_exceed` remain non-mutating peeks
  (backward-compatible) so legacy callers and tests that ignore the return value
  cannot leak a reservation; the race-free path is `reserve`.
- **The pre-call completion-token upper bound is now a true upper bound for
  streamed calls without `max_tokens`.** `DEFAULT_MAX_COMPLETION_TOKENS = 1024`
  (used by `estimate_call` whenever a caller omits `max_tokens` — the common case
  for streamed agent calls) was not an upper bound: real streamed completions
  routinely produce 4k-16k tokens on modern frontier models, so the "upper-bound"
  estimate passed the pre-call gate, and the post-call commit of the real (larger)
  usage jumped the ledger past the ceiling with no retroactive trip — the fuse
  only gates the NEXT call, which for a one-shot streamed task never comes. The
  default is now `8192`, and when `litellm.model_cost` carries a model-specific
  `max_output_tokens` that is larger, that genuine cap is preferred (the static
  8192 is the floor fallback), so the estimate is an actual upper bound for
  typical streamed completions and the pre-call gate trips instead of the
  post-call overshoot. A caller-supplied `max_tokens` still overrides both
  (unchanged).

### Added

- `agentfuse.budget.Reservation` — the pending-reservation handle returned by
  `Budget.reserve`, threaded through the litellm wrapper to `commit` / `release`
  so concurrent fan-out is race-free. Exposes `estimated_usd` /
  `estimated_tokens` / `.active`.
- `agentfuse.fuse.gate_with_reservation` — the reserving variant of `gate` used
  by `wrap.completion` / `wrap.acompletion`; returns `(estimate, Reservation)`
  (or `(0.0, None)` with no active budget). `gate` is kept as the float-returning
  non-mutating peek for backward compatibility.

## [0.4.0] - 2026-07-21

Two doc/metadata correctness fixes plus one small in-process trip hook. Every
change is still an *executive* guardrail (it halts) or a doc fix — no dashboard,
no monitoring service.

### Fixed

- **Package metadata + README repo links now point at the real repo.**
  `pyproject.toml`'s PyPI `Homepage`/`Repository` URLs and both READMEs' CI-badge
  link, "Share this" paste text, and copyright-footer profile link all pointed
  at `https://github.com/supermario_leo/agentfuse` — a repo that does not exist
  (`supermario_leo` is the local git author identity, not the GitHub login that
  owns the repo). Every PyPI Homepage/Repository link 404'd. Corrected to the
  real `https://github.com/SuperMarioYL/agentfuse-sdk`.
- **CHANGELOG link references repaired.** The `[0.3.0]` header shipped without a
  matching `[0.3.0]: ...` link reference (so it rendered as dead plain text on
  GitHub), the `[Unreleased]` compare was still based at `v0.2.0...HEAD` instead
  of `v0.3.0...HEAD`, and all compare/release links used the wrong repo. Fixed:
  added the missing `[0.3.0]` reference, re-based `[Unreleased]` on `v0.3.0`, and
  rewrote every link to the real `SuperMarioYL/agentfuse-sdk` repo.

### Added

- **In-process `on_trip` callback hook.** `Budget(on_trip=...)` (threaded through
  `task(...)` / `Fuse(...)` / `@fuse(...)` alongside the existing `on_unpriced`
  kwarg) is invoked fail-soft with the fully-structured `BudgetExceeded` right
  before the over-budget call is blocked — *before* it is delegated to litellm,
  so the over-budget call is still never sent. Any exception the callback raises
  is logged and swallowed, so a user hook can never change whether the call is
  blocked. This advances the plan §1 `--report-endpoint` / `report_to=` /
  AgentFuse Cloud GTM in-process: an operator can wire
  `Fuse(max_spend_usd=5.0, on_trip=lambda e: requests.post(..., json=e.__dict__))`
  today, and the eventual `report_to="cloud"` upload hook is a thin `on_trip`
  wired to the hosted endpoint. It is still an executive guardrail, not a
  dashboard.

## [0.3.0] - 2026-06-29

Two correctness fixes that keep the fuse honest where it was quietly failing.
Both stay *executive* guardrails (they halt / meter), never charts.

### Fixed

- **Streamed responses now advance the cumulative ledger** (`agentfuse.stream`,
  wired through `wrap.completion` / `wrap.acompletion`). A `stream=True` call
  returns a wrapper with no `.usage` until consumed, so post-call metering used
  to commit `$0` and the cumulative USD / token ceilings could **never trip on a
  streamed run** — the dominant agent call mode. The wrapper now meters the
  stream on exhaustion: it commits the real cost when the provider emits a usage
  block (litellm's `stream_options={"include_usage": True}`), and otherwise
  commits the pre-call upper-bound estimate so the ledger still advances and the
  fuse still trips on the next call. Chunks pass through transparently; sync and
  async streams are both covered.

### Changed

- **`Fuse(max_total_tokens=...)` replaces the confusingly-named
  `Fuse(max_tokens=...)`** for the cumulative whole-task token ceiling. In the
  LLM ecosystem `max_tokens` means a *single call's* completion length, so
  `Fuse(max_tokens=4096)` silently capped the *whole task* at 4096 tokens and
  tripped after roughly one call. The cumulative ceiling keyword is now
  `max_total_tokens` (matching `task()` / `@fuse()`'s `ceiling_tokens`).
  `max_tokens` is kept as a **deprecated alias** for one release — it emits a
  `DeprecationWarning` and still maps to the cumulative ceiling, so existing code
  keeps working.

## [0.2.0] - 2026-06-19

Hardening the fuse so it can't silently disable itself, plus two new ceilings
and an opt-in spend record. Every change is still an *executive* guardrail (it
halts), not a chart.

### Changed

- **Fail-closed on unpriced models** (`pricing.estimate_prompt_cost` /
  `estimate_call`) — a model missing from `litellm.model_cost` used to estimate
  `$0.00`, which silently passed *every* call on an unknown / self-hosted model:
  the fuse no-op'd exactly when runaway risk was highest. There is now an
  `on_unpriced` policy, defaulting to `'block'` (raise the new
  `UnpricedModelError`). Opt into `'fallback'` (price at a conservative
  per-token rate) or `'warn-pass'` (the old pass-through) per task via
  `Fuse(..., on_unpriced=...)` / `@fuse(on_unpriced=...)` / `task(...)`.

### Added

- **Token ceiling** (`Budget(ceiling_tokens=...)`, `Fuse(max_tokens=...)`) —
  closes the m2 spec gap: a task can be capped by USD, by cumulative tokens, or
  by whichever trips first. `spent_tokens` / `remaining_tokens()` are tracked
  alongside USD and surfaced in `snapshot()`.
- **Per-call hard cap** (`single_call_ceiling=...`) — an optional per-call USD
  ceiling that trips independently of the cumulative ledger, so one oversized
  prompt cannot blow the whole budget in a single shot.
- **Opt-in spend record** (`agentfuse.store`, `record_task` / `read_records` /
  `last_record`) — an append-only JSONL log of finished tasks (name, ceiling,
  spent, tripped?, timestamp, tokens). `agentfuse status --log <path>` now
  summarises the last task's REAL spend across processes. Execution-adjacent
  record-keeping only — no visualization, no monitoring service, no cross-run
  budget rollover.
- `UnpricedModelError` exception; `BudgetExceeded` now carries a `limit_kind`
  (`'usd'` / `'tokens'` / `'single_call'`) plus token-ledger context so the trip
  banner and message say *which* ceiling blew.

### Hardened

- **Reject zero / non-finite ceilings** — `Budget.__init__` now requires a
  finite `ceiling_usd > 0` (was only `>= 0`), so `0.0` / `NaN` / `±inf` ceilings
  no longer produce a fuse state indistinguishable from "off". The same
  validation is surfaced through `Fuse.__init__` and `fuse()` / `fused()`.

## [0.1.0] - 2026-06-13

First public release — an *enforcing* per-task spend circuit-breaker for
autonomous agents. The fuse trips **before** the over-budget call is sent, so
the money is never spent.

### Added

- **Per-task spend ledger** (`Budget`) — a thread-safe USD ledger with a hard
  ceiling, a pre-call admission check (`would_exceed` / `check`), post-call
  `commit` of confirmed spend, and immutable `snapshot()`s for the CLI/demo.
- **Pre-call cost meter** (`pricing.estimate_prompt_cost` / `actual_cost`) — a
  conservative upper-bound estimate (prompt tokens + worst-case `max_tokens`
  completion, priced from `litellm.model_cost`, tiktoken fallback) for the gate,
  plus real-cost readback from the response `Usage` for post-call metering.
  Degrades gracefully when a model is missing from the price table.
- **Pre-call gate** (`gate`) — estimates the next call's upper-bound cost and
  raises `BudgetExceeded` *before* delegating to litellm when it would cross the
  ceiling. Prints the `🔌 FUSE TRIPPED` banner on the trip path.
- **litellm wrapper** (`wrap.completion` / `acompletion`, `install` /
  `uninstall`) — gates `litellm.completion` / `litellm.acompletion` in
  AgentFuse's own code *before* the call goes out (sync + async); `install()`
  monkeypatches litellm so existing agent code is gated with zero edits.
  Post-call metering reads the real `Usage` back from the response.
- **Ergonomic API** — `Fuse(max_spend_usd=...)` context manager, `task(...)`
  context manager, and the `@fuse` / `@fused` decorator, all binding a per-task
  budget via `contextvars` (async- and thread-safe). `current_budget()` exposes
  the active ledger.
- **CLI** (`agentfuse`) — `agentfuse status`, `agentfuse demo` (runs the bundled
  offline runaway-agent example), and `agentfuse --version`.
- **Offline demo** (`examples/runaway_agent.py`) — reproduces the "AI agent
  bankrupted its operator scanning DN42" loop with realistic token usage via
  litellm `mock_response` (no API key, no network) and trips the fuse on honest
  arithmetic.
- `BudgetExceeded` / `AgentFuseError` exceptions carrying structured
  `spent` / `ceiling` / `would_spend` fields.
- 30 tests (`test_budget` ×16, `test_fuse` ×14); CI on Python 3.11 / 3.12.

[Unreleased]: https://github.com/SuperMarioYL/agentfuse-sdk/compare/v0.11.0...HEAD
[0.11.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.11.0
[0.10.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.10.0
[0.9.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.9.0
[0.8.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.8.0
[0.7.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.7.0
[0.6.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.6.0
[0.5.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.5.0
[0.4.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.4.0
[0.3.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.3.0
[0.2.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.2.0
[0.1.0]: https://github.com/SuperMarioYL/agentfuse-sdk/releases/tag/v0.1.0
