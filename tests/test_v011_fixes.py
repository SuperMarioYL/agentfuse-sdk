"""Adversarial red->green tests for the v0.11.0 amendment's four milestones.

All four are reproduced defects in the shipped v0.10.0 source; each class below
fails on v0.10.0 and passes with the corresponding fix. No network, no API key:
stub delegates + litellm's real pricing tables.

Milestone 1 ``fix-precall-estimate-ignores-tools-payload``: ``count_prompt_tokens``
called ``litellm.token_counter(messages=...)`` without ``tools``, and
``wrap._extract_call_args`` dropped the payload entirely, so a tools-using call
was priced on its messages alone while LiteLLM billed the schema tokens too.

Milestone 2 ``fix-abandoned-metered-stream-never-closes-provider-stream``:
``close()`` / ``aclose()`` / ``__del__`` settled the ledger but never closed the
wrapped LiteLLM stream, so an abandoned gated stream kept its HTTP response open.

Milestone 3 ``fix-trip-verdict-omits-inflight-reservation``: the gate trips on
spent + pending + estimate but the message reported only spent + estimate,
claiming a crossing that did not exist and hiding the reservation that caused it.

Milestone 4 ``fix-status-log-crashes-on-undecodable-record``: ``read_records``
raised ``UnicodeDecodeError`` (a ``ValueError``, not the caught ``OSError``) on a
log containing any non-UTF-8 byte, crashing ``agentfuse status --log``.

Tests use stub delegates + real litellm pricing tables; no network, no API key.
"""

from __future__ import annotations

import asyncio
import importlib

import pytest

import litellm
from click.testing import CliRunner
from litellm.types.utils import Choices, Message, ModelResponse, Usage

import agentfuse
from agentfuse import Budget, BudgetExceeded
from agentfuse.cli import main
from agentfuse.fuse import gate, task
from agentfuse.pricing import count_prompt_tokens, estimate_call
from agentfuse.store import TaskRecord, read_records
from agentfuse.stream import meter_async_stream, meter_sync_stream

wrap_mod = importlib.import_module("agentfuse.wrap")

PRICED_MODEL = "gpt-4o"
UNPRICED_MODEL = "my-self-hosted-model"
MESSAGES = [{"role": "user", "content": "go"}]

# A realistic tool-schema payload: ~2 KB of descriptions, the kind of thing an
# agent runtime ships on every call.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "scan_network",
            "description": "d" * 2000,
            "parameters": {
                "type": "object",
                "properties": {"host": {"type": "string", "description": "y" * 2000}},
            },
        },
    }
]


def _response(prompt_tokens: int = 1044, completion_tokens: int = 10) -> ModelResponse:
    return ModelResponse(
        model=PRICED_MODEL,
        choices=[Choices(index=0, message=Message(role="assistant", content="ok"))],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


# --------------------------------------------------------------------------- #
# Milestone 1: fix-precall-estimate-ignores-tools-payload
# --------------------------------------------------------------------------- #


def test_estimate_counts_the_tools_payload():
    """RED on v0.10.0: the tools schema payload is not counted, so the "upper
    bound" is SMALLER than the prompt LiteLLM actually bills.

    v0.10.0 observed: count_prompt_tokens(...) == 8 while
    litellm.token_counter(..., tools=TOOLS) == 1044, and estimate_call returned
    a 9-token bound.
    """
    measured_prompt = litellm.token_counter(model=PRICED_MODEL, messages=MESSAGES, tools=TOOLS)
    counted = count_prompt_tokens(PRICED_MODEL, MESSAGES, TOOLS)
    assert counted >= measured_prompt, (
        "the counted prompt must include the tools payload litellm bills "
        f"(counted {counted}, measured {measured_prompt})"
    )

    usd_with_tools, tokens_with_tools = estimate_call(
        PRICED_MODEL, MESSAGES, max_tokens=1, tools=TOOLS
    )
    usd_no_tools, tokens_no_tools = estimate_call(PRICED_MODEL, MESSAGES, max_tokens=1)
    assert tokens_with_tools >= measured_prompt
    assert tokens_with_tools > tokens_no_tools
    assert usd_with_tools > usd_no_tools

    # Calls without tools keep the v0.10.0 estimate exactly.
    assert count_prompt_tokens(PRICED_MODEL, MESSAGES) == count_prompt_tokens(
        PRICED_MODEL, MESSAGES, None
    )


def test_tools_call_is_blocked_before_delegate_when_prompt_exceeds_ceiling():
    """RED on v0.10.0: the tools-heavy call was ADMITTED on a 9-token estimate,
    the delegate ran, and the single call committed past the ceiling.

    Uses the conservative unpriced fallback rate so the arithmetic is
    deterministic: 9 estimated tokens x $1.5e-5 = $0.000135 (admits under
    $0.005), while the 1045-token tools bound is $0.01568 (trips).
    """
    calls: list[int] = []

    def delegate(*args, **kwargs):
        calls.append(1)
        return _response()

    with task(ceiling_usd=0.005, name="tools-task", on_unpriced="fallback") as budget:
        with pytest.raises(BudgetExceeded) as excinfo:
            agentfuse.completion(
                model=UNPRICED_MODEL,
                messages=MESSAGES,
                max_tokens=1,
                tools=TOOLS,
                real=delegate,
            )

    assert excinfo.value.limit_kind == "usd"
    assert calls == [], "the over-budget tools call must never reach the delegate"
    assert budget.spent == 0.0


# --------------------------------------------------------------------------- #
# Milestone 2: fix-abandoned-metered-stream-never-closes-provider-stream
# --------------------------------------------------------------------------- #


class _CloseTrackingStream:
    """A sync stream that records how many times close() reached it."""

    def __init__(self, chunks: list[object] | None = None) -> None:
        self._chunks = list(chunks or [])
        self.close_calls = 0

    def __iter__(self):
        return self

    def __next__(self):
        if not self._chunks:
            raise StopIteration
        return self._chunks.pop(0)

    def close(self) -> None:
        self.close_calls += 1


class _AsyncCloseTrackingStream:
    """An async stream that records how many times aclose() reached it."""

    def __init__(self) -> None:
        self.aclose_calls = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.aclose_calls += 1


def test_metered_sync_close_closes_the_wrapped_stream():
    """RED on v0.10.0: close() settled the ledger but the wrapped stream was
    never closed (close_calls stayed 0): the provider connection leaks.
    """
    budget = Budget(1.0)
    source = _CloseTrackingStream()
    metered = meter_sync_stream(source, budget, 0.01, 10, None)

    metered.close()
    assert source.close_calls == 1, (
        "an abandoned metered stream must close the wrapped provider stream"
    )
    assert budget.pending_usd == 0.0
    assert budget.spent == pytest.approx(0.01)

    # Idempotent: a second close neither re-settles nor re-closes the source.
    metered.close()
    assert source.close_calls == 1
    assert budget.spent == pytest.approx(0.01)

    # Dropping a never-iterated stream also closes it (via __del__).
    dropped_source = _CloseTrackingStream()
    dropped = meter_sync_stream(dropped_source, Budget(1.0), 0.01, 10, None)
    del dropped
    assert dropped_source.close_calls == 1


def test_metered_async_aclose_closes_the_wrapped_stream():
    """RED on v0.10.0: aclose() settled the ledger but never reached the
    wrapped async stream's aclose() (aclose_calls stayed 0).
    """

    async def scenario():
        budget = Budget(1.0)
        source = _AsyncCloseTrackingStream()
        metered = meter_async_stream(source, budget, 0.02, 5, None)
        await metered.aclose()
        return budget, source

    budget, source = asyncio.run(scenario())
    assert source.aclose_calls == 1
    assert budget.pending_usd == 0.0
    assert budget.spent == pytest.approx(0.02)


# --------------------------------------------------------------------------- #
# Milestone 3: fix-trip-verdict-omits-inflight-reservation
# --------------------------------------------------------------------------- #


def test_trip_report_includes_inflight_reservation():
    """RED on v0.10.0: the trip was caused by a $0.90 in-flight reservation but
    the exception reported spent=$0.00 / would_spend=$0.20 against a $1.00
    ceiling — an arithmetic that does not cross, with the real cause missing.
    """
    budget = Budget(1.0, name="pending-task")
    inflight = budget.reserve(0.90)

    with pytest.raises(BudgetExceeded) as excinfo:
        budget.reserve(0.20)
    err = excinfo.value

    assert err.pending_usd == pytest.approx(0.90)
    assert err.spent + err.pending_usd + err.would_spend > err.ceiling
    assert "in-flight" in str(err), (
        f"the trip verdict must name the in-flight reserve; got {str(err)!r}"
    )
    budget.release(inflight)


def test_trip_banner_reports_inflight_reservation(capsys):
    """RED on v0.10.0: the stderr banner claimed the next call's estimate would
    cross the ceiling while $0.99999 of it was already reserved in flight.
    """
    budget = Budget(1.0, name="pending-banner")
    inflight = budget.reserve(0.99999)

    with pytest.raises(BudgetExceeded) as excinfo:
        gate(PRICED_MODEL, MESSAGES, max_tokens=1, budget=budget)
    err = excinfo.value
    banner = capsys.readouterr().err

    assert err.pending_usd > 0.0
    assert "FUSE TRIPPED" in banner
    assert "in-flight" in banner, f"banner must name the in-flight reserve; got {banner!r}"
    budget.release(inflight)


def test_trip_message_unchanged_without_inflight_work():
    """Guard: a trip with no pending reserve keeps the v0.10.0 wording."""
    budget = Budget(0.001, name="plain")
    with pytest.raises(BudgetExceeded) as excinfo:
        budget.check(0.01)
    err = excinfo.value
    assert err.pending_usd == 0.0
    assert "in-flight" not in str(err)
    assert "task halted at $0.00 / $0.00 ceiling" in str(err)


# --------------------------------------------------------------------------- #
# Milestone 4: fix-status-log-crashes-on-undecodable-record
# --------------------------------------------------------------------------- #


def _write_corrupt_log(path) -> None:
    good = TaskRecord(
        name="ok-task",
        ceiling_usd=1.0,
        spent_usd=0.5,
        tripped=False,
        ts="2026-12-10T00:00:00Z",
    ).to_json()
    path.write_bytes(good.encode("utf-8") + b"\n\xff\xfe truncated garbage\n")


def test_read_records_survives_undecodable_bytes(tmp_path):
    """RED on v0.10.0: UnicodeDecodeError escaped read_records, violating its
    documented never-raise contract.
    """
    path = tmp_path / "spend.jsonl"
    _write_corrupt_log(path)

    records = read_records(path)
    assert [r.name for r in records] == ["ok-task"]


def test_cli_status_log_survives_undecodable_bytes(tmp_path):
    """RED on v0.10.0: `agentfuse status --log` died with a traceback."""
    path = tmp_path / "spend.jsonl"
    _write_corrupt_log(path)

    result = CliRunner().invoke(main, ["status", "--log", str(path)])
    assert result.exit_code == 0, (
        f"status --log must not crash on an undecodable record; "
        f"exit={result.exit_code} exc={result.exception!r}"
    )
    assert "ok-task" in result.output
