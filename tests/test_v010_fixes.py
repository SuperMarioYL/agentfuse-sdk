"""Adversarial red->green tests for the v0.10.0 amendment's four milestones.

RED on v0.9.0, GREEN on v0.10.0:

* ``fix-fuse-decorator-bypassed-for-generator-functions`` — a ``@fuse``-decorated
  generator / async-generator function used to run its body AFTER the task scope
  had closed, so ``current_budget()`` was ``None`` inside the body and every
  wrapped call was an ungated pass-through.
* ``fix-unknown-on-unpriced-policy-silently-fails-open`` — an unrecognised
  ``on_unpriced`` value fell through to the ``warn-pass`` pass-through ($0.00
  estimate) instead of raising, silently disabling USD enforcement.
* ``fix-readme-latest-release-note-stale-at-v080`` — both README locales and
  ``web/site.json`` had no lockstep guard, so the README release note shipped one
  release behind the tag. Pinned by the README / site guards in
  ``tests/test_version.py`` (the version-lockstep home), not duplicated here.
* ``fix-cli-status-misstates-demo-ceiling`` — ``agentfuse status`` claimed the
  demo used the $5.00 default ceiling while ``agentfuse demo`` halts at $0.50.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from click.testing import CliRunner

import agentfuse
from agentfuse import Budget, Fuse
from agentfuse.cli import main
from agentfuse.exceptions import BudgetExceeded
from agentfuse.fuse import current_budget, fuse
from agentfuse.pricing import estimate_call

ROOT = Path(__file__).resolve().parents[1]
MESSAGES = [{"role": "user", "content": "run one step of the scan"}]


# --------------------------------------------------------------------------- #
# fix-fuse-decorator-bypassed-for-generator-functions
# --------------------------------------------------------------------------- #


def test_fuse_decorator_binds_budget_inside_sync_generator():
    seen: list[Budget | None] = []

    @fuse(ceiling_usd=2.0, name="gen")
    def stream():
        seen.append(current_budget())
        yield "a"
        seen.append(current_budget())
        yield "b"

    assert list(stream()) == ["a", "b"]
    assert len(seen) == 2
    for budget in seen:
        assert budget is not None, (
            "current_budget() must stay bound while a decorated generator body runs"
        )
        assert budget.ceiling_usd == pytest.approx(2.0)
    # The binding is restored once the generator is done.
    assert current_budget() is None


def test_fuse_decorator_binds_budget_inside_async_generator():
    seen: list[Budget | None] = []

    @fuse(max_spend_usd=3.0, name="agen")
    async def stream():
        seen.append(current_budget())
        yield "a"
        seen.append(current_budget())
        yield "b"

    async def _collect():
        return [chunk async for chunk in stream()]

    assert asyncio.run(_collect()) == ["a", "b"]
    assert len(seen) == 2
    for budget in seen:
        assert budget is not None, (
            "current_budget() must stay bound while a decorated async-generator "
            "body runs"
        )
        assert budget.ceiling_usd == pytest.approx(3.0)
    assert current_budget() is None


def test_fuse_decorated_generator_is_gated_before_spend():
    """The fuse must block the over-budget call made inside a decorated stream."""
    calls: list[int] = []

    def fake_real(*args, **kwargs):
        calls.append(1)
        return "sent"

    @fuse(ceiling_usd=0.000001)
    def stream():
        yield agentfuse.completion(
            model="gpt-4o",
            messages=MESSAGES,
            max_tokens=1000,
            real=fake_real,
        )

    with pytest.raises(BudgetExceeded):
        list(stream())
    assert calls == [], "the over-budget call must never reach the delegate"


def test_fuse_generator_does_not_leak_budget_between_chunks():
    """The budget is bound only while the body runs, not between yields."""

    @fuse(ceiling_usd=1.0)
    def stream():
        yield 1
        yield 2

    iterator = stream()
    assert current_budget() is None
    assert next(iterator) == 1
    assert current_budget() is None, (
        "the task budget must be restored before a chunk is handed to the caller"
    )
    assert list(iterator) == [2]


# --------------------------------------------------------------------------- #
# fix-unknown-on-unpriced-policy-silently-fails-open
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad_policy", ["fallbak", "", "BLOCK", "warn_pass"])
def test_budget_rejects_unknown_on_unpriced_policy(bad_policy):
    with pytest.raises(ValueError, match="on_unpriced"):
        Budget(ceiling_usd=1.0, on_unpriced=bad_policy)


def test_fuse_scope_rejects_unknown_on_unpriced_policy():
    with pytest.raises(ValueError, match="on_unpriced"):
        with Fuse(max_spend_usd=1.0, on_unpriced="fallbak"):
            pass  # pragma: no cover - configuration fails before the body


def test_estimate_call_rejects_unknown_on_unpriced_policy():
    with pytest.raises(ValueError, match="on_unpriced"):
        estimate_call("gpt-4o", MESSAGES, on_unpriced="fallbak")


def test_valid_on_unpriced_policies_still_accepted():
    for policy in ("block", "fallback", "warn-pass"):
        budget = Budget(ceiling_usd=1.0, on_unpriced=policy)
        assert budget.on_unpriced == policy


# --------------------------------------------------------------------------- #
# fix-cli-status-misstates-demo-ceiling
# --------------------------------------------------------------------------- #


def test_cli_status_reports_the_ceiling_the_demo_actually_uses():
    status_out = CliRunner().invoke(main, ["status"]).output
    assert "demo ceiling : $0.50" in status_out, (
        f"`agentfuse status` must report the demo's real default ceiling; got:\n"
        f"{status_out}"
    )
    assert "$5.00" not in status_out, (
        "no code path uses a $5.00 per-task default; the status line must not "
        "invent one"
    )

    demo_out = CliRunner().invoke(main, ["demo"]).output
    assert "per-task ceiling $0.50" in demo_out, (
        f"`agentfuse demo` must still default to $0.50; got:\n{demo_out}"
    )
