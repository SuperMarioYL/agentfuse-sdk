"""The enforcement layer + ergonomic public API.

This module binds a per-task :class:`~agentfuse.budget.Budget` to the current
execution context (a :mod:`contextvars` slot, so it is async- and thread-safe)
and exposes the surfaces an agent author actually touches:

* :func:`task` — a context manager (``with task(ceiling_usd=5.0): ...``) that
  scopes an active budget for every gated LLM call made inside it.
* :class:`Fuse` — the public name used in the plan's two-line quickstart
  (``with Fuse(max_spend_usd=5.0): ...``). It is a thin alias over :func:`task`.
* :func:`fuse` / :func:`fused` — a decorator (``@fuse(ceiling_usd=5.0)``) that
  wraps a function so every gated call made while it runs is bound to a fresh
  per-call budget.
* :func:`current_budget` — the active :class:`Budget`, or ``None`` outside a task.
* :func:`gate` — the core pre-call check. It estimates the call's upper-bound
  cost, asks the active budget whether that would cross the ceiling, prints the
  user-facing ``🔌 FUSE TRIPPED`` banner if so, then re-raises
  :class:`~agentfuse.exceptions.BudgetExceeded` — *before* the call is ever
  delegated to ``litellm``.

The actual ``litellm.completion`` wrapping that calls :func:`gate` lives in
:mod:`agentfuse.wrap`; this module owns the budget binding and the trip path.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import sys
import warnings
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping, Sequence, TypeVar

from agentfuse.budget import Budget, Reservation, TripCallback
from agentfuse.exceptions import BudgetExceeded
from agentfuse.pricing import estimate_call, resolve_commit_cost

# The active per-task budget for the current context (thread/async-local).
_ACTIVE_BUDGET: contextvars.ContextVar[Budget | None] = contextvars.ContextVar(
    "agentfuse_active_budget", default=None
)

F = TypeVar("F", bound=Callable[..., Any])

# The banner printed on the user-facing trip path. The emoji belongs here (the
# moment a human sees the fuse blow), per the plan's §1/§5 demo script.
TRIP_BANNER = "🔌 FUSE TRIPPED"


def current_budget() -> Budget | None:
    """Return the :class:`Budget` bound to the current context, or ``None``.

    Outside any :func:`task` / :class:`Fuse` / :func:`fuse` scope this is
    ``None``, which the wrapper treats as "no fuse installed — pass the call
    straight through, ungated".
    """
    return _ACTIVE_BUDGET.get()


def _print_trip_banner(err: BudgetExceeded) -> None:
    """Print the human-facing ``🔌 FUSE TRIPPED`` banner for a tripped fuse.

    Composed from the exception's structured fields (not its message, which would
    duplicate the "FUSE TRIPPED" text) so the emoji-led banner reads cleanly. The
    body varies by which ceiling tripped (cumulative USD, token, or per-call cap)
    and names the in-flight reserve when one exists, because the trip condition
    includes it: the next call's estimate alone may be well inside the ceiling
    (v0.11.0 fix-trip-verdict-omits-inflight-reservation).
    """
    if err.limit_kind == "single_call":
        body = (
            f"call blocked: est. +${err.would_spend:.2f} exceeds the "
            f"${err.ceiling:.2f} per-call ceiling (call not sent)"
        )
    elif err.limit_kind == "tokens":
        spent_t = err.spent_tokens or 0
        ceiling_t = err.ceiling_tokens or 0
        would_t = err.would_spend_tokens or 0
        pending_t = err.pending_tokens or 0
        inflight = (
            f" ({pending_t:,} of them reserved by in-flight calls)"
            if pending_t > 0
            else ""
        )
        body = (
            f"task halted at {spent_t:,} / {ceiling_t:,} tokens{inflight} "
            f"(next call est. +{would_t:,} tokens would cross it; call not sent)"
        )
    else:
        inflight = (
            f" (${err.pending_usd:.2f} of it reserved by in-flight calls)"
            if err.pending_usd > 0
            else ""
        )
        body = (
            f"task halted at ${err.spent:.2f} / ${err.ceiling:.2f} ceiling{inflight} "
            f"(next call est. +${err.would_spend:.2f} would cross it; call not sent)"
        )
    print(f"\n{TRIP_BANNER} — {body}", file=sys.stderr, flush=True)


def gate(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int | None = None,
    n: int = 1,
    tools: Sequence[Mapping[str, Any]] | None = None,
    budget: Budget | None = None,
) -> float:
    """Pre-call admission check for one LLM call. Raise before any spend.

    Estimates an upper bound on the call's USD cost
    (:func:`~agentfuse.pricing.estimate_prompt_cost`), then asks ``budget``
    (defaulting to the active per-task budget) whether committing that estimate
    would cross the ceiling. If it would, prints the ``🔌 FUSE TRIPPED`` banner
    and raises :class:`~agentfuse.exceptions.BudgetExceeded` — *before* the call
    is delegated to ``litellm``, so the over-budget call is never sent.

    ``n`` (the OpenAI/litellm choices parameter) multiplies the completion half
    of the estimate so the bound stays a true upper bound for n>1 calls;
    ``tools`` (the call's tool schemas) is counted as part of the prompt, since
    LiteLLM serialises it into the billed prompt.

    Returns the estimated upper-bound cost (USD) when the call is allowed, so the
    caller can log it. Returns ``0.0`` and gates nothing when there is no active
    budget (the fuse is a no-op outside a task scope).
    """
    active = budget if budget is not None else current_budget()
    if active is None:
        # No fuse installed for this context: do not gate, do not estimate-block.
        return 0.0

    estimate, est_tokens = estimate_call(
        model,
        messages,
        max_tokens=max_tokens,
        n=n,
        tools=tools,
        on_unpriced=getattr(active, "on_unpriced", "block"),
    )
    try:
        # raises BudgetExceeded if it would cross the USD / token / per-call ceiling
        active.check(estimate, est_tokens)
    except BudgetExceeded as err:
        _print_trip_banner(err)
        raise
    return estimate


def gate_with_reservation(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int | None = None,
    n: int = 1,
    tools: Sequence[Mapping[str, Any]] | None = None,
    budget: Budget | None = None,
) -> tuple[float, Reservation | None]:
    """Pre-call admission + reservation (the v0.5.0 race-free gate).

    Like :func:`gate` but **reserves** the estimate against the budget's pending
    balance (:meth:`Budget.reserve`) and returns the :class:`Reservation` handle
    alongside the estimate, so the caller can thread it to :func:`commit_actual`
    (on success — releases the reservation and commits the real cost) or
    :meth:`Budget.release` (on the error path — releases without committing).
    This makes the gate atomic across the awaited LLM call: a concurrent caller
    that gates while this call is still in-flight sees the reserved amount in
    the budget's pending balance and cannot also pass, so concurrent fan-out
    (``asyncio.gather`` of ``acompletion`` calls) cannot overshoot the ceiling
    (the v0.5.0 fix-budget-check-commit-race fix).

    Returns ``(0.0, None)`` when there is no active budget (the fuse is a no-op
    outside a task scope — pass-through). Raises :class:`BudgetExceeded` (after
    the trip banner) when the estimate would cross the ceiling, reserving
    nothing.

    :func:`gate` (the float-returning peek) is kept for backward compatibility
    and for callers that only want a side-effect-free peek at the gate state;
    the litellm wrapper (:mod:`agentfuse.wrap`) uses this reserving variant so
    its check→await→commit path is race-free.
    """
    active = budget if budget is not None else current_budget()
    if active is None:
        # No fuse installed for this context: do not gate, do not reserve.
        return 0.0, None

    estimate, est_tokens = estimate_call(
        model,
        messages,
        max_tokens=max_tokens,
        n=n,
        tools=tools,
        on_unpriced=getattr(active, "on_unpriced", "block"),
    )
    try:
        # raises BudgetExceeded (reserving nothing) if it would cross a ceiling
        reservation = active.reserve(estimate, est_tokens)
    except BudgetExceeded as err:
        _print_trip_banner(err)
        raise
    return estimate, reservation


def commit_actual(
    response: Any,
    *,
    budget: Budget | None = None,
    reservation: Reservation | None = None,
) -> float:
    """Post-call metering: add the real cost of ``response`` to the ledger.

    Reads the confirmed USD cost from the response's ``Usage``
    (:func:`~agentfuse.pricing.actual_cost`) and commits it to ``budget``
    (defaulting to the active per-task budget). When a ``reservation`` handle
    from :func:`gate_with_reservation` is supplied, it is released atomically
    with the real-cost commit (the v0.5.0 race-free path: the pending estimate
    is settled alongside the confirmed spend so concurrent callers stop seeing
    it as in-flight). Returns the committed amount, or ``0.0`` when there is no
    active budget.

    When the real USD cost cannot be resolved (an unpriced model whose
    ``Usage`` still reports real tokens), the pre-call ``estimated_usd``
    (carried on the reservation) is committed instead so the cumulative USD
    ledger still advances and the ceiling holds — mirroring the streaming
    no-usage fallback and closing the v0.8.0 ``on_unpriced='fallback'``
    USD-bypass gap.
    """
    active = budget if budget is not None else current_budget()
    if active is None:
        return 0.0
    estimated_usd = reservation.estimated_usd if reservation is not None else 0.0
    # Thread the pre-call token estimate too so the no-usage fallback in
    # resolve_commit_cost can commit a non-zero token bound (mirroring the
    # streaming no-usage fallback) and the cumulative token fuse still advances.
    estimated_tokens = reservation.estimated_tokens if reservation is not None else 0
    cost, tokens = resolve_commit_cost(response, estimated_usd, estimated_tokens)
    active.commit(cost, tokens, reservation=reservation)
    return cost


@contextmanager
def task(
    ceiling_usd: float,
    name: str = "task",
    *,
    ceiling_tokens: int | None = None,
    single_call_ceiling: float | None = None,
    on_unpriced: str = "block",
    on_trip: TripCallback | None = None,
) -> Iterator[Budget]:
    """Scope a per-task spend ceiling for every gated call made inside the block.

    Binds a fresh :class:`Budget` to the current context for the duration of the
    ``with`` block, then restores the previous binding on exit (so tasks can
    nest). Yields the :class:`Budget` so the caller can inspect ``.spent`` /
    ``.snapshot()`` afterwards::

        with task(ceiling_usd=5.0, name="nightly-scan") as budget:
            run_my_agent()        # every wrapped LLM call is gated
        print(budget.snapshot())  # what the task actually spent

    Args:
        ceiling_usd: Hard USD ceiling for this task (finite, > 0).
        name: Human label shown in the ledger / CLI / trip banner.
        ceiling_tokens: Optional cumulative token ceiling (first-to-trip wins
            against the USD ceiling).
        single_call_ceiling: Optional per-call USD hard cap.
        on_unpriced: Policy for models missing from ``litellm.model_cost`` —
            ``'block'`` (default, fail closed), ``'fallback'`` (conservative
            estimate), or ``'warn-pass'`` (v0.1 pass-through).
        on_trip: Optional callback invoked with the :class:`BudgetExceeded` the
            fuse is *about* to raise, before the over-budget call is sent (v0.4.0).
            Fail-soft — see :class:`~agentfuse.budget.Budget`. Use it to push the
            trip event into your own webhook / audit DB / metric counter
            in-process, ahead of the AgentFuse Cloud ``report_to=`` hook.
    """
    budget = Budget(
        ceiling_usd=ceiling_usd,
        name=name,
        ceiling_tokens=ceiling_tokens,
        single_call_ceiling=single_call_ceiling,
        on_unpriced=on_unpriced,
        on_trip=on_trip,
    )
    token = _ACTIVE_BUDGET.set(budget)
    try:
        yield budget
    finally:
        _ACTIVE_BUDGET.reset(token)


class Fuse:
    """Context manager form of :func:`task`, named per the plan's quickstart.

    ``with Fuse(max_spend_usd=5.0): run_my_agent()`` is the two-line integration
    from §1 of the MVP plan. ``max_spend_usd`` is the public keyword; it maps to
    a per-task :class:`Budget` ceiling. The bound budget is exposed as
    :attr:`budget` once the block is entered.

    Optional guardrails: ``max_total_tokens`` adds a **cumulative whole-task**
    token ceiling (trips against the USD ceiling, first-to-trip wins);
    ``single_call_ceiling`` adds a per-call USD hard cap so one oversized prompt
    cannot blow the whole budget in one shot; ``on_unpriced`` controls behaviour
    on models missing from the price table (``'block'`` default, ``'fallback'``,
    or ``'warn-pass'``); ``on_trip`` (v0.4.0) is a fail-soft callback invoked with
    the :class:`BudgetExceeded` right before the over-budget call is blocked, so
    an operator can wire the trip event into their own webhook / audit DB /
    metric counter in-process (the eventual ``report_to="cloud"`` upload hook is
    a thin ``on_trip`` wired to the hosted endpoint).

    .. note::
        ``max_total_tokens`` is the **cumulative task ceiling**, deliberately NOT
        named ``max_tokens``. In the LLM ecosystem ``max_tokens`` means the
        *per-call completion length* (the value you pass to
        ``litellm.completion(max_tokens=...)``), which AgentFuse reads off each
        wrapped call for its pre-call estimate. Conflating the two — as the old
        ``Fuse(max_tokens=...)`` keyword did — silently capped the *whole task*
        at what users meant as a *single call's* completion length, tripping the
        fuse after roughly one call. ``max_tokens`` is still accepted as a
        deprecated alias for one release (it emits a :class:`DeprecationWarning`
        and still maps to the cumulative ceiling) so existing code keeps working.
    """

    def __init__(
        self,
        max_spend_usd: float,
        name: str = "task",
        *,
        max_total_tokens: int | None = None,
        max_tokens: int | None = None,
        single_call_ceiling: float | None = None,
        on_unpriced: str = "block",
        on_trip: TripCallback | None = None,
    ) -> None:
        if max_tokens is not None:
            warnings.warn(
                "Fuse(max_tokens=...) is deprecated and will be removed in a future "
                "release: the name collides with the per-call completion-length "
                "`max_tokens`, but on Fuse it sets the CUMULATIVE whole-task token "
                "ceiling. Use Fuse(max_total_tokens=...) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if max_total_tokens is None:
                max_total_tokens = max_tokens
            elif max_total_tokens != max_tokens:
                raise ValueError(
                    "pass either max_total_tokens or the deprecated max_tokens, not "
                    "both with different values"
                )
        self.max_spend_usd = max_spend_usd
        self.name = name
        self.max_total_tokens = max_total_tokens
        self.single_call_ceiling = single_call_ceiling
        self.on_unpriced = on_unpriced
        self.on_trip = on_trip
        self.budget: Budget | None = None
        self._cm: Iterator[Budget] | None = None

    @property
    def max_tokens(self) -> int | None:
        """Deprecated alias for :attr:`max_total_tokens` (the cumulative ceiling)."""
        return self.max_total_tokens

    def __enter__(self) -> Budget:
        self._cm = task(
            self.max_spend_usd,
            name=self.name,
            ceiling_tokens=self.max_total_tokens,
            single_call_ceiling=self.single_call_ceiling,
            on_unpriced=self.on_unpriced,
            on_trip=self.on_trip,
        )
        self.budget = self._cm.__enter__()  # type: ignore[attr-defined]
        return self.budget

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        assert self._cm is not None
        return bool(self._cm.__exit__(exc_type, exc, tb))  # type: ignore[attr-defined]


def fuse(
    ceiling_usd: float | None = None,
    *,
    max_spend_usd: float | None = None,
    name: str | None = None,
    ceiling_tokens: int | None = None,
    single_call_ceiling: float | None = None,
    on_unpriced: str = "block",
    on_trip: TripCallback | None = None,
) -> Callable[[F], F]:
    """Decorator binding a per-call spend ceiling to a function.

    Every gated LLM call made while the decorated function runs is scoped to a
    fresh :class:`Budget`. Accepts either ``ceiling_usd`` or the quickstart alias
    ``max_spend_usd``::

        @fuse(ceiling_usd=5.0)
        def run_agent():
            ...

    Optional ``ceiling_tokens`` / ``single_call_ceiling`` / ``on_unpriced`` carry
    the same meaning as on :func:`task` / :class:`Fuse`. ``on_trip`` (v0.4.0) is
    a fail-soft callback invoked with the :class:`BudgetExceeded` right before the
    over-budget call is blocked. The decorated function's name is used as the
    budget label unless ``name`` is given.

    Plain functions, coroutine functions, and (since v0.10.0) generator /
    async-generator functions are all supported: for the generator forms the
    budget stays bound while the body runs (across each iteration step), so a
    streamed call made inside the body is still gated instead of silently
    running outside the task scope.
    """
    resolved = ceiling_usd if ceiling_usd is not None else max_spend_usd
    if resolved is None:
        raise TypeError("fuse() requires ceiling_usd (or max_spend_usd)")
    limit = float(resolved)

    def decorator(func: F) -> F:
        task_name = name or getattr(func, "__name__", "task")

        def _new_budget() -> Budget:
            return Budget(
                ceiling_usd=limit,
                name=task_name,
                ceiling_tokens=ceiling_tokens,
                single_call_ceiling=single_call_ceiling,
                on_unpriced=on_unpriced,
                on_trip=on_trip,
            )

        if inspect.isasyncgenfunction(func):
            # Async-generator path (v0.10.0
            # fix-fuse-decorator-bypassed-for-generator-functions): a generator
            # body starts only when the caller iterates, which is AFTER any
            # `with task(...)` in a plain wrapper would have exited and reset the
            # ContextVar — so the old sync path left current_budget() None inside
            # the body and every streamed call ran ungated. Bind ONE budget per
            # invocation and keep it bound only while a step of the body runs, so
            # the body is gated and the binding is restored before each chunk is
            # handed back to the caller (no leak between chunks).
            @functools.wraps(func)
            async def wrapper(*args: Any, **kwargs: Any) -> Any:  # noqa: F811
                agen = func(*args, **kwargs)
                budget = _new_budget()
                while True:
                    token = _ACTIVE_BUDGET.set(budget)
                    try:
                        chunk = await agen.__anext__()
                    except StopAsyncIteration:
                        return
                    finally:
                        _ACTIVE_BUDGET.reset(token)
                    yield chunk

            return wrapper  # type: ignore[return-value]

        if inspect.isgeneratorfunction(func):
            # Sync-generator path: same reasoning as the async variant above.
            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:  # noqa: F811
                gen = func(*args, **kwargs)
                budget = _new_budget()
                while True:
                    token = _ACTIVE_BUDGET.set(budget)
                    try:
                        chunk = next(gen)
                    except StopIteration:
                        return
                    finally:
                        _ACTIVE_BUDGET.reset(token)
                    yield chunk

            return wrapper  # type: ignore[return-value]

        if inspect.iscoroutinefunction(func):
            # Async path (v0.5.0 fix-async-decorator-bypasses-fuse): await the
            # coroutine INSIDE the with-task block so the per-task Budget stays
            # bound while the async body actually runs. The old sync wrapper
            # returned the coroutine object without starting the body, then the
            # with-task block exited (resetting the contextvar) BEFORE the caller
            # ever `await`ed it — so current_budget() was None inside the async
            # body and acompletion took the no-budget pass-through path, silently
            # disabling the fuse for every decorated async function.
            @functools.wraps(func)
            async def wrapper(*args: Any, **kwargs: Any) -> Any:
                with task(
                    limit,
                    name=task_name,
                    ceiling_tokens=ceiling_tokens,
                    single_call_ceiling=single_call_ceiling,
                    on_unpriced=on_unpriced,
                    on_trip=on_trip,
                ):
                    return await func(*args, **kwargs)

            return wrapper  # type: ignore[return-value]

        # Sync path — unchanged.
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:  # noqa: F811
            with task(
                limit,
                name=task_name,
                ceiling_tokens=ceiling_tokens,
                single_call_ceiling=single_call_ceiling,
                on_unpriced=on_unpriced,
                on_trip=on_trip,
            ):
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


# Alias matching the plan's `@fused(...)` spelling.
fused = fuse


__all__ = [
    "Fuse",
    "task",
    "fuse",
    "fused",
    "gate",
    "gate_with_reservation",
    "commit_actual",
    "current_budget",
    "TRIP_BANNER",
]
