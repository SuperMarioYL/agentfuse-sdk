"""Cost estimation for AgentFuse's pre-call gate and post-call commit.

Two jobs live here:

* :func:`estimate_prompt_cost` — a *conservative upper-bound* estimate of what a
  call will cost, computed **before** the call is sent. It counts the prompt
  tokens and assumes the completion runs all the way to ``max_tokens`` (or a sane
  default), then prices both halves from LiteLLM's per-model cost table. The gate
  in :mod:`agentfuse.budget` compares this estimate against the remaining budget.
* :func:`actual_cost` — the *real* USD spend read back from a completed response's
  ``Usage`` (prompt/completion tokens), used to commit confirmed spend after the
  call returns.

Pricing data and token counting come from LiteLLM (``litellm.model_cost``,
``litellm.token_counter``, ``litellm.cost_per_token``, ``litellm.completion_cost``)
with tiktoken as a fallback token counter.

**Unpriced models.** When a model is missing from ``litellm.model_cost`` the fuse
cannot price the call. Returning ``0.0`` (the v0.1 behaviour) silently disables
the circuit-breaker exactly when runaway risk is highest — on self-hosted / custom
models that are *not* in the table. So v0.2 fails closed by default
(``on_unpriced='block'`` → raise :class:`~agentfuse.exceptions.UnpricedModelError`).
Callers can opt into ``'fallback'`` (price at a conservative per-token rate) or
``'warn-pass'`` (the old pass-through: estimate ``0.0`` and log a warning).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal, Mapping, Sequence

import litellm

from agentfuse.budget import validate_on_unpriced
from agentfuse.exceptions import UnpricedModelError

logger = logging.getLogger("agentfuse.pricing")

# When a caller does not cap completion length we still need a finite upper bound
# for the pre-call estimate. Real streamed completions routinely run 4k-16k
# tokens on modern frontier models, so the v0.1-v0.4 default of 1024 was NOT an
# upper bound: the pre-call gate passed on the small estimate and the post-call
# commit of the real (larger) usage jumped the ledger past the ceiling with no
# retroactive trip — the fuse only gates the NEXT call, which for a one-shot
# streamed task never comes. The floor is now 8192, and when
# ``litellm.model_cost`` carries a model-specific ``max_output_tokens`` that is
# larger, that genuine cap is preferred (see :func:`_model_max_output_tokens`),
# so the estimate is an actual upper bound for typical streamed completions.
DEFAULT_MAX_COMPLETION_TOKENS = 8192

# Policy for a model that is not in litellm.model_cost.
OnUnpriced = Literal["block", "fallback", "warn-pass"]
DEFAULT_ON_UNPRICED: OnUnpriced = "block"

# Conservative per-token USD rate used by the ``'fallback'`` policy when a model
# is unpriced. Deliberately high (~frontier-model output pricing) so an unpriced
# call is over-, never under-, estimated — better to trip early than to overshoot.
FALLBACK_USD_PER_TOKEN = 1.5e-5


def _model_prices(model: str) -> tuple[float, float] | None:
    """Return ``(input_cost_per_token, output_cost_per_token)`` for ``model``.

    Returns ``None`` when the model is not present in ``litellm.model_cost`` so
    callers can fall back to a zero estimate instead of raising.
    """
    entry: Mapping[str, Any] | None = litellm.model_cost.get(model)
    if not entry:
        return None
    in_cost = entry.get("input_cost_per_token")
    out_cost = entry.get("output_cost_per_token")
    if in_cost is None and out_cost is None:
        return None
    return float(in_cost or 0.0), float(out_cost or 0.0)


def _model_max_output_tokens(model: str) -> int | None:
    """Return the model's own ``max_output_tokens`` from ``litellm.model_cost``.

    Used as a model-aware upper bound on completion length when the caller omits
    ``max_tokens`` (the common case for streamed agent calls). Returns ``None``
    when the model is unpriced or the field is absent / non-positive, so the
    caller falls back to :data:`DEFAULT_MAX_COMPLETION_TOKENS` as the floor.
    """
    entry: Mapping[str, Any] | None = litellm.model_cost.get(model)
    if not entry:
        return None
    cap = entry.get("max_output_tokens")
    if cap is None:
        return None
    try:
        n = int(cap)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def count_prompt_tokens(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> int:
    """Count prompt tokens for ``messages`` (and ``tools``) under ``model``.

    ``tools`` is the call's tool/function schema payload. LiteLLM serialises it
    into the prompt, so it is part of the billed prompt and must be counted or
    the "upper bound" is not a bound at all — a large schema payload can dwarf
    the messages (v0.11.0 fix-precall-estimate-ignores-tools-payload).

    Prefers ``litellm.token_counter`` (provider-aware via LiteLLM's normalization);
    falls back to a tiktoken ``cl100k_base`` encode of the concatenated message
    text plus the serialized tools, and finally to a crude character heuristic so
    this never raises.
    """
    msg_list = [dict(m) for m in messages]
    tool_list = [dict(t) for t in tools] if tools else None
    try:
        return int(
            litellm.token_counter(
                model=model, messages=msg_list, tools=tool_list or None
            )
        )
    except Exception as exc:  # noqa: BLE001 - never let counting crash the gate
        logger.debug("litellm.token_counter failed for %s: %s; using tiktoken", model, exc)

    text = " ".join(str(m.get("content", "")) for m in msg_list)
    if tool_list:
        # Keep the tiktoken/char fallback an upper bound too: the schemas ship
        # in the prompt even though litellm's counter could not price them.
        text = f"{text} {json.dumps(tool_list, ensure_ascii=False)}"
    try:
        import tiktoken

        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception as exc:  # noqa: BLE001
        logger.debug("tiktoken counting failed for %s: %s; using char heuristic", model, exc)
        # ~4 chars per token is the usual rough rule of thumb.
        return max(1, len(text) // 4)


def estimate_call(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    max_tokens: int | None = None,
    *,
    n: int = 1,
    tools: Sequence[Mapping[str, Any]] | None = None,
    on_unpriced: OnUnpriced = DEFAULT_ON_UNPRICED,
) -> tuple[float, int]:
    """Estimate ``(usd_upper_bound, token_upper_bound)`` for one call, pre-send.

    The token bound is ``prompt_tokens`` (messages **and** the ``tools`` schema
    payload — both are part of the billed prompt) plus a worst-case completion of
    ``max_tokens`` (or :data:`DEFAULT_MAX_COMPLETION_TOKENS`) **per choice** —
    ``n`` (the OpenAI/litellm choices parameter) multiplies the completion half,
    since ``max_tokens`` applies per choice and an ``n``-choice call bills up to
    ``n x max_tokens`` completion tokens (v0.9.0
    ``fix-precall-estimate-ignores-n-choices``; ``n`` floors at 1 and the
    n=1 / omitted-n estimate is bit-identical to v0.8.0). The USD bound
    prices both halves from ``litellm.model_cost``.

    ``tools`` was ignored before v0.11.0
    (``fix-precall-estimate-ignores-tools-payload``): a tools-using call was
    priced on its messages alone, so a large schema payload could make the
    "upper bound" smaller than the real prompt and admit a call that commits
    past the ceiling.

    When ``model`` is not in ``litellm.model_cost`` the behaviour is governed by
    ``on_unpriced``:

    * ``'block'`` (default) — raise :class:`~agentfuse.exceptions.UnpricedModelError`
      so the fuse fails closed instead of silently passing the call.
    * ``'fallback'`` — price every estimated token at
      :data:`FALLBACK_USD_PER_TOKEN` (a deliberately conservative rate).
    * ``'warn-pass'`` — log a warning and return ``(0.0, token_bound)`` (the v0.1
      pass-through; the USD gate cannot block this call).

    Any other value raises :class:`ValueError`: this branch used to be an implicit
    catch-all, so a mistyped policy silently selected the USD-unbounded
    ``warn-pass`` behaviour (v0.10.0
    fix-unknown-on-unpriced-policy-silently-fails-open).
    """
    policy = validate_on_unpriced(on_unpriced)
    n = max(1, int(n))
    prompt_tokens = count_prompt_tokens(model, messages, tools)
    if max_tokens is not None and max_tokens > 0:
        # Caller explicitly capped completion length — honour it (per choice).
        completion_tokens = int(max_tokens)
    else:
        # No caller cap: use a genuinely conservative upper bound. Prefer the
        # model's own max_output_tokens when litellm knows it and it is larger;
        # DEFAULT_MAX_COMPLETION_TOKENS (8192) is the floor fallback so the
        # estimate is an actual upper bound for typical streamed completions
        # (real ones run 4k-16k on frontier models — the old 1024 default was
        # not an upper bound and let streamed calls overshoot post-commit).
        model_cap = _model_max_output_tokens(model)
        completion_tokens = max(DEFAULT_MAX_COMPLETION_TOKENS, model_cap or 0)
    token_bound = prompt_tokens + completion_tokens * n

    prices = _model_prices(model)
    if prices is None:
        if policy == "block":
            raise UnpricedModelError(model)
        if policy == "fallback":
            logger.warning(
                "model %r not found in litellm.model_cost; pricing %d tokens at the "
                "conservative fallback rate ($%.2e/token) so the fuse still bounds it",
                model,
                token_bound,
                FALLBACK_USD_PER_TOKEN,
            )
            return float(token_bound * FALLBACK_USD_PER_TOKEN), token_bound
        # 'warn-pass' — the only policy left after validation.
        logger.warning(
            "model %r not found in litellm.model_cost; estimating $0.00 "
            "(on_unpriced='warn-pass' — the fuse cannot price this call and will "
            "not block it on USD)",
            model,
        )
        return 0.0, token_bound

    input_price, output_price = prices
    cost = prompt_tokens * input_price + completion_tokens * n * output_price
    return float(cost), token_bound


def estimate_prompt_cost(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    max_tokens: int | None = None,
    *,
    n: int = 1,
    tools: Sequence[Mapping[str, Any]] | None = None,
    on_unpriced: OnUnpriced = DEFAULT_ON_UNPRICED,
) -> float:
    """Estimate an **upper bound** on the USD cost of one call, before sending it.

    Thin wrapper over :func:`estimate_call` returning only the USD bound. See
    :func:`estimate_call` for the ``on_unpriced`` policy on models missing from
    ``litellm.model_cost``, the ``n`` (choices) factor on the completion half, and
    the ``tools`` schema payload counted as part of the prompt.
    """
    usd, _tokens = estimate_call(
        model, messages, max_tokens, n=n, tools=tools, on_unpriced=on_unpriced
    )
    return usd


def actual_cost(response: Any) -> float:
    """Return the real USD cost of a completed LiteLLM response.

    Prefers ``litellm.completion_cost(completion_response=...)``; falls back to
    pricing the response's ``Usage`` (prompt/completion tokens) via
    ``litellm.cost_per_token``. Returns ``0.0`` and warns if neither path can
    price the response, so post-call commit never crashes a finished task.
    """
    try:
        return float(litellm.completion_cost(completion_response=response))
    except Exception as exc:  # noqa: BLE001
        logger.debug("litellm.completion_cost failed: %s; pricing from Usage", exc)

    model = getattr(response, "model", None) or ""
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None

    if model and prompt_tokens is not None and completion_tokens is not None:
        try:
            prompt_cost, completion_cost = litellm.cost_per_token(
                model=model,
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
            )
            return float(prompt_cost) + float(completion_cost)
        except Exception as exc:  # noqa: BLE001
            logger.debug("litellm.cost_per_token failed for %s: %s", model, exc)

    logger.warning(
        "could not determine actual cost for response (model=%r); committing $0.00",
        model,
    )
    return 0.0


def actual_tokens(response: Any) -> int:
    """Return the real total token count of a completed LiteLLM response.

    Reads ``response.usage.total_tokens`` (falling back to
    ``prompt_tokens + completion_tokens``). Returns ``0`` when the response
    carries no usable usage, so post-call commit never crashes a finished task.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0
    total = getattr(usage, "total_tokens", None)
    if total is not None:
        try:
            return int(total)
        except (TypeError, ValueError):
            pass
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    try:
        return int(prompt or 0) + int(completion or 0)
    except (TypeError, ValueError):
        return 0


def resolve_commit_cost(
    response: Any, estimated_usd: float, estimated_tokens: int = 0
) -> tuple[float, int]:
    """Return the ``(usd, tokens)`` to commit for a finished call.

    Prefers the real cost / tokens read back from the response's ``Usage``
    (:func:`actual_cost` / :func:`actual_tokens`). But when ``actual_cost``
    cannot price the response — a model missing from ``litellm.model_cost``
    whose ``Usage`` still reports real tokens, the dominant case for
    self-hosted / open models via ollama / watsonx — it returns ``0.0``, so a
    naive commit would freeze the cumulative USD ledger at ``$0`` and the USD
    ceiling would never trip. That silently bypasses the fuse for the exact
    unpriced-model audience ``on_unpriced='fallback'`` was designed to bound
    (the pre-call gate conservatively reserves ``estimated_usd`` > 0, then the
    post-call commit of ``0.0`` throws it away). This is the USD-cost half of
    the same bug class the v0.6.0 ``fix-stream-meter-drops-token-estimate``
    milestone corrected on the streaming-no-usage path.

    When the real USD cost resolves to ``0.0`` but the call carried real usage
    (``tokens > 0``) and a non-zero pre-call estimate is available, fall back to
    the conservative ``estimated_usd`` so the USD ledger still advances and the
    ceiling holds (mirroring the no-usage estimate fallback in
    :mod:`agentfuse.stream`). The ``estimated_usd > 0`` guard preserves the
    ``on_unpriced='warn-pass'`` opt-out (its pre-call estimate is ``0.0``, so
    the USD fuse still cannot bound it — by design) and leaves genuinely-free
    priced models (estimate ``0.0``) committing ``0.0``.

    The last member of the same bug family (v0.9.0): a finished response that
    carries NO usage block at all (``response.usage`` absent — common for
    ollama / watsonx per the stream detector's docstring, and unpriceable for
    priced models too) makes ``actual_tokens`` return 0, so the ``tokens > 0``
    guard above never fired and the estimate was still discarded. Such a
    response is treated exactly like the streaming no-usage branch: commit the
    conservative pre-call estimate for BOTH ledgers — ``(estimated_usd,
    estimated_tokens)``. A usage block that is present but reports zero tokens
    still commits an honest ``(0.0, 0)``.
    """
    cost = actual_cost(response)
    tokens = actual_tokens(response)
    usage_present = getattr(response, "usage", None) is not None
    if cost == 0.0 and estimated_usd > 0.0 and (tokens > 0 or not usage_present):
        logger.warning(
            "could not price response (model=%r) for the post-call commit; "
            "committing the pre-call estimate $%.6f so the USD fuse still "
            "advances (mirrors the streaming no-usage fallback)",
            getattr(response, "model", None) or "",
            estimated_usd,
        )
        if tokens > 0:
            # Usage present but unpriceable: commit the real tokens.
            return float(estimated_usd), tokens
        # No usage block at all: commit the pre-call token estimate too, so the
        # cumulative token fuse still advances (mirrors the streaming fallback).
        return float(estimated_usd), int(estimated_tokens)
    return cost, tokens
