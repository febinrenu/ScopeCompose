"""The single entry point for every LLM call in the project.

No module may call a provider SDK directly. Going through here is what
guarantees three things that are individually easy to skip and collectively
decide whether the budget discipline works:

1. **Caching.** The second run of any script is free.
2. **Cost logging.** Every call is attributed to a pipeline step.
3. **Tier indirection.** Code asks for ``Tier.BULK``; ``config/models.yaml``
   decides which model that is.

Usage::

    from api_budget import complete, Tier

    result = complete(
        messages=[{"role": "user", "content": prompt}],
        tier=Tier.BULK,
        step="a2_stage2_detection",
    )
    print(result.text, result.cached)
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

import settings
from api_budget.backends import (
    Backend,
    BackendError,
    MockBackend,
    OpenAICompatibleBackend,
    RateLimitError,
    TruncatedResponseError,
)
from api_budget.cache import RequestCache, request_key
from api_budget.costlog import CostLog
from api_budget.spend import BudgetExhausted, SpendGuard, openrouter_usage  # noqa: F401  (re-exported)


class Tier(str, Enum):
    """Logical model tiers. Never name a concrete model in a module."""

    BULK = "BULK"
    """High volume, low difficulty. Stage-2 detection, descriptor extraction,
    counterfactual question generation, candidate-condition proposal."""

    JUDGE = "JUDGE"
    """Load-bearing. The PR/SR/HCR/SCR metric judge and final scoped-answer
    generation. Validated against human labels before its numbers are trusted."""

    LONG_CONTEXT = "LONG_CONTEXT"
    """The structured long-context baseline -- the decisive experiment.
    Read README section 5 before interpreting anything it produces."""

    SECOND_BACKBONE = "SECOND_BACKBONE"
    """Robustness ablation. Must be a different model family from JUDGE."""

    # -- v7 tiers: evaluated systems vs evaluation-only models ---------------- #
    # A model that is EVALUATED as a system must never also score, screen or
    # annotate the data it is evaluated on. Keeping the two groups in separate
    # tiers makes that separation checkable instead of a convention.

    BACKBONE_PRIMARY = "BACKBONE_PRIMARY"
    """Evaluated: the primary backbone of the confirmatory cells. Pinned (no
    fallback), reasoning setting frozen at gate G1."""

    BACKBONE_LOCAL = "BACKBONE_LOCAL"
    """Evaluated: the second, local backbone. Free and unlimited; runs the full
    matrix and doubles as the no-API reproduction path."""

    READER = "READER"
    """Evaluation-only: reads one system answer plus one persona and says what
    outcome holds for that person (case-complete accuracy). Local, pinned."""

    EVAL = "EVAL"
    """Evaluation-only: mining verifier, context screener, branch pre-annotator
    and claim judge. Never evaluated as a system. Pinned."""

    # -- condition-loss study (November 2026) --------------------------------- #
    # Every model the study evaluates, one tier each, all pinned. Scoring is
    # the benchmark's own deterministic script, so no tier here ever grades.

    STUDY_QWEN7B = "STUDY_QWEN7B"
    """Local Qwen2.5-7B-Instruct (Q4_K_M). Runs the full matrix."""

    STUDY_LLAMA8B = "STUDY_LLAMA8B"
    """Local Llama-3.1-8B-Instruct (Q4_K_M). Runs the full matrix."""

    STUDY_QWEN7B_Q8 = "STUDY_QWEN7B_Q8"
    STUDY_LLAMA8B_Q8 = "STUDY_LLAMA8B_Q8"
    """The two local models at 8-bit (Q8_0), same server and settings: the quantisation control."""

    STUDY_QWEN3B = "STUDY_QWEN3B"
    STUDY_QWEN3B_Q8 = "STUDY_QWEN3B_Q8"
    STUDY_QWEN3B_FP16 = "STUDY_QWEN3B_FP16"
    STUDY_QWEN14B = "STUDY_QWEN14B"
    """Qwen2.5-Instruct at 3B (Q4_K_M, Q8_0, FP16) and 14B (Q4_K_M): the size and precision ladder."""

    STUDY_OSS20B = "STUDY_OSS20B"
    """Hosted gpt-oss-20b. Replication on a subsample."""

    STUDY_QWEN27B = "STUDY_QWEN27B"
    """Hosted Qwen 27B. Replication on a subsample."""

    STUDY_OSS120B = "STUDY_OSS120B"
    """Hosted gpt-oss-120b. Replication on a subsample."""

    STUDY_GEMMA31B = "STUDY_GEMMA31B"
    """Hosted Gemma-4-31B (NVIDIA). Replication on a subsample."""

    STUDY_MISTRAL4 = "STUDY_MISTRAL4"
    """Hosted Mistral-Large-4 (NVIDIA). Replication on a subsample."""

    STUDY_NEMOTRON = "STUDY_NEMOTRON"
    STUDY_NEMOTRON_NV2 = "STUDY_NEMOTRON_NV2"
    """Hosted Nemotron-3-Ultra (550B MoE, 55B active), thinking off, on either NVIDIA key."""
    STUDY_NEMOTRON_OR = "STUDY_NEMOTRON_OR"
    """The same weights through OpenRouter, pinned to one bf16 host, after NVIDIA withdrew the model."""
    STUDY_NEMOTRON_KT = "STUDY_NEMOTRON_KT"
    """The same weights through OpenRouter on KT's NVFP4 endpoint only, once the bf16 host had stopped
    serving it; under the key's spending cap."""

    STUDY_OSS20B_NV2 = "STUDY_OSS20B_NV2"
    STUDY_GEMMA31B_NV2 = "STUDY_GEMMA31B_NV2"
    STUDY_GEMMA31B_GG = "STUDY_GEMMA31B_GG"
    STUDY_MISTRAL4_NV2 = "STUDY_MISTRAL4_NV2"
    """The hosted study models through the standby NVIDIA key."""

    # Other providers serving the *same weights* as a study tier. Used only when the primary
    # provider's quota is spent; every answer records which one served it.
    STUDY_OSS20B_NV = "STUDY_OSS20B_NV"
    """gpt-oss-20b on NVIDIA's API."""

    STUDY_OSS20B_OC = "STUDY_OSS20B_OC"
    """gpt-oss-20b on Ollama's cloud."""

    STUDY_OSS120B_OC = "STUDY_OSS120B_OC"
    """gpt-oss-120b on Ollama's cloud."""


class TierNotConfigured(RuntimeError):
    """A tier has no model assigned yet."""


@dataclass(frozen=True)
class CompletionResult:
    text: str
    model: str
    provider: str
    tier: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    fell_back: bool
    latency_s: float
    cost_usd: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def json(self) -> Any:
        """Parse the response as JSON.

        Raises a clear error rather than a bare JSONDecodeError, because a
        model returning prose where JSON was requested is a prompt problem and
        the message should say so.
        """
        try:
            return json.loads(self.text)
        except json.JSONDecodeError as exc:
            snippet = self.text[:200].replace("\n", " ")
            raise ValueError(
                f"expected JSON from {self.model} but got: {snippet!r}"
            ) from exc


#: The longest a single retry will wait on a provider's own "try again in" hint.
MAX_RETRY_AFTER = 75.0
_RETRY_AFTER = re.compile(r"try again in\s+(?:(\d+)m)?\s*(\d+(?:\.\d+)?)\s*(ms|s)\b", re.IGNORECASE)


def retry_after_seconds(message: str) -> float | None:
    """Seconds a provider asks us to wait ("try again in 6.4575s", "360ms", "1m5.2s"), or ``None``."""
    m = _RETRY_AFTER.search(message or "")
    if not m:
        return None
    minutes, value, unit = m.groups()
    return float(minutes or 0) * 60 + float(value) / (1000.0 if unit.lower() == "ms" else 1.0)


class LLMClient:
    """Cached, logged, tier-routed LLM client."""

    def __init__(
        self,
        *,
        cache: RequestCache | None = None,
        cost_log: CostLog | None = None,
        backend_override: Backend | None = None,
        max_retries: int = 4,
        base_backoff: float = 1.0,
        seed: int = 0,
        spend_guards: dict[str, tuple[SpendGuard, float, float]] | None = None,
    ):
        self.cache = cache if cache is not None else RequestCache()
        self.cost_log = cost_log if cost_log is not None else CostLog()
        self.backend_override = backend_override
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self._rng = random.Random(seed)
        self._backends: dict[str, Backend] = {}
        #: by provider name: the guard and the host's (input, output) USD per million tokens. Providers
        #: sharing one key share one guard (``_spend_guard``). Tests may pass their own.
        self._guards: dict[str, tuple[SpendGuard, float, float]] = dict(spend_guards or {})
        self._guards_by_key: dict[tuple[str, str], SpendGuard] = {}
        self._guard_lock = threading.Lock()   # parallel workers must never build two guards for one key

    # -- backend resolution -------------------------------------------------- #

    def _backend(self, provider_name: str) -> Backend:
        if self.backend_override is not None:
            return self.backend_override
        if provider_name in self._backends:
            return self._backends[provider_name]

        spec = settings.models().provider(provider_name)
        if not spec.configured:
            raise BackendError(
                f"provider {provider_name!r} is not configured: base_url="
                f"{spec.base_url!r}, api_key={'set' if spec.api_key else 'MISSING'}. "
                f"Copy .env.example to .env and fill it in."
            )
        backend = OpenAICompatibleBackend(provider_name, spec.base_url, spec.api_key, timeout=spec.timeout_s,
                                          extra_body=spec.extra_body)
        self._backends[provider_name] = backend
        return backend

    def _spend_guard(self, provider_name: str) -> tuple[SpendGuard, float, float] | None:
        """The guard for a provider with a spending cap, else ``None``. Every provider on the same key
        shares one guard, held to the lowest of their caps, since the provider counts spending per key."""
        with self._guard_lock:
            return self._spend_guard_locked(provider_name)

    def _spend_guard_locked(self, provider_name: str) -> tuple[SpendGuard, float, float] | None:
        if provider_name in self._guards:
            return self._guards[provider_name]
        if self.backend_override is not None:
            return None                      # tests: a mock backend spends nothing unless given a guard
        try:
            spec = settings.models().provider(provider_name)
        except KeyError:
            return None
        if spec.spend_cap_usd is None:
            return None
        if "openrouter.ai" not in (spec.base_url or ""):
            raise BackendError(f"provider {provider_name!r} has a spending cap, but spending can only be read "
                               f"back from OpenRouter")
        key = (spec.base_url or "", spec.api_key or "")
        guard = self._guards_by_key.get(key)
        if guard is None:
            guard = SpendGuard(spec.spend_cap_usd, lambda: openrouter_usage(key[0], key[1]))
            self._guards_by_key[key] = guard
        guard.cap = min(guard.cap, spec.spend_cap_usd)
        self._guards[provider_name] = (guard, spec.price_in_per_1m, spec.price_out_per_1m)
        return self._guards[provider_name]

    def _guarded(self, provider_name: str, messages, system, max_tokens: int, call):
        """``call()`` under the provider's spending cap: its worst-case cost is held back first (or
        ``BudgetExhausted`` raised and nothing sent), then replaced by what it was billed."""
        held_by = self._spend_guard(provider_name)
        if held_by is None:
            return call()
        guard, p_in, p_out = held_by
        chars = len(system or "") + sum(len(json.dumps(m.get("content", ""), ensure_ascii=False)) for m in messages)
        held = SpendGuard.worst_case(chars, max_tokens, p_in, p_out)
        guard.reserve(held)
        try:
            resp = call()
        except BaseException:
            guard.settle(held, None)          # it may have been billed: keep the whole reservation
            raise
        actual = getattr(resp, "cost_usd", None)
        if actual is None:                    # no billed cost in the reply: price its tokens
            actual = (resp.prompt_tokens * p_in + resp.completion_tokens * p_out) / 1e6
        guard.settle(held, actual)
        return resp

    def _resolve_tier(self, tier: Tier | str) -> tuple[str, str, float, int, str | None]:
        name = tier.value if isinstance(tier, Tier) else str(tier).upper()
        spec = settings.models().tier(name)
        if not spec.resolved:
            raise TierNotConfigured(
                f"tier {name} has no model assigned in config/models.yaml. "
                f"Run `python scripts/discover_models.py` to populate it from your "
                f"account's real model list."
            )
        return spec.provider, spec.model, spec.temperature, spec.max_tokens, spec.reasoning_effort

    # -- the call ------------------------------------------------------------ #

    def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tier: Tier | str = Tier.BULK,
        step: str = "unspecified",
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        use_cache: bool = True,
        model: str | None = None,
        provider: str | None = None,
        reasoning_effort: str | None = None,
    ) -> CompletionResult:
        """Make one completion request.

        ``step`` is not optional in spirit: without it the cost log cannot
        attribute spend to a pipeline component, which is the reason the log
        exists.
        """
        tier_name = tier.value if isinstance(tier, Tier) else str(tier).upper()

        if model is None or provider is None:
            p, m, t, mt, re_ = self._resolve_tier(tier_name)
            provider = provider or p
            model = model or m
            temperature = t if temperature is None else temperature
            max_tokens = mt if max_tokens is None else max_tokens
            reasoning_effort = re_ if reasoning_effort is None else reasoning_effort
        else:
            temperature = 0.0 if temperature is None else temperature
            max_tokens = 1024 if max_tokens is None else max_tokens

        key = request_key(
            provider=provider, model=model, messages=messages,
            temperature=temperature, max_tokens=max_tokens,
            system=system, response_format=response_format,
            extra={"reasoning_effort": reasoning_effort} if reasoning_effort else None,
        )

        # -- cache ----------------------------------------------------------- #
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                self.cost_log.log(
                    step=step, tier=tier_name, provider=hit.provider, model=hit.model,
                    prompt_tokens=hit.prompt_tokens, completion_tokens=hit.completion_tokens,
                    cached=True,
                )
                return CompletionResult(
                    text=hit.text, model=hit.model, provider=hit.provider, tier=tier_name,
                    prompt_tokens=hit.prompt_tokens, completion_tokens=hit.completion_tokens,
                    cached=True, fell_back=False, latency_s=0.0, cost_usd=0.0,
                )

        # -- live call, with retry then fallback ------------------------------ #
        cfg = settings.models()
        started = time.time()
        last_exc: Exception | None = None
        rate_limited = 0

        for attempt in range(self.max_retries):
            try:
                backend = self._backend(provider)
                resp = self._guarded(provider, messages, system, max_tokens, lambda: backend.complete(
                    model=model, messages=messages, temperature=temperature,
                    max_tokens=max_tokens, system=system, response_format=response_format,
                    **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
                ))
                return self._finish(
                    key=key, step=step, tier_name=tier_name, provider=provider,
                    resp=resp, started=started, fell_back=False, use_cache=use_cache,
                    request={"messages": messages, "system": system, "temperature": temperature},
                )
            except TruncatedResponseError as exc:
                # Retrying cannot help: the same max_tokens will truncate
                # identically. Fail fast with the actionable message rather
                # than spending three more calls against a daily cap.
                self.cost_log.log(
                    step=step, tier=tier_name, provider=provider, model=model,
                    latency_s=time.time() - started, error=str(exc),
                )
                raise
            except RateLimitError as exc:
                last_exc = exc
                rate_limited += 1
                self._sleep(attempt, exc)
            except BackendError as exc:
                last_exc = exc
                if attempt == self.max_retries - 1:
                    break
                self._sleep(attempt)

        # Every retry exhausted. If the failure was rate-limiting and a local
        # fallback is configured, use it -- and mark the result so the
        # substitution shows up in the report instead of silently changing
        # what model produced a number.
        if (
            rate_limited >= cfg.fallback.trigger_after_retries
            and cfg.fallback.enabled
            and cfg.fallback.chain
            and self.backend_override is None
            and self._tier_allows_fallback(tier_name)
        ):
            for fb_provider, fb_model in cfg.fallback.chain:
                if (fb_provider, fb_model) == (provider, model):
                    continue              # the model that just rate-limited is not its own overflow
                # Cached under the FALLBACK model's key, never the primary's: a
                # substituted answer stored under the primary key would come back
                # on the next run as a clean cache hit with fell_back=False, and
                # the substitution would vanish from the record.
                fb_key = request_key(
                    provider=fb_provider, model=fb_model, messages=messages,
                    temperature=temperature, max_tokens=max_tokens,
                    system=system, response_format=response_format,
                )
                try:
                    fb_backend = self._backend(fb_provider)
                    resp = self._guarded(fb_provider, messages, system, max_tokens, lambda: fb_backend.complete(
                        model=fb_model, messages=messages, temperature=temperature,
                        max_tokens=max_tokens, system=system, response_format=response_format,
                    ))
                    return self._finish(
                        key=fb_key, step=step, tier_name=tier_name, provider=fb_provider,
                        resp=resp, started=started, fell_back=True, use_cache=use_cache,
                        request={"messages": messages, "system": system, "temperature": temperature},
                    )
                except (RateLimitError, BackendError) as exc:
                    last_exc = exc

        self.cost_log.log(
            step=step, tier=tier_name, provider=provider, model=model,
            latency_s=time.time() - started, error=str(last_exc),
        )
        raise BackendError(
            f"{step}: all {self.max_retries} attempts against {provider}/{model} failed "
            f"({last_exc})"
        ) from last_exc

    @staticmethod
    def _tier_allows_fallback(tier_name: str) -> bool:
        """A tier configured with ``fallback: false`` is never substituted.

        Unknown tier names (an explicit ``model=``/``provider=`` call) keep the
        legacy behaviour.
        """
        try:
            return settings.models().tier(tier_name).allow_fallback
        except KeyError:
            return True

    def _finish(self, *, key, step, tier_name, provider, resp, started, fell_back,
                use_cache, request) -> CompletionResult:
        latency = time.time() - started
        in_price, out_price = settings.models().price(resp.model)
        cost = (resp.prompt_tokens / 1e6) * in_price + (resp.completion_tokens / 1e6) * out_price
        if getattr(resp, "cost_usd", None) is not None:
            cost = resp.cost_usd              # what the provider billed, when it says

        if use_cache:
            self.cache.put(
                key, provider=provider, model=resp.model, request=request,
                text=resp.text, prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
            )

        self.cost_log.log(
            step=step, tier=tier_name, provider=provider, model=resp.model,
            prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
            cached=False, fell_back=fell_back, cost_usd=cost, latency_s=latency,
        )
        return CompletionResult(
            text=resp.text, model=resp.model, provider=provider, tier=tier_name,
            prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
            cached=False, fell_back=fell_back, latency_s=latency, cost_usd=cost,
        )

    def _sleep(self, attempt: int, exc: Exception | None = None) -> None:
        """Back off before a retry.

        A rate-limit error that says when to come back ("Please try again in 6.4s") is obeyed: Groq's
        free tier limits tokens *per minute*, so exponential backoff of 1, 2 and 4 seconds exhausts every
        retry inside the same window and a perfectly healthy run fails. Otherwise: exponential backoff with
        jitter, which matters on a free tier because parallel workers that all got 429'd would otherwise
        retry in lockstep and trip the limit again. ``base_backoff = 0`` disables waiting (tests).
        """
        hint = retry_after_seconds(str(exc)) if exc is not None else None
        if hint is not None and self.base_backoff > 0:
            time.sleep(min(hint + 0.25 + 0.5 * self._rng.random(), MAX_RETRY_AFTER))
            return
        delay = self.base_backoff * (2 ** attempt) * (0.5 + self._rng.random())
        time.sleep(min(delay, 30.0))


# --------------------------------------------------------------------------- #
# Module-level default
# --------------------------------------------------------------------------- #

_default: LLMClient | None = None


def get_client() -> LLMClient:
    global _default
    if _default is None:
        _default = LLMClient()
    return _default


def set_client(client: LLMClient | None) -> None:
    """Swap the default client. Used by tests to install a mock backend."""
    global _default
    _default = client


def complete(**kwargs: Any) -> CompletionResult:
    """Convenience wrapper over the default client."""
    return get_client().complete(**kwargs)


def mock_client(**kwargs: Any) -> LLMClient:
    """A client wired to the deterministic mock backend, with caching off.

    Caching is off by default so a test sees every call the code makes rather
    than a cached echo of the first one.
    """
    kwargs.setdefault("backend_override", MockBackend())
    kwargs.setdefault("cache", RequestCache(enabled=False))
    kwargs.setdefault("cost_log", CostLog(enabled=False))
    return LLMClient(**kwargs)
