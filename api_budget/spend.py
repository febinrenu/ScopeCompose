"""A hard limit on what a paid API key may spend.

OpenRouter bills from prepaid credit. The key's own credit limit, set on the OpenRouter site, is the outer
stop; this guard is the inner one. It is checked before every request, so a run ends cleanly below the
limit instead of failing request after request against it.

The guard reserves each request's worst-case cost before sending it: a generous prompt length plus every
completion token ``max_tokens`` allows. Nothing is sent if spending plus everything reserved would pass
the cap. When a request finishes, its reservation is replaced by its real cost, which OpenRouter reports
in the response. A failed request keeps its full reservation, since the guard cannot tell whether it was
billed. Every ``resync_every`` requests the guard reads the key's spending from OpenRouter itself
(``GET /key``). It then adds what finished in the last ``lag_s`` seconds, which OpenRouter may not have
counted yet. On 2026-12-22 OpenRouter counted a request about 15 s after it ended, so the default of 45 s
leaves room. If that reading fails, no request is sent.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from collections import deque
from typing import Callable

from api_budget.backends import BackendError

#: The fewest characters a prompt token can stand for in the reservation. English runs at about four.
CHARS_PER_TOKEN_FLOOR = 2.0


class BudgetExhausted(RuntimeError):
    """The next request could take spending past the cap. Not a ``BackendError``, so it is never retried:
    every retry would meet the same cap."""


def openrouter_usage(base_url: str, api_key: str, timeout: float = 30.0) -> float:
    """What the key has spent so far in USD, as OpenRouter counts it."""
    req = urllib.request.Request(base_url.rstrip("/") + "/key", headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return float(json.load(resp)["data"]["usage"])
    except Exception as exc:  # noqa: BLE001  (any failure: send nothing until spending is known)
        raise BackendError(f"could not read the key's spending from OpenRouter: {str(exc)[:200]}") from exc


class SpendGuard:
    """Keeps one key's spending, including requests in flight, at or under ``cap_usd``."""

    def __init__(self, cap_usd: float, usage: Callable[[], float], *, resync_every: int = 20,
                 lag_s: float = 45.0, clock: Callable[[], float] = time.time):
        if not cap_usd > 0:
            raise ValueError(f"a spending cap must be positive, not {cap_usd!r}")
        self.cap = float(cap_usd)
        self._usage = usage
        self._resync_every = resync_every
        self._lag = lag_s
        self._clock = clock
        self._lock = threading.Lock()
        self._spent: float | None = None   # unknown until the first reading from the provider
        self._reserved = 0.0               # requests in flight, each at its worst-case cost
        self._since_sync = 0
        self._recent: deque[tuple[float, float]] = deque()   # (finished at, amount) since a reading

    @staticmethod
    def worst_case(prompt_chars: int, max_tokens: int, price_in_per_1m: float, price_out_per_1m: float) -> float:
        """The most one request can cost: the prompt at no fewer than two characters a token, and every
        completion token allowed."""
        return ((prompt_chars / CHARS_PER_TOKEN_FLOOR) * price_in_per_1m + max_tokens * price_out_per_1m) / 1e6

    @property
    def spent(self) -> float | None:
        return self._spent

    def reserve(self, amount: float) -> None:
        """Hold ``amount`` for one request about to be sent, or raise ``BudgetExhausted`` and send nothing."""
        with self._lock:
            if self._spent is None or self._since_sync >= self._resync_every:
                self._sync()
            if self._spent + self._reserved + amount > self.cap:
                raise BudgetExhausted(
                    f"spending cap of ${self.cap:.2f} reached: ${self._spent:.4f} spent, ${self._reserved:.4f} "
                    f"held for requests in flight, and the next request could cost up to ${amount:.4f}")
            self._reserved += amount

    def settle(self, reserved: float, actual: float | None) -> None:
        """A request ended. ``actual`` is its cost, or ``None`` if unknown; then its full reservation counts."""
        cost = reserved if actual is None else max(0.0, float(actual))
        with self._lock:
            self._reserved = max(0.0, self._reserved - reserved)
            self._spent = (self._spent or 0.0) + cost
            self._recent.append((self._clock(), cost))
            self._since_sync += 1

    def _sync(self) -> None:
        server = float(self._usage())       # raises BackendError when it cannot be read: nothing is sent
        cutoff = self._clock() - self._lag
        while self._recent and self._recent[0][0] <= cutoff:
            self._recent.popleft()
        self._spent = server + sum(a for _, a in self._recent)
        self._since_sync = 0


def openrouter_account(base_url: str, api_key: str, timeout: float = 30.0) -> dict:
    """The key's own credit limit and spending (``GET /key``) and its account's purchased credit
    (``GET /credits``), in USD. ``limit`` is ``None`` when the key has no limit."""
    out = {}
    for ep in ("key", "credits"):
        req = urllib.request.Request(base_url.rstrip("/") + "/" + ep, headers={"Authorization": f"Bearer {api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out[ep] = json.load(resp)["data"]
        except Exception as exc:  # noqa: BLE001
            raise BackendError(f"could not read the OpenRouter account ({ep}): {str(exc)[:200]}") from exc
    limit = out["key"].get("limit")
    return {"limit": None if limit is None else float(limit), "usage": float(out["key"].get("usage") or 0.0),
            "credits": float(out["credits"].get("total_credits") or 0.0),
            "account_usage": float(out["credits"].get("total_usage") or 0.0)}


def preflight(cap_usd: float, account: dict) -> list[str]:
    """Why a capped run must not start, or nothing: the key needs its own limit on OpenRouter at or under
    the cap (the outer stop), and its account needs purchased credit that covers what the key may spend."""
    problems = []
    if account["limit"] is None or account["limit"] > cap_usd + 1e-9:
        have = "no limit" if account["limit"] is None else f"a limit of ${account['limit']:.2f}"
        problems.append(f"the key has {have} on OpenRouter; set its credit limit to ${cap_usd:.2f} "
                        f"(Settings > API Keys > edit the key)")
    balance = account["credits"] - account["account_usage"]
    if account["credits"] <= 0:
        problems.append("no credit has been bought on the OpenRouter account that owns this key")
    elif balance < cap_usd - account["usage"]:
        problems.append(f"the account's balance (${balance:.2f}) is less than the key may still spend")
    return problems
