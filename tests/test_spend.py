"""The spending cap on a paid key (``api_budget.spend``) and the route that runs under it.

None of these tests sends a request or reads the network: spending is read through a stand-in."""
import json
import threading
from types import SimpleNamespace

import pytest

import settings
from api_budget import BackendError
from api_budget.backends import BackendResponse
from api_budget.cache import RequestCache
from api_budget.client import LLMClient, Tier
from api_budget.costlog import CostLog
from api_budget.spend import BudgetExhausted, SpendGuard, preflight
from study import controls


class Usage:
    """What the provider reports the key has spent; counts how often it is read."""

    def __init__(self, value: float = 0.0):
        self.value, self.reads = value, 0

    def __call__(self) -> float:
        self.reads += 1
        return self.value


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


# --------------------------------------------------------------------------- #
# the guard
# --------------------------------------------------------------------------- #


def test_the_first_request_reads_what_the_key_has_already_spent():
    usage = Usage(0.70)
    g = SpendGuard(0.75, usage)
    g.reserve(0.04)                                   # 0.70 + 0.04 <= 0.75
    assert usage.reads == 1 and g.spent == pytest.approx(0.70)
    with pytest.raises(BudgetExhausted):              # 0.70 + 0.04 held + 0.02 > 0.75
        g.reserve(0.02)


def test_a_request_that_could_pass_the_cap_is_refused_even_if_it_might_have_fitted():
    g = SpendGuard(1.00, Usage(0.0))
    g.reserve(0.60)
    g.settle(0.60, 0.10)                              # it cost far less than held
    assert g.spent == pytest.approx(0.10)
    g.reserve(0.89)                                   # 0.10 + 0.89 <= 1.00
    with pytest.raises(BudgetExhausted, match=r"\$1\.00"):
        g.reserve(0.02)                               # 0.10 + 0.89 + 0.02 > 1.00


def test_a_failed_request_keeps_its_whole_reservation():
    g = SpendGuard(1.00, Usage(0.0))
    g.reserve(0.30)
    g.settle(0.30, None)                              # unknown whether it was billed
    assert g.spent == pytest.approx(0.30)


def test_the_provider_reading_replaces_the_local_tally_except_what_it_may_not_have_counted_yet():
    usage, clock = Usage(0.0), Clock()
    g = SpendGuard(10.0, usage, resync_every=2, lag_s=45.0, clock=clock)
    g.reserve(1.0); g.settle(1.0, 1.0)                # finished at t=1000
    clock.t += 100
    g.reserve(1.0); g.settle(1.0, 2.0)                # finished at t=1100
    usage.value = 1.5                                 # the provider has counted the first only, and less
    clock.t += 10
    g.reserve(0.1)                                    # third request: a reading is due
    assert usage.reads == 2
    # the reading (1.5) plus what ended within the last 45 s (2.0); the older 1.0 is the provider's to count
    assert g.spent == pytest.approx(3.5)


def test_an_unreadable_provider_means_nothing_is_sent():
    def broken():
        raise BackendError("could not read the key's spending from OpenRouter: timed out")

    g = SpendGuard(1.0, broken)
    with pytest.raises(BackendError):
        g.reserve(0.01)


def test_worst_case_counts_every_allowed_token():
    # 6,000 characters are at most 3,000 prompt tokens; 1,024 completion tokens; KT's prices
    assert SpendGuard.worst_case(6000, 1024, 0.25, 2.00) == pytest.approx((3000 * 0.25 + 1024 * 2.00) / 1e6)


def test_a_cap_must_be_positive():
    with pytest.raises(ValueError):
        SpendGuard(0.0, Usage())


# --------------------------------------------------------------------------- #
# the client
# --------------------------------------------------------------------------- #


class Billed:
    """A backend whose every answer the provider bills at ``cost``; ``fail`` raises instead."""

    name = "billed"

    def __init__(self, cost: float | None = 0.001, fail: Exception | None = None):
        self.cost, self.fail, self.calls = cost, fail, 0
        self.lock = threading.Lock()

    def complete(self, **kw):
        with self.lock:
            self.calls += 1
        if self.fail is not None:
            raise self.fail
        return BackendResponse(text="{}", model=kw["model"], prompt_tokens=1000, completion_tokens=40,
                               finish_reason="stop", cost_usd=self.cost)


def _client(tmp_path, backend, guard, prices=(0.25, 2.00), **kw):
    return LLMClient(cache=RequestCache(enabled=False), cost_log=CostLog(enabled=False), backend_override=backend,
                     base_backoff=0, spend_guards={"openrouter_kt": (guard, *prices)}, **kw)


def _ask(client, i=0):
    return client.complete(messages=[{"role": "user", "content": f"question {i} " + "x" * 4000}],
                           tier=Tier.STUDY_NEMOTRON_KT, step="t", use_cache=False)


def test_requests_stop_before_the_cap_and_the_stop_is_never_retried(tmp_path):
    backend = Billed(cost=0.001)
    guard = SpendGuard(0.02, Usage(0.0))
    client = _client(tmp_path, backend, guard)
    answered = 0
    with pytest.raises(BudgetExhausted):
        for i in range(1000):
            _ask(client, i)
            answered += 1
    # each request holds about $0.0025 before it is sent, and costs $0.001
    assert backend.calls == answered and 15 <= answered <= 18
    assert guard.spent == pytest.approx(answered * 0.001) and guard.spent <= 0.02
    with pytest.raises(BudgetExhausted):               # and it stays stopped
        _ask(client)
    assert backend.calls == answered


def test_the_billed_cost_is_what_the_log_records(tmp_path):
    client = _client(tmp_path, Billed(cost=0.00049), SpendGuard(1.0, Usage(0.0)))
    assert _ask(client).cost_usd == pytest.approx(0.00049)


def test_without_a_billed_cost_the_tokens_are_priced(tmp_path):
    guard = SpendGuard(1.0, Usage(0.0))
    _ask(_client(tmp_path, Billed(cost=None), guard))
    assert guard.spent == pytest.approx((1000 * 0.25 + 40 * 2.00) / 1e6)


def test_each_failed_attempt_is_counted_at_its_worst_case(tmp_path):
    backend = Billed(fail=BackendError("openrouter_kt returned 502: upstream error"))
    guard = SpendGuard(1.0, Usage(0.0))
    client = _client(tmp_path, backend, guard, max_retries=3)
    with pytest.raises(BackendError):
        _ask(client)
    assert backend.calls == 3 and guard.spent > 3 * 0.002


def test_parallel_workers_never_pass_the_cap(tmp_path):
    backend = Billed(cost=0.0025)                      # billed at about the worst case
    guard = SpendGuard(0.05, Usage(0.0))
    client = _client(tmp_path, backend, guard)
    stopped = []

    def worker(k):
        for i in range(100):
            try:
                _ask(client, k * 1000 + i)
            except BudgetExhausted:
                stopped.append(k)
                return

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(stopped) == [0, 1, 2, 3] and backend.calls * 0.0025 <= 0.05


def test_providers_on_one_key_share_one_guard_at_the_lower_cap(monkeypatch):
    real = settings.models()
    a = settings.ProviderSpec(name="a", base_url="https://openrouter.ai/api/v1", api_key="k", spend_cap_usd=0.75,
                              price_in_per_1m=0.25, price_out_per_1m=2.0)
    b = settings.ProviderSpec(name="b", base_url="https://openrouter.ai/api/v1", api_key="k", spend_cap_usd=0.50,
                              price_in_per_1m=0.5, price_out_per_1m=2.2)
    fake = SimpleNamespace(provider=lambda n: {"a": a, "b": b}[n], price=real.price)
    monkeypatch.setattr(settings, "models", lambda: fake)
    client = LLMClient(cache=RequestCache(enabled=False), cost_log=CostLog(enabled=False))
    ga, gb = client._spend_guard("a"), client._spend_guard("b")
    assert ga[0] is gb[0] and ga[0].cap == 0.50 and (ga[1], gb[1]) == (0.25, 0.5)


# --------------------------------------------------------------------------- #
# the configuration and the run
# --------------------------------------------------------------------------- #


@pytest.fixture
def paid(monkeypatch):
    """The standby: Nemotron's five sets on the paid KT route."""
    monkeypatch.setitem(controls.DEMO_ROUTE, "nemotron", controls.PAID_ROUTE["nemotron"])


def test_nemotron_stays_on_nvidia_and_spends_nothing(monkeypatch):
    seen = []
    monkeypatch.setattr(controls, "run_messages", lambda **kw: seen.append(kw) or {"failed": 0})
    for _, job in controls.demos5_jobs("nemotron", 2, 6):
        job()
    assert [kw["cell"] for kw in seen] == ["gold_demo3__nemotron", "gold_demo4__nemotron"]
    assert all(kw.get("routes") is None and kw["qset"] == "hosted" for kw in seen)     # its NVIDIA routes
    from study.run import ROUTES
    assert all(_spend_free(t) for t in ROUTES["nemotron"])


def _spend_free(tier) -> bool:
    spec = settings.models().tier(tier.value)
    return settings.models().provider(spec.provider).spend_cap_usd is None and spec.provider.startswith("nvidia")


def test_nemotron_on_kt_is_pinned_capped_and_asked_as_on_nvidia():
    kt = settings.models().provider("openrouter_kt")
    assert kt.base_url == "https://openrouter.ai/api/v1"
    assert kt.extra_body["provider"] == {"order": ["kt"], "allow_fallbacks": False, "quantizations": ["nvfp4"],
                                         "require_parameters": True}
    assert kt.spend_cap_usd == 0.75 and (kt.price_in_per_1m, kt.price_out_per_1m) == (0.25, 2.00)
    # the CoreWeave route uses the same key, so it is under the same cap
    assert settings.models().provider("openrouter").spend_cap_usd <= kt.spend_cap_usd
    tier, nvidia = settings.models().tier("STUDY_NEMOTRON_KT"), settings.models().tier("STUDY_NEMOTRON")
    assert (tier.provider, tier.model, tier.reasoning_effort, tier.allow_fallback) == \
        ("openrouter_kt", nvidia.model, "off", False)
    assert (tier.temperature, tier.max_tokens) == (nvidia.temperature, nvidia.max_tokens)


def test_every_paid_provider_has_a_cap():
    for name in ("openrouter", "openrouter_kt"):
        spec = settings.models().provider(name)
        assert spec.spend_cap_usd and spec.price_in_per_1m > 0 and spec.price_out_per_1m > 0


def test_nemotrons_five_sets_go_to_new_cells_apart_from_the_coreweave_ones(monkeypatch, paid):
    seen = []
    monkeypatch.setattr(controls, "run_messages", lambda **kw: seen.append(kw) or {"failed": 0})
    for _, job in controls.demos5_jobs("nemotron", 2, 6):
        job()
    cells = [kw["cell"] for kw in seen]
    assert cells == ["gold_kt__nemotron"] + [f"gold_demo{s}_kt__nemotron" for s in controls.DEMO_SEEDS]
    assert all(kw["routes"] == (Tier.STUDY_NEMOTRON_KT,) and kw["qset"] == "provider_check" for kw in seen)
    assert not {f"{c}.jsonl" for c in cells} & {"gold_openrouter__nemotron.jsonl",
                                                 "gold_demo1_openrouter__nemotron.jsonl"}


def test_the_cap_ends_the_whole_run_at_once(monkeypatch, paid):
    jobs = []

    def job():
        jobs.append(1)
        raise BudgetExhausted("spending cap of $0.75 reached")

    monkeypatch.setattr(controls, "demos5_jobs", lambda m, w, s: [("gold rerun", job), ("demos1", job)])
    monkeypatch.setattr(controls, "paid_route_ready", lambda tier: True)
    monkeypatch.setattr(controls, "wait_until_served", lambda *a, **k: True)
    monkeypatch.setattr(controls.time, "sleep", lambda s: pytest.fail("waited after the cap was reached"))
    assert controls.demos5_one("nemotron", 2) == 3 and jobs == [1]


def test_the_probe_does_not_wait_out_the_cap(monkeypatch):
    class Capped:
        def complete(self, **kw):
            raise BudgetExhausted("spending cap of $0.75 reached")

    monkeypatch.setattr(controls.time, "sleep", lambda s: pytest.fail("waited after the cap was reached"))
    with pytest.raises(BudgetExhausted):
        controls.wait_until_served("nemotron", client=Capped(), routes=(Tier.STUDY_NEMOTRON_KT,))


def test_the_runner_lets_the_cap_through_instead_of_counting_it_as_a_failed_question(tmp_path, monkeypatch):
    from study import cqa, prompts

    monkeypatch.setattr(prompts, "RUNS", tmp_path)
    qs = [q for q in cqa.hosted_questions() if q.kind == "conditional"][:5]
    calls = []

    class Capped:
        def complete(self, **kw):
            calls.append(1)
            raise BudgetExhausted("spending cap of $0.75 reached")

    monkeypatch.setattr(prompts, "get_client", lambda: Capped())
    with pytest.raises(BudgetExhausted):
        prompts.run_messages(system="gold", cell="c", label="gold", sha="x", model_key="nemotron",
                             qset="provider_check", build=lambda q, ev: [{"role": "user", "content": "x"}],
                             system_prompt="s", max_tokens=8, step="t", questions=qs,
                             routes=(Tier.STUDY_NEMOTRON_KT,), stop_after=6)
    assert calls == [1]
    assert not (tmp_path / "provider_check" / "c.jsonl").read_text()       # nothing recorded


def test_openrouter_requests_ask_for_their_billed_cost():
    from api_budget.backends import OpenAICompatibleBackend

    b = OpenAICompatibleBackend("p", "https://openrouter.ai/api/v1", "k")
    got = {}

    def create(**kw):
        got.update(kw)
        msg = SimpleNamespace(content="{}", reasoning=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], model=kw["model"],
                               usage=SimpleNamespace(prompt_tokens=1600, completion_tokens=44, cost=0.000488))

    b._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    r = b.complete(model="m", messages=[{"role": "user", "content": "x"}], temperature=0.0, max_tokens=8)
    assert got["extra_body"]["usage"] == {"include": True} and r.cost_usd == pytest.approx(0.000488)


def test_a_cap_without_prices_is_rejected(tmp_path, monkeypatch):
    import yaml

    raw = yaml.safe_load(settings.MODELS_YAML.read_text(encoding="utf-8"))
    raw["providers"]["openrouter_kt"].pop("price_per_1m")
    path = tmp_path / "models.yaml"
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(settings, "MODELS_YAML", path)
    settings.models.cache_clear()
    try:
        with pytest.raises(ValueError, match="openrouter_kt"):
            settings.models()
    finally:
        settings.models.cache_clear()


# --------------------------------------------------------------------------- #
# before the run
# --------------------------------------------------------------------------- #


def _acct(limit=0.75, usage=0.0018, credits=5.0, account_usage=0.0018):
    return {"limit": limit, "usage": usage, "credits": credits, "account_usage": account_usage}


def test_a_run_starts_only_with_the_keys_own_limit_at_or_under_the_cap_and_credit_bought():
    assert preflight(0.75, _acct()) == []
    assert preflight(0.75, _acct(limit=0.50)) == []
    assert "set its credit limit to $0.75" in preflight(0.75, _acct(limit=5.0))[0]
    assert "no limit" in preflight(0.75, _acct(limit=None))[0]
    assert "no credit has been bought" in preflight(0.75, _acct(credits=0.0))[0]
    assert "balance" in preflight(0.75, _acct(credits=0.5, account_usage=0.0))[0]


def test_nothing_is_sent_when_the_account_is_not_ready(monkeypatch, paid):
    import api_budget.spend as spend

    monkeypatch.setattr(spend, "openrouter_account", lambda base, key: _acct(limit=5.0))
    monkeypatch.setattr(controls, "wait_until_served", lambda *a, **k: pytest.fail("a probe was sent"))
    assert controls.demos5_one("nemotron", 2) == 4
    monkeypatch.setattr(spend, "openrouter_account", lambda base, key: _acct())
    assert controls.paid_route_ready(Tier.STUDY_NEMOTRON_KT)
    assert controls.paid_route_ready(Tier.STUDY_GEMMA31B_GG)          # a free route needs no check


def test_a_paid_run_gives_up_within_the_refund_window(monkeypatch, paid):
    seen = []
    monkeypatch.setattr(controls, "paid_route_ready", lambda tier: True)
    monkeypatch.setattr(controls, "demos5_jobs", lambda m, w, s: [])
    monkeypatch.setattr(controls, "wait_until_served", lambda m, **kw: seen.append(kw["hours"]) or False)
    controls.demos5_one("nemotron", 2)
    controls.demos5_one("gemma31b", 2)
    assert seen[0] <= controls.PAID_HOURS < 24 and seen[1] > 24       # the free route keeps its 72 hours
