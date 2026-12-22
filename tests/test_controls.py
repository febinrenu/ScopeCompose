"""The hosted completion runner: provider set-aside and per-job isolation."""
import json

from study import controls


def _line(qid: str, prov: str) -> str:
    return json.dumps({"qid": qid, "served_by": f"{prov}:m"})


def test_earlier_providers_are_set_aside_and_the_rest_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(controls, "RUNS", tmp_path)
    cell = tmp_path / "hosted" / "qcclean__gemma31b.jsonl"
    cell.parent.mkdir()
    cell.write_text("\n".join([_line("a", "nvidia"), _line("b", "google"), _line("c", "nvidia"),
                               _line("d", "nvidia2")]) + "\n")
    assert controls.set_aside_other_providers("gemma31b") == 3
    kept = [json.loads(x)["qid"] for x in cell.read_text().splitlines()]
    moved = [json.loads(x)["qid"] for x in (tmp_path / "provider_check" / "qcclean__gemma31b_nvidia.jsonl").read_text().splitlines()]
    moved2 = [json.loads(x)["qid"] for x in (tmp_path / "provider_check" / "qcclean__gemma31b_nvidia2.jsonl").read_text().splitlines()]
    assert kept == ["b"] and moved == ["a", "c"] and moved2 == ["d"]
    assert controls.set_aside_other_providers("gemma31b") == 0          # idempotent


def test_a_failing_model_does_not_stop_the_others(monkeypatch):
    import study.run

    ran = []

    def fake_cell(system, model, qset, workers=1):
        if model == "gemma31b":
            raise RuntimeError("410 Gone")
        ran.append(model)
        return {"failed": 0}

    monkeypatch.setattr(study.run, "run_cell", fake_cell)
    monkeypatch.setattr(controls, "set_aside_other_providers", lambda m: 0)
    monkeypatch.setattr(controls, "run_top8_rerun", lambda m, workers=1: {"failed": 0})
    monkeypatch.setattr(controls.time, "sleep", lambda s: None)
    assert controls.hosted2(1, ("gemma31b", "oss20b")) == 1
    assert ran.count("oss20b") == 12


def test_added_demonstration_sets_share_no_example_and_stay_on_tuning_pages():
    from study import cqa, reader

    tuning = {q.id for q in cqa.tuning_questions()}
    picks = {s: [q.id for q, _ in controls.demo_picks(s)] for s in controls.DEMO_SEEDS}
    for s in controls.NEW_DEMO_SEEDS:
        assert len(set(picks[s])) == len(controls.SLOTS)
        others = {i for t in controls.DEMO_SEEDS if t < s for i in picks[t]}
        assert not set(picks[s]) & others
    for ids in picks.values():
        assert set(ids) <= tuning and not set(ids) & reader.DEMO_QUESTION_IDS


class _Probe:
    """A client whose first ``down`` calls fail as NVIDIA's degraded function does."""

    def __init__(self, down: int):
        self.down, self.calls = down, []

    def complete(self, **kw):
        self.calls.append(kw["tier"])
        if len(self.calls) <= self.down:
            raise RuntimeError("nvidia returned 400: DEGRADED function cannot be invoked")
        return object()


def test_waits_through_a_provider_outage_with_one_request_per_route(monkeypatch):
    slept = []
    monkeypatch.setattr(controls.time, "sleep", slept.append)
    probe = _Probe(down=3)                       # both routes fail, then the first route fails again
    assert controls.wait_until_served("nemotron", every=60, client=probe)
    assert len(probe.calls) == 4 and slept == [60]


def test_gives_up_when_the_model_never_comes_back(monkeypatch):
    monkeypatch.setattr(controls.time, "sleep", lambda s: None)
    probe = _Probe(down=10**6)
    assert not controls.wait_until_served("nemotron", hours=0.0, every=60, client=probe)
    assert len(probe.calls) == 2                 # one request on each route, then no wait past the limit


def test_a_generator_that_moved_provider_asks_all_five_sets_there():
    assert set(controls.DEMO_ROUTE) == {"gemma31b"} and controls.DEMOS5_HOSTED == ("gemma31b", "nemotron")
    assert [n for n, _ in controls.demos5_jobs("gemma31b", 2)] == \
        ["gold rerun"] + [f"demos{s}" for s in controls.DEMO_SEEDS]
    # Nemotron stays with its published NVIDIA sets 1-3: only sets 4 and 5 are asked, on NVIDIA
    assert [n for n, _ in controls.demos5_jobs("nemotron", 2)] == [f"demos{s}" for s in controls.NEW_DEMO_SEEDS]
    assert controls.PAID_ROUTE["nemotron"] == ("kt", controls.Tier.STUDY_NEMOTRON_KT)
    assert "nemotron" not in controls.LATE_PROVIDER      # round 7's provider comparison is Gemma's and gpt-oss's


def test_moved_cells_go_to_the_provider_check_through_the_new_route(monkeypatch):
    seen = []
    monkeypatch.setattr(controls, "run_messages", lambda **kw: seen.append(kw) or {"failed": 0})
    controls.run_demos("gemma31b", 3, moved=True, stop_after=6)
    controls.run_gold_rerun("gemma31b")
    controls.run_demos("nemotron", 3, stop_after=6)
    moved, gold, nemo = seen
    assert (moved["cell"], moved["qset"], moved["stop_after"]) == ("gold_demo3_google__gemma31b", "provider_check", 6)
    assert moved["routes"] == (controls.Tier.STUDY_GEMMA31B_GG,) and len(moved["questions"]) == 250
    assert (gold["cell"], gold["label"], gold["routes"]) == ("gold_google__gemma31b", "gold",
                                                           (controls.Tier.STUDY_GEMMA31B_GG,))
    assert (nemo["cell"], nemo["qset"], nemo.get("routes"), nemo["stop_after"]) == \
        ("gold_demo3__nemotron", "hosted", None, 6)


def test_a_pass_stops_asking_once_the_provider_is_down(tmp_path, monkeypatch):
    """Questions in a row failing on every route end the pass early; they count as failed, so the next
    pass asks them, and a success in between resets the count."""
    from api_budget import BackendError
    from study import cqa, prompts

    monkeypatch.setattr(prompts, "RUNS", tmp_path)
    qs = [q for q in cqa.hosted_questions() if q.kind == "conditional"][:10]
    calls = []

    class Down:
        def complete(self, **kw):
            calls.append(kw["tier"])
            if len(calls) == 3:                      # one answer between failures resets the streak
                return type("R", (), {"text": "{}", "prompt_tokens": 1, "completion_tokens": 1, "latency_s": 0.1})()
            raise BackendError("nvidia returned 400: DEGRADED function cannot be invoked")

    monkeypatch.setattr(prompts, "get_client", lambda: Down())
    build = lambda q, ev: [{"role": "user", "content": "x"}]
    s = prompts.run_messages(system="gold", cell="c", label="gold_demo3", sha="x", model_key="nemotron",
                             qset="hosted", build=build, system_prompt="s", max_tokens=8, step="t",
                             questions=qs, stop_after=2)
    # q1 fails on both routes (2 calls), q2 answered on its first route (call 3), q3 and q4 fail (4 calls),
    # then the remaining six are not asked
    assert len(calls) == 7 and s["ran"] == 1 and s["failed"] == 9 and s["not_asked"] == 6
