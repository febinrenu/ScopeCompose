"""The gold-context generation test on other collections: sampling, prompt, rendering, scoring, resume.

No network and no model: the collection is synthetic and the model call is replaced.
"""

import json

import pytest

from study import cqa, reader
from study.domains import Collection, DQuestion, generate, measure

LONG = " ".join(["word"] * 100)


def _col() -> Collection:
    d0 = cqa.Doc(0, "u0", "Evictions", (f"<p>A landlord may evict for breach. {LONG}</p>", f"<p>{LONG}</p>",
                                        f"<p>Only after a written notice of 7 days. {LONG}</p>"))
    d1 = cqa.Doc(1, "u1", "Deposits", ("<h2>Deposits</h2>", "<p>The deposit is returned within 30 days.</p>",
                                       "<li>unless the tenant owes rent</li>", "<li>if the unit is damaged</li>"))
    d2 = cqa.Doc(2, "u2", "Huge", tuple("<p>" + " ".join([LONG] * 8) + "</p>" for _ in range(12)))   # 800-word elements
    meta = {"state": "Maine", "answer": "Yes"}
    qs = (DQuestion("c1", "can a landlord evict for breach?", answer=((0, 0),), conditions=((0, 2),), meta=meta),
          DQuestion("c2", "when is the deposit returned?", answer=((1, 1),), conditions=((1, 2), (1, 3)), meta=meta),
          DQuestion("c3", "shared only", answer=((1, 1),), conditions=((1, 1),), meta=meta),     # no condition-only
          DQuestion("c4", "too long", answer=((2, 0),), conditions=((2, 11),), meta=meta),       # over the cap
          DQuestion("u1", "is there a deposit law?", answer=((1, 1),), meta=meta),
          DQuestion("u2", "can a landlord evict?", answer=((0, 0),), meta={"state": "Ohio", "answer": "No"}))
    return Collection("housingqa", "test", (d0, d1, d2), qs)


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    col = _col()
    monkeypatch.setattr(measure, "load", lambda name: col)
    monkeypatch.setattr(generate, "OUT", tmp_path / "artifacts")
    monkeypatch.setattr(generate, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(generate, "model_id", lambda key: f"model-{key}")
    measure._chunks.cache_clear()
    yield col
    measure._chunks.cache_clear()


# --------------------------------------------------------------------------- #
# Sample
# --------------------------------------------------------------------------- #


def test_sample_rules_and_determinism(synthetic, monkeypatch):
    s = generate.build_sample("housingqa")
    assert s["conditional"] == ["c1", "c2"]                      # c3: no condition-only element; c4: over cap
    assert s["unconditional"] == ["u1", "u2"]
    assert s["counts"]["conditional_without_condition_only"] == 1
    assert s["counts"]["conditional_over_cap"] == 1
    assert generate.build_sample("housingqa") == s
    # a draw: fixed seed, same ids every time, sorted
    monkeypatch.setattr(generate, "N_UNCONDITIONAL", 1)
    a, b = generate.build_sample("housingqa"), generate.build_sample("housingqa")
    assert a["unconditional"] == b["unconditional"] and len(a["unconditional"]) == 1


def test_sample_is_stored_and_reused(synthetic, monkeypatch):
    first = generate.sample("housingqa")
    assert generate.sample_path("housingqa").exists()
    monkeypatch.setattr(generate, "build_sample", lambda name: (_ for _ in ()).throw(AssertionError("rebuilt")))
    assert generate.sample("housingqa") == first


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", generate.COLLECTIONS)
def test_prompt_changes_only_the_domain_sentence(name):
    ours, frozen = generate.system_prompt(name).split("\n"), reader.SYSTEM.split("\n")
    assert ours[0] == generate.DOMAIN[name] and frozen[0].startswith("You answer a person's question about UK")
    assert ours[1:] == frozen[1:]                                # second line, contract and rules 1-5
    assert "\n".join(ours).count("\n5. ") == 1
    msgs = reader.messages_for(generate.Ask("q?", "s"), reader.Evidence("x", {1: "<p>x</p>"}))
    assert [m["content"] for m in msgs[:-1]] == [t for pair in reader.DEMOS for t in pair]


def test_prompt_shas_differ_by_collection():
    shas = {generate.prompt_sha(n) for n in generate.COLLECTIONS}
    assert len(shas) == len(generate.COLLECTIONS)


def test_question_and_situation_mapping():
    col = _col()
    hq = generate.ask_for("housingqa", col.questions[0], col)
    assert (hq.question, hq.scenario) == ("can a landlord evict for breach?", "State: Maine")
    tq = DQuestion("p__t", "note text", answer=((1, 1),), scenario="note text")
    tr = generate.ask_for("trials", tq, col)
    assert tr.question == 'Is this patient eligible for the trial "Deposits"?' and tr.scenario == "note text"
    dq = DQuestion("d:1", "I lost my card. Yes I am a veteran.", answer=((1, 1),), scenario="Yes I am a veteran.")
    dd = generate.ask_for("doc2dial", dq, col)
    assert (dd.question, dd.scenario) == ("I lost my card.", "Yes I am a veteran.")
    alone = generate.ask_for("doc2dial", DQuestion("d:2", "Just this?", answer=((1, 1),)), col)
    assert (alone.question, alone.scenario) == ("Just this?", "")


# --------------------------------------------------------------------------- #
# Context and rendering
# --------------------------------------------------------------------------- #


def test_context_is_gold_chunks_in_order_and_lines_map_back(synthetic):
    col = synthetic
    where = generate._where("housingqa")
    it = generate.item("housingqa", col.questions[1], col, where)       # c2: one chunk of doc 1
    assert it.evidence.n_lines == 4
    for n, enc in it.ids.line_element.items():
        d, e = generate._decode(enc)
        assert it.evidence.line_element[n] == col.docs[d].elements[e]
    assert it.ids.line_element[3] == "1:2" and it.ids.line_element[4] == "1:3"
    it1 = generate.item("housingqa", col.questions[0], col, where)       # c1: answer and condition chunks apart
    assert list(it1.chunk_ids) == sorted(it1.chunk_ids, key=lambda c: int(c.split("c")[1]))
    assert "1:" not in "".join(it1.ids.line_element.values())           # nothing from another document
    assert {generate._decode(v)[1] for v in it1.ids.line_element.values()} >= {0, 2}


def test_mentioned_condition():
    ask = generate.Ask("what if I never change my junior license to a senior license?", "")
    assert generate.mentioned("<p>If you do not change your junior license to a senior license ,</p>", ask)
    assert not generate.mentioned("<p>you are subject to the restrictions for junior drivers until age 18</p>", ask)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _rec(qid, kind, doc, cited, evidence=(), gold_c=(), gold_all=None, ok=True, answer="yes", gold_answer="yes",
         mentioned=()):
    return {"qid": qid, "kind": kind, "doc": doc, "ok": ok, "situation": False, "gold_answer": gold_answer,
            "gold": {"answer": [[doc, 0]], "conditions": [list(e) for e in (gold_all or gold_c)],
                     "condition_only": [list(e) for e in gold_c], "condition_mentioned": [list(e) for e in mentioned]},
            "answers": [[answer, []]] if ok else [], "cited": [[answer, [list(e) for e in cited]]] if ok else [],
            "evidence_ids": [list(e) for e in evidence], "bad_citations": 0}


def test_scoring_on_synthetic_records():
    recs = [
        # gold conditions (0,2),(0,3),(0,4): one cited as condition, one only as evidence, one not at all;
        # plus one wrong condition cited -> precision 1/2
        _rec("a", "conditional", 0, cited=[(0, 2), (0, 9)], evidence=[(0, 3)], gold_c=[(0, 2), (0, 3), (0, 4)],
             mentioned=[(0, 4)]),
        # one gold condition, cited: recall 1, precision 1
        _rec("b", "conditional", 1, cited=[(1, 5)], gold_c=[(1, 5)]),
        _rec("u", "unconditional", 2, cited=[(2, 1)], gold_answer="no"),
        _rec("v", "unconditional", 3, cited=[], ok=False),
    ]
    s = generate.score_records(recs)
    c = s["conditional"]
    assert c["gold_condition_elements"] == 4
    assert c["recall"] == pytest.approx(2 / 4)
    assert c["recall_macro"] == pytest.approx((1 / 3 + 1) / 2)
    assert c["precision"] == pytest.approx(2 / 3)
    assert c["evidence_only"] == pytest.approx(1 / 4)
    assert c["not_cited"] == pytest.approx(1 / 4)
    assert c["recall"] + c["evidence_only"] + c["not_cited"] == pytest.approx(1)
    assert c["mentioned_share"] == pytest.approx(1 / 4)
    assert c["recall_unmentioned"] == pytest.approx(2 / 3)
    lo, hi = c["recall_ci"]
    assert lo <= c["recall"] <= hi
    assert s["unconditional"]["any_condition"] == pytest.approx(1 / 2)
    assert s["parse_failure"] == pytest.approx(1 / 4)
    assert s["yes_no_accuracy"]["accuracy"] == pytest.approx(2 / 4)   # a, b right; u wrong; v failed


def test_shared_condition_counts_for_precision_not_recall():
    r = _rec("a", "conditional", 0, cited=[(0, 0), (0, 2)], gold_c=[(0, 2)], gold_all=[(0, 0), (0, 2)])
    c = generate.score_records([r])["conditional"]
    assert c["recall"] == 1.0 and c["precision"] == 1.0


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


def test_run_cell_records_and_resumes(synthetic, monkeypatch):
    calls = []

    def fake_call(client, msgs, system, model_key, step):
        calls.append(msgs[-1]["content"])
        assert system == generate.system_prompt("housingqa") and len(msgs) == 2 * len(reader.DEMOS) + 1
        if "deposit" in msgs[-1]["content"].split("Question:")[1]:
            return {"text": "garbage", "prompt_tokens": 5, "completion_tokens": 1, "latency_s": 0.1,
                    "served_by": "x", "failed": False}
        return {"text": '{"answers": [{"answer": "yes", "evidence": [1], "conditions": [2, 99]}]}',
                "prompt_tokens": 5, "completion_tokens": 3, "latency_s": 0.1, "served_by": "x", "failed": False}

    monkeypatch.setattr(generate, "_call", fake_call)
    items = generate.prepare("housingqa", limit=1)                     # c1 and u1
    assert [i.qid for i in items] == ["c1", "u1"]
    s = generate.run_cell("housingqa", "qwen7b", items, client=object())
    assert s["ran"] == 2 and s["failed_outputs"] == 1
    recs = [json.loads(l) for l in generate.cell_path("housingqa", "qwen7b").read_text(encoding="utf-8").splitlines()]
    c1 = next(r for r in recs if r["qid"] == "c1")
    assert c1["ok"] and c1["bad_citations"] == 1
    assert c1["cited"][0][1] == [list(generate._decode(items[0].ids.line_element[2]))]
    assert c1["answers"][0][1] == [items[0].evidence.line_element[2]]
    assert c1["prompts"] == generate.prompt_sha("housingqa") and c1["model"] == "model-qwen7b"
    assert not next(r for r in recs if r["qid"] == "u1")["ok"]

    # resume: the two answered questions are skipped, the rest are asked
    n = len(calls)
    s2 = generate.run_cell("housingqa", "qwen7b", generate.prepare("housingqa"), client=object())
    assert s2["skipped"] == 2 and s2["ran"] == 2 and len(calls) == n + 2
    s3 = generate.run_cell("housingqa", "qwen7b", generate.prepare("housingqa"), client=object())
    assert s3["ran"] == 0 and len(calls) == n + 2

    summ = generate.summary("housingqa", "qwen7b")
    assert summ["complete"] and summ["answered"] == 4
    assert "housingqa__qwen7b" in generate.all_summaries()


def test_run_cell_refuses_other_configuration(synthetic, monkeypatch):
    monkeypatch.setattr(generate, "_call", lambda *a: {"text": '{"answers": []}', "prompt_tokens": 0,
                                                       "completion_tokens": 0, "latency_s": 0, "served_by": "x",
                                                       "failed": False})
    items = generate.prepare("housingqa", limit=1)
    generate.run_cell("housingqa", "qwen7b", items, client=object())
    monkeypatch.setattr(generate, "prompt_sha", lambda name: "other")
    with pytest.raises(RuntimeError, match="different configuration"):
        generate.run_cell("housingqa", "qwen7b", generate.prepare("housingqa"), client=object())


def test_failed_output_is_recorded_not_retried(synthetic, monkeypatch):
    monkeypatch.setattr(generate, "_call", lambda *a: {"text": "[truncated] cut", "prompt_tokens": 0,
                                                       "completion_tokens": 0, "latency_s": 0.0, "served_by": "x",
                                                       "failed": True})
    s = generate.run_cell("housingqa", "qwen7b", generate.prepare("housingqa", limit=1), client=object())
    assert s["ran"] == 2 and s["failed_outputs"] == 2
    s2 = generate.run_cell("housingqa", "qwen7b", generate.prepare("housingqa", limit=1), client=object())
    assert s2["ran"] == 0


def test_refused_question_is_left_for_next_run(synthetic, monkeypatch):
    monkeypatch.setattr(generate, "_call", lambda *a: None)
    s = generate.run_cell("housingqa", "qwen7b", generate.prepare("housingqa", limit=1), client=object())
    assert s["refused"] == 2 and s["ran"] == 0
    assert not generate.cell_path("housingqa", "qwen7b").read_text(encoding="utf-8").strip()
