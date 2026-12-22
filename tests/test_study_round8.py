"""Adaptive chunkers (TCSST-26-797, second round): whole elements, contiguous, complete, deterministic."""

from __future__ import annotations

import json

import pytest

from study import cqa, round8


def _doc(*elements: str, index: int = 0) -> cqa.Doc:
    return cqa.Doc(index=index, url="u", title="t", elements=tuple(elements))


def _words(n: int, tag: str = "p", word: str = "w") -> str:
    return f"<{tag}>{' '.join([word] * n)}</{tag}>"


def _tiles(spans, n):
    """Spans are contiguous, non-empty and cover 0..n exactly."""
    assert spans[0][0] == 0 and spans[-1][1] == n
    assert all(a < b for a, b in spans)
    assert all(b == c for (_, b), (c, _) in zip(spans, spans[1:]))


# --------------------------------------------------------------------------- #
# dependency
# --------------------------------------------------------------------------- #


def test_segments_break_at_weak_links_and_cover_the_page():
    sizes = [30] * 6
    strength = [0.0, 0.9, 0.2, 0.9, 0.9, 0.1]
    spans = cqa.segment(strength, sizes, 0.5, cap=300)
    assert spans == [(0, 2), (2, 5), (5, 6)]
    _tiles(spans, 6)
    assert spans == cqa.segment(strength, sizes, 0.5, cap=300)          # deterministic


def test_an_oversized_segment_is_cut_at_its_weakest_link():
    sizes = [100] * 4
    strength = [0.0, 0.9, 0.6, 0.95]
    assert cqa.segment(strength, sizes, 0.5, cap=250) == [(0, 2), (2, 4)]


def test_a_short_segment_joins_the_neighbour_it_is_more_linked_to():
    sizes = [50, 5, 50]
    # element 1 is weakly tied to 0 (0.1) and element 2 is tied to it at 0.4: all three are breaks at 0.5
    spans = cqa.segment([0.0, 0.1, 0.4], sizes, 0.5, cap=300)
    assert spans == [(0, 1), (1, 3)]
    spans = cqa.segment([0.0, 0.45, 0.4], sizes, 0.5, cap=300)
    assert spans == [(0, 2), (2, 3)]


def test_glue_and_nli_make_a_link_certain_and_cosine_grades_the_rest():
    doc = _doc("<p>You can claim.</p>", "<p>Unless you are abroad.</p>", "<p>Rates change.</p>",
               "<p>Your rate is lower.</p>", "<h2>Next</h2>")
    cos = [None, 0.3, 0.4, 0.2, 0.9]
    ent = [None, None, 0.1, 0.05, None]
    con = [None, None, 0.2, 0.7, None]
    s = cqa.link_strengths(doc, cos, ent, con)
    assert s == [0.0, 1.0, 0.4, 1.0, 0.9]          # cue glue, cosine, contradiction, cosine (heading)


def test_dependency_chunks_keep_whole_elements_in_order():
    doc = _doc(*[_words(40)] * 8)
    spans = cqa.dependency_spans(doc, 150, tau=0.5, strength=[0.0, 0.9, 0.1, 0.9, 0.9, 0.2, 0.9, 0.9])
    _tiles(spans, 8)
    chunks = cqa._spans_to_chunks(doc, spans)
    assert sum(len(c.elements) for c in chunks) == 8
    assert tuple(e for c in chunks for e in c.elements) == doc.elements


# --------------------------------------------------------------------------- #
# llmseg
# --------------------------------------------------------------------------- #


def test_starts_are_read_strictly():
    assert round8.parse_starts('{"starts": [3, 5, 9]}', 3, 12) == [3, 5, 9]
    assert round8.parse_starts('```json\n{"starts": [5, 9]}\n```', 3, 12) == [3, 5, 9]   # first added
    assert round8.parse_starts('Here: {"starts": [9, 5, 5]}', 3, 12) == [3, 5, 9]       # sorted, once each
    assert round8.parse_starts('{"starts": [3, 12]}', 3, 12) is None                    # past the last element
    assert round8.parse_starts('{"starts": [3, true]}', 3, 12) is None
    assert round8.parse_starts('{"starts": ["4"]}', 3, 12) is None
    assert round8.parse_starts('{"starts": []}', 3, 12) is None
    assert round8.parse_starts("no json", 3, 12) is None


def test_llm_passages_are_used_where_valid_and_fixed_packing_elsewhere():
    doc = _doc(*[_words(30)] * 10)
    spans = cqa.llmseg_spans(doc, [[0, 5, [0, 2]], [5, 10, None]], words=60)
    assert spans == [(0, 2), (2, 5), (5, 7), (7, 9), (9, 10)]
    _tiles(spans, 10)


def test_an_oversized_llm_passage_is_cut_and_a_short_one_joins_the_next():
    doc = _doc(_words(3, "h1"), *[_words(50)] * 8, _words(4))
    spans = cqa.llmseg_spans(doc, [[0, 10, [0, 1]]], words=100)
    # the lone heading joins the next passage; 400 words over the 200 cap are packed as fixed;
    # the 4-word tail joins the passage before it
    assert spans == [(0, 3), (3, 5), (5, 7), (7, 10)]
    _tiles(spans, 10)


def test_long_pages_are_read_in_parts_that_end_at_a_heading():
    doc = _doc(*[_words(100)] * 12, _words(2, "h2"), *[_words(100)] * 12)
    wins = round8.seg_windows(doc, limit=2000)
    assert wins == [(0, 12), (12, 25)]
    short = _doc(*[_words(100)] * 5)
    assert round8.seg_windows(short, limit=2000) == [(0, 5)]
    big = _doc(_words(3000), _words(10))
    assert round8.seg_windows(big, limit=2000) == [(0, 1), (1, 2)]   # an element over the limit alone


def test_the_prompt_numbers_elements_by_their_place_on_the_page():
    doc = _doc("<h1>Overview</h1>", "<p>You can apply.</p>", "<li>if you live here</li>")
    text = round8.seg_prompt(doc, 1, 3)
    assert "[1] (paragraph, 3 words) You can apply." in text
    assert "[2] (list item, 4 words) if you live here" in text
    assert "[0]" not in text


# --------------------------------------------------------------------------- #
# oracle
# --------------------------------------------------------------------------- #


def test_oracle_keeps_the_fixed_count_and_avoids_cutting_gold(monkeypatch):
    doc = _doc(*[_words(50)] * 9, index=7)
    monkeypatch.setattr(cqa, "gold_spans", lambda: {7: ((2, 4),)})
    fixed = cqa._greedy(cqa.element_words(doc), 0, 9, 150)
    assert fixed == [(0, 3), (3, 6), (6, 9)]                 # fixed cuts the gold span 2..4
    spans = cqa.oracle_spans(doc, 150)
    assert len(spans) == len(fixed)
    _tiles(spans, 9)
    assert not any(a < p <= b for a, b in ((2, 4),) for p, _ in spans[1:])
    assert all(sum(cqa.element_words(doc)[a:b]) <= 300 for a, b in spans)


def test_oracle_without_gold_evens_out_the_sizes(monkeypatch):
    doc = _doc(*[_words(50)] * 6, index=3)
    monkeypatch.setattr(cqa, "gold_spans", lambda: {})
    assert cqa.oracle_spans(doc, 150) == [(0, 3), (3, 6)]


@pytest.mark.parametrize("strategy", ["dependency", "llmseg", "oracle"])
def test_the_new_strategies_are_registered(strategy):
    assert strategy in cqa.STRATEGIES


# --------------------------------------------------------------------------- #
# five demonstration sets
# --------------------------------------------------------------------------- #


def test_stated_conditions_ignore_answer_order_and_spacing():
    a = {"answers": [["yes", ["if you live in England ", "if you are 18"]], ["no", []]]}
    b = {"answers": [["no", []], ["yes", ["if you are 18", "if you live in England"]]]}
    assert round8._stated(a) == round8._stated(b)
    assert round8._stated({"answers": [["yes", []]]}) == frozenset()
    assert round8._stated(None) != round8._stated({"answers": []})        # a missing answer never matches


def test_spread_is_mean_sd_and_range():
    s = round8._spread([0.1, 0.2, 0.3])
    assert s["mean"] == pytest.approx(0.2) and s["sd"] == pytest.approx(0.1)
    assert (s["min"], s["max"]) == (0.1, 0.3)


def test_every_generator_has_five_set_files_with_the_published_set_first():
    from study.controls import DEMO_ROUTE

    for m, prompt in round8.DEMO_ROWS:
        files = round8.demo_cells(m, prompt)
        assert list(files) == ["set1", "set2", "set3", "set4", "set5"]
        names = [p.name for p in files.values()]
        assert len(set(names)) == 5
        if m in DEMO_ROUTE and prompt == "frozen":           # all five from the one provider
            moved = [p.parent.name == "provider_check" and f"_{DEMO_ROUTE[m][0]}__" in p.name for p in files.values()]
            assert all(moved) or not any(moved)
            # the new provider's five are reported only once all are complete
            assert all(moved) == all(round8._complete(p) for p in files.values()) or not all(moved)


def test_a_moved_generator_keeps_its_usual_cells_until_all_five_new_ones_are_complete(tmp_path, monkeypatch):
    import study.run
    from study import controls
    from study.run import applicable, question_set

    monkeypatch.setitem(controls.DEMO_ROUTE, "nemotron", controls.PAID_ROUTE["nemotron"])    # the standby
    check = tmp_path / "provider_check"
    check.mkdir()
    monkeypatch.setattr(study.run, "RUNS", tmp_path)
    ids = [q.id for q in applicable("gold", question_set("hosted"))]
    names = ["gold_kt__nemotron"] + [f"gold_demo{s}_kt__nemotron" for s in (1, 2, 3, 4)]
    for n in names:
        (check / f"{n}.jsonl").write_text("".join(json.dumps({"qid": i}) + "\n" for i in ids), encoding="utf-8")
    (check / f"{names[-1]}.jsonl").write_text(json.dumps({"qid": ids[0]}) + "\n", encoding="utf-8")
    assert round8.demo_cells("nemotron", "frozen")["set1"].parent.name == "hosted"        # one set incomplete
    (check / f"{names[-1]}.jsonl").write_text("".join(json.dumps({"qid": i}) + "\n" for i in ids), encoding="utf-8")
    assert [p.stem for p in round8.demo_cells("nemotron", "frozen").values()] == names


def test_the_demo_table_marks_a_generator_without_complete_sets():
    from study import report

    rows = report.demo_rows({"demo_variability": {}})
    assert rows.count(r"\multicolumn{9}") == 2
    assert all(line.count("&") == 8 for line in rows.splitlines() if line.startswith(r"\quad"))
