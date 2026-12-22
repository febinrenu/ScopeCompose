"""The second annotation round (``study.domains.confirmed``): what the four sheets contain."""
from collections import Counter

import pytest

from study import cqa
from study.domains import agreement as ag
from study.domains import confirmed as cf


@pytest.fixture(scope="module")
def key():
    return cf.build_items()


def _first(key):
    return [x for x in key["lines"] if "repeat_of" not in x]


def test_every_condition_line_of_each_drawn_question_is_asked(key):
    chosen = set(cf.cqa_questions())
    assert len(chosen) == cf.N_CQA_QUESTIONS
    hosted = {q.id for q in cqa.hosted_questions() if q.kind == "conditional"}
    assert chosen <= hosted
    pool = {(p["qid"], p["element"]) for p in ag._cqa_pool() if p["qid"] in chosen and p["pool"] == "condition"}
    asked = {(x["qid"], x["element"]) for x in _first(key) if x["collection"] == "conditionalqa"
             and x["benchmark"] == "condition"}
    assert asked == pool


def test_conditionalqa_mixes_in_as_many_other_lines_half_answer_half_neither(key):
    c = Counter(x["benchmark"] for x in _first(key) if x["collection"] == "conditionalqa")
    assert c["answer"] + c["neither"] == c["condition"] and abs(c["answer"] - c["neither"]) <= 1
    assert {x["qid"] for x in _first(key) if x["collection"] == "conditionalqa"} == set(cf.cqa_questions())


def test_the_other_collections_draw_new_lines_only(key):
    import json

    r1 = json.loads(ag.KEY.read_text(encoding="utf-8"))
    seen = {(x["qid"], x["doc"], x["element"]) for x in r1["lines"]}
    for name in cf.OTHER:
        got = [x for x in _first(key) if x["collection"] == name]
        assert Counter(x["benchmark"] for x in got) == Counter(cf.N_OTHER)
        assert not {(x["qid"], x["doc"], x["element"]) for x in got} & seen


def test_no_line_is_asked_twice_for_one_question_except_the_repeats(key):
    first = _first(key)
    assert len({(x["collection"], x["qid"], x["doc"], x["element"]) for x in first}) == len(first)
    reps = [x for x in key["lines"] if "repeat_of" in x]
    by = {x["item"]: x for x in key["lines"]}
    assert len(reps) == cf.N_REPEAT
    for r in reps:
        orig = by[r["repeat_of"]]
        assert "repeat_of" not in orig and {k: v for k, v in r.items() if k not in ("item", "repeat_of")} == \
            {k: v for k, v in orig.items() if k != "item"}


def test_each_annotator_has_their_own_order_with_repeats_far_apart(key):
    orders = {a: [x["item"] for x in cf.order_for(key["lines"], a)] for a in cf.ANNOTATORS}
    assert len({tuple(o) for o in orders.values()}) == 4
    for o in orders.values():
        pos = {i: k for k, i in enumerate(o)}
        assert sorted(o) == sorted(x["item"] for x in key["lines"])
        assert all(abs(pos[x["item"]] - pos[x["repeat_of"]]) >= cf.MIN_GAP for x in key["lines"] if "repeat_of" in x)


def test_a_sheet_shows_no_collection_label(key, tmp_path):
    from openpyxl import load_workbook

    path = tmp_path / "s.xlsx"
    cf.write_sheet(key, "D", path)
    ws = load_workbook(path)["lines"]
    header = [c.value for c in ws[1]]
    assert header[7] == "LINE TO JUDGE" and header[8] == "label"
    rows = list(ws.iter_rows(min_row=2, values_only=True))
    assert len(rows) == len(key["lines"]) and all(r[8] in (None, "") for r in rows)
    shown = {str(v) for r in rows for v in r if v is not None}
    assert not shown & {"benchmark", "condition_only", "repeat_of"}
