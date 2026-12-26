"""The analysis of the second annotation round (``study.domains.confirmed_analysis``), on simulated sheets."""
import hashlib
import math
import re
import random

import pytest

from study import cqa
from study.domains import confirmed as cf
from study.domains import confirmed_analysis as ca
from study.run import RUNS


@pytest.fixture(scope="module")
def key():
    return cf.build_items()


def _labs(key, f):
    return {a: {x["item"]: f(a, x) for x in key["lines"]} for a in cf.ANNOTATORS}


def _cells_present():
    return all((RUNS / qset / f"{s}__{m}.jsonl").exists() for m, qset in ca.GENERATORS for s in ("gold", "gold_nocondchk"))


needs_cells = pytest.mark.skipif(not _cells_present(), reason="generation cells are not in this checkout")


def _ivs(d):
    """Every interval in a nested result."""
    if isinstance(d, dict):
        if {"value", "low", "high"} <= set(d):
            yield d
        for v in d.values():
            yield from _ivs(v)


# --------------------------------------------------------------------------- #
# The key
# --------------------------------------------------------------------------- #


def test_the_code_draws_the_key_whose_fingerprint_was_published_before_the_sheets_went_out(key):
    assert cf.fingerprint(key) == cf.FINGERPRINT
    if cf.KEY.exists():
        assert hashlib.sha256(cf.KEY.read_bytes()).hexdigest() == cf.FINGERPRINT


# --------------------------------------------------------------------------- #
# Reading the sheets
# --------------------------------------------------------------------------- #


def _sheets(key, tmp_path, f, edit=None):
    from openpyxl import load_workbook

    paths = {}
    for a in cf.ANNOTATORS:
        p = paths[a] = tmp_path / f"{a}.xlsx"
        cf.write_sheet(key, a, p)
        wb = load_workbook(p)
        ws = wb["lines"]
        by = {x["item"]: x for x in key["lines"]}
        for r in range(2, ws.max_row + 1):
            ws.cell(r, 9).value = f(a, by[ws.cell(r, 1).value])
        if edit:
            edit(a, ws)
        wb.save(p)
    return paths


def test_labels_are_read_whatever_their_case_and_spacing(key, tmp_path):
    paths = _sheets(key, tmp_path, lambda a, x: f"  {x['benchmark'].upper()} ")
    labs = ca.read_all(key, paths)
    assert all(labs[a][x["item"]] == x["benchmark"] for a in cf.ANNOTATORS for x in key["lines"])


def test_an_unknown_label_a_changed_line_a_doubled_row_and_a_blank_are_all_refused(key, tmp_path):
    def bad(cell_col, value):
        return lambda a, ws: setattr(ws.cell(5, cell_col), "value", value) if a == "C" else None

    with pytest.raises(ValueError, match="label 'maybe'"):
        ca.read_all(key, _sheets(key, tmp_path / "1", lambda a, x: x["benchmark"], bad(9, "maybe")))
    with pytest.raises(ValueError, match="does not show the key's line"):
        ca.read_all(key, _sheets(key, tmp_path / "2", lambda a, x: x["benchmark"], bad(8, "something else")))

    def doubled(a, ws):
        if a == "D":
            ws.append([ws.cell(2, c).value for c in range(1, 11)])

    with pytest.raises(ValueError, match="appears twice"):
        ca.read_all(key, _sheets(key, tmp_path / "3", lambda a, x: x["benchmark"], doubled))
    with pytest.raises(FileNotFoundError, match="B has 1 rows unlabelled"):
        ca.read_all(key, _sheets(key, tmp_path / "4", lambda a, x: x["benchmark"],
                                 lambda a, ws: setattr(ws.cell(7, 9), "value", None) if a == "B" else None))


# --------------------------------------------------------------------------- #
# The rule
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("vs, k, want", [
    (["condition"] * 4, 3, "confirmed"),
    (["condition"] * 3 + ["answer"], 3, "confirmed"),
    (["condition"] * 2 + ["answer"] * 2, 3, "answer"),
    (["condition"] * 2 + ["answer"] * 2, 2, "confirmed"),
    (["condition"] * 2 + ["neither"] * 2, 2, "confirmed"),
    (["neither"] * 3 + ["condition"], 3, "dropped"),
    (["neither"] * 3 + ["condition"], 2, "dropped"),
    (["neither"] * 2 + ["answer"] * 2, 3, "answer"),
])
def test_three_of_four_confirm_and_three_of_four_saying_neither_drop_the_line(vs, k, want):
    assert ca.status(vs, k) == want


def test_an_unconfirmed_condition_becomes_answer_evidence_and_a_dropped_one_leaves_the_gold():
    q = next(q for q in cqa.hosted_questions() if len(q.conditions) >= 3)
    c1, c2, c3, *rest = sorted(q.conditions)
    a = ca.adjust(q, {c1: "confirmed", c2: "answer", c3: "dropped"})
    assert a.conditions == {c1, *rest}
    assert c2 in a.answer_evidence and c2 in a.evidences
    assert c3 not in a.evidences and c3 not in a.conditions
    assert [x for x, _ in a.answers] == [x for x, _ in q.answers]
    assert ca.adjust(q, {}) == q


def test_each_annotator_is_compared_with_themselves_on_the_repeats(key):
    reps = {x["item"] for x in key["lines"] if "repeat_of" in x}
    flip = {"answer": "neither", "neither": "condition", "condition": "answer"}
    labs = _labs(key, lambda a, x: flip[x["benchmark"]] if (a == "B" and x["item"] in reps) else x["benchmark"])
    s = ca.self_agreement(key, labs)
    assert s["B"]["same"] == 0 and all(s[a]["same"] == 1 and s[a]["kappa"] == 1 for a in "ACD")


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #


@needs_cells
def test_if_the_four_agree_with_the_collection_every_measure_is_unchanged(key):
    from study import systems
    from study.analysis import score_cell, summarise
    from study.run import cell_path

    r = ca.analyse_labels(key, _labs(key, lambda a, x: x["benchmark"]))
    for c, s in r["agreement"].items():
        assert s["fleiss"] == 1 and s[f"confirmed_{cf.CONFIRM}"]["share"] == 1 and s["majority_confirmed"]
    assert r["recurrence_claimed_for"] == sorted(cf.OTHER)
    for m in (*(r[f"k{k}"] for k in ca.THRESHOLDS), r["without_B"]):
        assert m["left_conditional"] == 0 and m["conditions"]["confirmed"] == m["conditions"]["shown"]
        assert m["c2"]["population_confirmed"] == m["c2"]["population_labels"]
        for d in _ivs(m):
            if "p" in d:                                    # a paired difference
                assert d["value"] == 0
        for gm in m["generation"].values():
            assert gm["recall"]["confirmed"]["value"] == gm["recall"]["labels"]["value"] == gm["recall_labels_all"]["value"]
        assert m["claims"]["c2_stands_for"] == sorted(g for g, c in m["claims"]["c2"].items()
                                                      if c["labels"]["value"] and g != "pooled")
        assert m["claims"]["c2"]["pooled"]["confirmed"] == m["claims"]["c2"]["pooled"]["labels"]
    # the rescoring is the published pipeline's
    qs = set(key["cqa_questions"])
    for gm, qset in ca.GENERATORS:
        sc = score_cell(cell_path("gold", gm, qset, systems.Env()))
        want = summarise([s for q, s in sc.items() if q in qs])
        got = r[f"k{cf.CONFIRM}"]["generation"][gm]
        assert math.isclose(got["recall_labels_all"]["value"], want["cond_recall"])
        assert math.isclose(got["f1c"]["labels"]["value"], want["f1_cond"])


@needs_cells
def test_if_no_condition_is_confirmed_only_questions_with_unseen_conditions_stay_conditional(key):
    labs = _labs(key, lambda a, x: "neither" if x["benchmark"] == "condition" else x["benchmark"])
    m = ca.measures(key, labs)
    shown = ca.condition_status(key, labs)
    idx = cqa.by_id()
    keep = [q for q in key["cqa_questions"] if idx[q].conditions - set(shown.get(q, {}))]
    assert m["conditional_confirmed"] == len(keep)
    assert m["conditions"]["dropped"] == m["conditions"]["shown"] and m["conditions"]["confirmed"] == 0
    assert m["c2"]["population_confirmed"] <= len(keep)


@needs_cells
def test_noisy_annotators_give_a_complete_result_with_sound_intervals(key):
    rng = random.Random(7)
    other = {lab: [x for x in cf.LINE_LABELS if x != lab] for lab in cf.LINE_LABELS}
    noise = {"A": 0.15, "B": 0.35, "C": 0.2, "D": 0.25}
    labs = _labs(key, lambda a, x: rng.choice(other[x["benchmark"]]) if rng.random() < noise[a] else x["benchmark"])
    r = ca.analyse_labels(key, labs)
    assert set(r["agreement"]) == {"all", "conditionalqa", *cf.OTHER}
    for d in _ivs(r):
        if not any(math.isnan(d[x]) for x in ("value", "low", "high")):
            assert d["low"] - 1e-9 <= d["value"] <= d["high"] + 1e-9
    for k in ca.THRESHOLDS:
        m = r[f"k{k}"]
        assert 0 < m["conditional_confirmed"] <= m["questions"]
        assert set(m["generation"]) == {g for g, _ in ca.GENERATORS}
        assert set(m["claims"]["c2"]) == {*m["generation"], "pooled"}
        pooled = m["c2"]["pooled"]["labels_all"]["value"]
        assert math.isclose(pooled, sum(m["c2"][g]["labels_all"]["value"] for g in m["generation"]) / 5)
    assert r["k2"]["conditions"]["confirmed"] >= r["k3"]["conditions"]["confirmed"]
    assert r["without_B"]["raters"] == ["A", "C", "D"] and r["without_B"]["threshold"] == 2
    assert set(r["recurrence_claimed_for"]) <= set(cf.OTHER)


@needs_cells
def test_the_table_has_a_row_per_measure_and_no_empty_cell_when_the_result_is_complete(key):
    labs = _labs(key, lambda a, x: "answer" if (x["benchmark"] == "condition" and a in "AB"
                                                and int(x["item"][1:]) % 3 == 0) else x["benchmark"])
    r = ca.analyse_labels(key, labs)
    md = ca.letter_tables(r)
    stage, c2 = md["confirmed_stages"], md["confirmed_c2"]
    rows = [l for l in stage.splitlines()[2:] if not l.startswith("| *")]
    assert len(rows) == 2 + 2 + 5 + 6 and all(l.count("|") == 6 for l in rows)
    assert all(ca.DASH not in l for l in rows)
    c2_rows = c2.splitlines()[2:]
    assert len(c2_rows) == len(ca.RULES) * 6 and all(l.endswith(("yes |", "no |")) for l in c2_rows)
    tex = ca.paper_table(r)                                   # Table 13 of the manuscript
    rows = [l for l in tex.splitlines() if l.endswith("\\\\")]
    assert len(rows) == 2 + 2 + 6 and all(l.count("&") == 4 for l in rows)
    assert "nan" not in tex and "Table 13." in tex
    widths = [float(w) for w in re.findall(r"[LP]\{([\d.]+)cm\}", tex)]
    assert len(widths) == 5 and sum(widths) <= 15.0           # the text block is 15.92 cm, less the column gaps


@pytest.mark.parametrize("vs, want", [(["condition"] * 2 + ["neither"], "confirmed"), (["neither"] * 2 + ["answer"], "dropped"),
                                      (["condition", "neither", "answer"], "answer")])
def test_with_three_annotators_two_confirm_and_two_saying_neither_drop_the_line(vs, want):
    assert ca.status(vs, 2, 2) == want
