"""Cross-collection agreement (study.domains.agreement): statistics and sampling rules, no data needed."""

import pytest

from study.domains import agreement as ag


def test_krippendorff_alpha_hand_example():
    # two raters, four units: (a,a) (a,b) (b,b) (b,b); n_a = 3, n_b = 5, n = 8, D_o = 2, D_e = 30/7
    rows = [["a", "a"], ["a", "b"], ["b", "b"], ["b", "b"]]
    assert ag.krippendorff_alpha(rows) == pytest.approx(1 - 14 / 30)


def test_krippendorff_alpha_perfect_and_close_to_fleiss():
    assert ag.krippendorff_alpha([["x"] * 3, ["y"] * 3, ["z"] * 3]) == pytest.approx(1.0)
    rows = [["a", "a", "b"], ["b", "b", "b"], ["a", "a", "a"], ["c", "a", "c"], ["b", "c", "b"], ["a", "a", "a"]] * 5
    assert abs(ag.krippendorff_alpha(rows) - ag.fleiss_kappa(rows)) < 0.05


def test_majority():
    assert ag.majority(["a", "a", "b"]) == "a"
    assert ag.majority(["a", "b", "c"]) is None


def _key():
    lines = [{"item": f"L{i}", "collection": c, "benchmark": b}
             for i, (c, b) in enumerate((c, b) for c in ag.STAGE for b in ("answer", "condition", "neither", "condition"))]
    pairs = [{"item": f"P{i}", "collection": c, "benchmark": b}
             for i, (c, b) in enumerate((c, b) for c in ag.TRANSFER for b in ("qualifies", "does not", "qualifies"))]
    return {"lines": lines, "pairs": pairs}


def test_analyse_labels_perfect_agreement():
    key = _key()
    labs = {a: {i["item"]: i["benchmark"] for i in key["lines"] + key["pairs"]} for a in "ABC"}
    out = ag.analyse_labels(key, labs)
    for c in (*ag.STAGE, *ag.TRANSFER):
        assert out["collections"][c]["fleiss"] == pytest.approx(1.0)
        assert out["collections"][c]["vs_benchmark_kappa"] == pytest.approx(1.0)
    assert out["collections"]["conditionalqa"]["benchmark_conditions_confirmed"] == 1.0
    assert out["collections"]["all_lines"]["n"] == len(key["lines"])


def test_analyse_labels_needs_every_item_and_three_raters():
    key = _key()
    labs = {a: {i["item"]: i["benchmark"] for i in key["lines"] + key["pairs"]} for a in "ABC"}
    with pytest.raises(ValueError):
        ag.analyse_labels(key, {a: labs[a] for a in "AB"})
    del labs["C"]["L0"]
    with pytest.raises(ValueError):
        ag.analyse_labels(key, labs)


def test_pick_lines_quota_and_spread():
    pool = [{"qid": f"q{q}", "doc": q, "element": e, "line": f"{q}-{e}", "benchmark": b, "pool": b}
            for q in range(40) for e, b in enumerate(("condition", "answer", "neither", "condition"))]
    got = ag.pick_lines(pool, "s")
    assert [sum(g["benchmark"] == b for g in got) for b in ag.N_LINES] == list(ag.N_LINES.values())
    assert len({g["qid"] for g in got}) == len(got)              # 40 questions: one line each
    assert ag.pick_lines(pool, "s") == got                         # seeded


def test_pick_lines_description_only_tops_up():
    pool = [{"qid": f"q{q}", "doc": q, "element": 0, "line": f"c{q}", "benchmark": "condition", "pool": "condition"}
            for q in range(12)]
    pool += [{"qid": f"q{q}", "doc": q, "element": 1, "line": f"a{q}", "benchmark": "answer", "pool": "answer"}
             for q in range(9)]
    pool += [{"qid": "q0", "doc": 0, "element": 2, "line": "n0", "benchmark": "neither", "pool": "neither"}]
    pool += [{"qid": f"q{q}", "doc": q, "element": 3, "line": f"d{q}", "benchmark": "neither",
              "pool": "neither_description"} for q in range(12)]
    got = ag.pick_lines(pool, "s")
    nb = [g for g in got if g["benchmark"] == "neither"]
    assert len(nb) == ag.N_LINES["neither"] and sum(g["pool"] == "neither" for g in nb) == 1
