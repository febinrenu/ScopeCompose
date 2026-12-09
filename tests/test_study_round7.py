"""Analyses added for the journal revision (TCSST-26-797). Tests that need ConditionalQA skip when it
is not downloaded."""

from __future__ import annotations

import pytest

from study import human_eval
from study.fetch_data import path_of

HAVE_CQA = path_of("conditionalqa", "documents.json").exists()
needs_cqa = pytest.mark.skipif(not HAVE_CQA, reason="ConditionalQA not downloaded")


# --------------------------------------------------------------------------- #
# Human validation of exact matching
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("nli,tok,want", [
    ((0.9, 0.6), 0.1, "nli_mutual"),
    ((0.9, 0.1), 0.9, "nli_either"),
    ((0.1, 0.2), 0.4, "token"),
    ((0.1, 0.2), 0.2, "low"),
])
def test_stratum_follows_the_proxies_in_order(nli, tok, want):
    assert human_eval.stratum(nli, tok) == want


def test_kappa_is_one_for_perfect_agreement_and_zero_at_chance():
    a = ["same", "none", "scope", "different"] * 5
    assert human_eval.cohen_kappa(a, a) == pytest.approx(1.0)
    assert human_eval.cohen_kappa(["same", "none"] * 10, ["same"] * 10 + ["none"] * 10) == pytest.approx(0.0)


def _key_and_labels():
    items = [{"item": f"P{i}", "stratum": "low", "nli": [0, 0], "token_f1": 0} for i in range(4)]
    key = {"items": items, "counts": {"m": {"gold": 10, "missed": 4}}, "population_by_model": {"m": {"low": 4}}}
    labs = {"A": {"P0": "same", "P1": "same", "P2": "none", "P3": "scope"},
            "B": {"P0": "same", "P1": "none", "P2": "none", "P3": "scope"},
            "C": {"P0": "same", "P1": "none", "P2": "none", "P3": "different"}}
    return key, labs


def test_three_annotators_are_treated_alike_and_a_majority_credits():
    key, labs = _key_and_labels()
    out = human_eval.analyse_labels(key, labs)
    assert out["raters"] == 3 and out["agreement_all"] == pytest.approx(0.5)
    assert set(out["kappa_pairwise"]) == {"A-B", "A-C", "B-C"}
    assert out["by_stratum"]["low"]["majority"] == pytest.approx(0.25)    # P0 only
    assert out["by_stratum"]["low"]["any"] == pytest.approx(0.5)          # P0, and P1 through A
    assert out["per_model"]["m"]["majority_recall"] == pytest.approx(0.6 + 0.1)
    assert out["agreed_labels"]["same"] == pytest.approx(0.5)             # P0 and P2 agreed


def test_analysis_needs_all_three_sheets_complete():
    key, labs = _key_and_labels()
    with pytest.raises(ValueError, match="three annotators"):
        human_eval.analyse_labels(key, {a: labs[a] for a in "AB"})
    del labs["C"]["P3"]
    with pytest.raises(ValueError, match="only 3 of 4"):
        human_eval.analyse_labels(key, labs)


def test_fleiss_kappa_is_one_when_all_agree():
    assert human_eval.fleiss_kappa([["same"] * 3, ["none"] * 3]) == pytest.approx(1.0)


def _pairs(n_per: dict[str, int]) -> list[dict]:
    out = []
    for s, n in n_per.items():
        out += [{"model": "m", "qid": f"q{s}{i}", "gold": f"<p>g{s}{i}</p>", "stated": f"<p>p{s}{i}</p>",
                 "nli": [0, 0], "token_f1": 0, "stratum": s} for i in range(n)]
    return out


def test_sample_is_deterministic_and_passes_unfilled_quota_on():
    pairs = _pairs({"nli_mutual": 3, "nli_either": 100, "token": 100, "low": 100})
    a, b = human_eval.sample(pairs, 40), human_eval.sample(pairs, 40)
    assert a == b
    assert len(a) == 40
    assert sum(p["stratum"] == "nli_mutual" for p in a) == 3      # all there are
    assert len({p["item"] for p in a}) == 40


def test_sample_keeps_one_row_per_distinct_pair():
    pairs = _pairs({"low": 5})
    pairs += [dict(p, model="other") for p in pairs]                # the same pair from two generators
    assert len(human_eval.sample(pairs, 50)) == 5


@needs_cqa
def test_lead_in_is_shown_for_list_items():
    from study import cqa

    doc = next(d for d in cqa.documents() if sum(cqa.split_element(e)[0] == "li" for e in d.elements) > 3)
    k = max(i for i, e in enumerate(doc.elements) if cqa.split_element(e)[0] == "li")
    shown = human_eval.in_context(doc.elements[k], doc)
    assert shown.startswith("[") and shown.endswith(cqa.split_element(doc.elements[k])[1])


# --------------------------------------------------------------------------- #
# Chunkers added for the revision
# --------------------------------------------------------------------------- #


def _doc(*elements: str):
    from study.cqa import Doc

    return Doc(index=0, url="u", title="t", elements=tuple(elements))


def test_rulex_keeps_list_with_lead_in_and_exception_with_rule():
    from study import cqa

    doc = _doc("<p>You can apply if:</p>", "<li>you are over 18</li>", "<li>you live in the UK</li>",
               "<p>The fee is paid online.</p>", "<p>Unless you are exempt, you must pay it.</p>",
               "<h2>Other help</h2>", "<p>Call the helpline.</p>")
    spans = cqa._rulex_spans(doc, words=20)
    assert any(s <= 0 and e >= 3 for s, e in spans)          # the lead-in with its list
    assert any(s <= 3 and e >= 5 for s, e in spans)          # the rule with its exception
    assert sorted(x for s, e in spans for x in range(s, e)) == list(range(7))


def test_rulex_cuts_an_oversized_unit():
    from study import cqa

    doc = _doc("<p>Rules:</p>", *[f"<li>{'word ' * 10}</li>" for _ in range(6)])
    spans = cqa._rulex_spans(doc, words=20)
    assert len(spans) > 1 and sorted(x for s, e in spans for x in range(s, e)) == list(range(7))


# --------------------------------------------------------------------------- #
# Round-7 analyses: helpers
# --------------------------------------------------------------------------- #


def test_cluster_se_is_zero_without_variation_and_grows_with_it():
    from study import round7

    doc = {"a": 0, "b": 0, "c": 1, "d": 1}
    assert round7._cluster_se({k: 0.1 for k in doc}, doc) == pytest.approx(0.0)
    assert round7._cluster_se({"a": 1, "b": 1, "c": -1, "d": -1}, doc) > 0


def test_consistency_rule_drops_only_the_answers_own_lines():
    from study import round7

    rec = {"answers": [["yes", ["e1", "c1"]], ["no", ["c2"]]], "evidence": ["e1"]}
    assert round7._consistency(rec) == [("yes", ("c1",)), ("no", ("c2",))]


def test_signed_points_use_a_typographic_minus():
    from study import report

    assert report._signed_pts(-1.24) == "$-$1.2"
    assert report._signed_pts(0.04) == "0.0"
    assert report._signed_pts(2.0) == "+2.0"
