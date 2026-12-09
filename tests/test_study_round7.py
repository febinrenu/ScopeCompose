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
