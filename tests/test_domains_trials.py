"""TrialGPT / SIGIR clinical-trial loader: criterion splitting, criterion matching, the pair rule.

Synthetic cases only, except the last tests, which skip unless ``data/external/trials`` is present.
"""

from __future__ import annotations

import pytest

from study import cqa
from study.domains import trials as T

FIELD = ("inclusion criteria: \n\n Age 18 or older. \n\n Diagnosis of type 2 diabetes; \n\n - \n\n"
         " Key inclusion criteria: \n\n Patients who do not meet the inclusion criteria of the parent "
         "study for any reason \n\n ")


# --------------------------------------------------------------------------- #
# Splitter
# --------------------------------------------------------------------------- #


def test_split_follows_trialgpt_blank_line_rule():
    assert T.split_criteria(FIELD) == [
        "Age 18 or older.",
        "Diagnosis of type 2 diabetes;",
        "Patients who do not meet the inclusion criteria of the parent study for any reason",
    ]


def test_split_drops_short_blocks_and_headers_but_keeps_long_criteria_with_the_phrase():
    assert T.split_criteria(": \n\n abc \n\n Exclusion Criteria: \n\n Pregnancy") == ["Pregnancy"]
    assert T.is_header_block("Phase II inclusion criteria:")
    assert T.is_header_block("inclusion criteria for subjects with muscle atrophy:")    # 8 words
    long = "Individuals who do not meet the inclusion criteria for being a case or control."
    assert not T.is_header_block(long)
    assert T.split_criteria(long) == [long]


def test_split_handles_empty_and_single_newlines():
    assert T.split_criteria("") == []
    assert T.split_criteria(None) == []
    # a single newline is not a criterion boundary (TrialGPT splits on blank lines only)
    assert T.split_criteria("Age > 18\nand < 65 \n\n Consent") == ["Age > 18\nand < 65", "Consent"]


def test_trial_elements_layout_and_criterion_positions():
    meta = {"brief_title": "A trial ", "diseases_list": ["Asthma", "COPD"], "drugs_list": [],
            "brief_summary": "Tests a drug.", "inclusion_criteria": FIELD,
            "exclusion_criteria": ": \n\n Pregnancy \n\n Smoker."}
    el, where = T.trial_elements(meta)
    assert el[:3] == ["<p>Title: A trial</p>", "<p>Target diseases: Asthma, COPD</p>", "<p>Summary: Tests a drug.</p>"]
    assert el[3] == "<h2>Inclusion criteria</h2>"
    assert [el[i] for i in where["inclusion"]] == [f"<li>{c}</li>" for c in T.split_criteria(FIELD)]
    assert el[where["exclusion"][0] - 1] == "<h2>Exclusion criteria</h2>"
    assert [cqa.split_element(el[i]) for i in where["exclusion"]] == [("li", "Pregnancy"), ("li", "Smoker.")]
    # no exclusion criteria -> no empty exclusion heading
    el2, where2 = T.trial_elements({**meta, "exclusion_criteria": ""})
    assert "<h2>Exclusion criteria</h2>" not in el2 and where2["exclusion"] == []


# --------------------------------------------------------------------------- #
# Criterion matching tiers
# --------------------------------------------------------------------------- #

OWN = ["Inability to give consent.", "Patients undergoing carotid endarterectomy or",
       "Patients presenting with trauma, patients with cardiogenic shock, and patients with sepsis.",
       "- Laboratory values as follows:", "Hemoglobin >= 100 g/L", "Platelets >= 100,000",
       "patient speaks and understands Finnish of Swedish", "Pregnancy.", "Pregnancy."]
OTHER = ["Visible skin disease"]


@pytest.mark.parametrize("text,tier,idx", [
    ("Inability to give consent.", "exact", [0]),
    ("Inability  to give\nconsent.", "whitespace", [0]),
    ("inability to give consent", "case_punct", [0]),
    ("Patients undergoing carotid endarterectomy", "case_punct", [1]),
    ("patients with cardiogenic shock", "contained", [2]),
    ("Laboratory values as follows Hemoglobin >= 100 g/L Platelets >= 100,000", "span", [3, 4, 5]),
    ("patient speaks and understands Finnish or Swedish", "near", [6]),
    ("Pregnancy.", "exact_duplicate", [7]),
])
def test_match_tiers(text, tier, idx):
    got_tier, which, got_idx, _ = T.match_criterion(text, OWN, OTHER)
    assert (got_tier, which, got_idx) == (tier, "own", idx)


def test_match_other_section_none_and_unmatched():
    assert T.match_criterion("Visible skin disease", OWN, OTHER)[:3] == ("other_section", "other", [0])
    for empty in (None, "None", "none", "  "):
        assert T.match_criterion(empty, OWN, OTHER)[0] == "no_criterion"
    assert T.match_criterion("Completely unrelated requirement about kidneys", OWN, OTHER)[0] == "unmatched"


def test_contained_in_two_elements_is_not_resolved_by_containment():
    tier = T.match_criterion("shock", ["septic shock", "cardiogenic shock"], [])[0]
    assert tier != "contained"


def test_span_needs_enough_coverage():
    # one short element inside a long annotated text is not a span
    text = "Consent and a long description of many other requirements that are not elements at all here"
    assert T.match_criterion(text, ["Consent", "Unrelated"], [])[0] != "span"


# --------------------------------------------------------------------------- #
# Pair rule and note cleaning
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("labels,kind", [
    (["included", "not excluded"], "unconditional"),
    (["included", "not enough information", "not excluded"], "conditional"),
    (["included", "not enough information", "excluded"], "ineligible"),
    (["included", "not included", "not enough information"], "ineligible"),
    (["not enough information", "not excluded"], "no_included"),
    (["not applicable", "not excluded"], "no_included"),
    (["included", "not applicable"], "unconditional"),
    (["not included", "not excluded"], "ineligible"),        # ineligible takes precedence
])
def test_pair_rule(labels, kind):
    assert T.pair_rule(labels) == kind


def test_pair_rule_rejects_unknown_labels():
    with pytest.raises(ValueError):
        T.pair_rule(["included", "maybe"])


def test_clean_note_strips_numbers_and_trialgpt_consent_sentence():
    note = ("0. A 58-year-old woman presents with chest pain.\n1. She has 2. degree burns.\n"
            f"2. {T.CONSENT_SENTENCE}")
    assert T.clean_note(note) == "A 58-year-old woman presents with chest pain. She has 2. degree burns."


# --------------------------------------------------------------------------- #
# Real data (skips when absent)
# --------------------------------------------------------------------------- #

_needed = ("criterion_annotations.parquet", "sigir_corpus.jsonl", "sigir_qrels.tsv", "sigir_queries.jsonl")
real = pytest.mark.skipif(not all((T.ROOT / n).exists() for n in _needed),
                          reason="TrialGPT data not downloaded (study.domains.trials.fetch())")


@real
def test_load_structure_and_rule_on_real_data():
    pytest.importorskip("pyarrow")
    c = T.load()
    counts = c.check()
    assert counts["questions"] == counts["conditional"] + counts["unconditional"] > 0
    n = c.notes
    assert n["annotation_rows"] == 1015 and n["annotated_pairs"] == 105
    assert n["match_tiers"].get("unmatched", 0) == 0
    assert n["dropped_ineligible"] + n["dropped_no_included"] + counts["questions"] \
        + n["dropped_unconditional_incomplete"] + n["dropped_no_answer_element"] == 105
    for q in c.questions:
        assert T.pair_rule(q.meta["labels"].keys()) == q.kind
        assert all(d == q.answer[0][0] for d, _ in (*q.answer, *q.conditions))      # one trial
        d = c.docs[q.answer[0][0]]
        assert all(d.elements[e].startswith("<li>") for _, e in (*q.answer, *q.conditions))
        if q.kind == "unconditional":
            assert q.meta["coverage"] == 1.0
    assert T.load() is c                                                             # cached
