"""Tests for ``study.domains.transfer``: each mapping on small synthetic records, then the real data
(skipped when it has not been downloaded)."""

from __future__ import annotations

import json

import pytest

from study.domains import transfer as t

# --------------------------------------------------------------------------------------- interface


def test_interface():
    assert set(t.SOURCES) == set(t.DATASETS) == set(t.AGREEMENT)
    assert all(v.strip() for v in t.AGREEMENT.values())
    p = t.TPair("x", "dnli", "", "a", "c", 1, "weakener", "snli")
    with pytest.raises(Exception):
        p.label = 0  # frozen
    with pytest.raises(KeyError):
        t.pairs("nope")


# -------------------------------------------------------------------------------------------- dnli

def _d(kind, update, hyp="H.", premise="P.", impossible=False, **kw):
    return {"Premise": premise, "Hypothesis": hyp, "Update": update, "UpdateType": kind,
            "UpdateTypeImpossible": impossible, **kw}


def test_dnli_mapping_snli_atomic():
    recs = [_d("weakener", "U1"), _d("strengthener", "U2"), _d("weakener", "", impossible=True),
            _d("weakener", "U1"), _d("strengthener", "  ")]
    ps = t.dnli_pairs(recs, "snli")
    assert [(p.anchor, p.candidate, p.label, p.category, p.group, p.query) for p in ps] == [
        ("P. H.", "U1", 1, "weakener", "snli", ""), ("P. H.", "U2", 0, "strengthener", "snli", "")]
    assert [p.id for p in ps] == ["dnli/snli/0", "dnli/snli/1"]          # duplicate (line 3) dropped


def test_dnli_social_uses_rule_of_thumb_without_situation(monkeypatch):
    rec = {"Hypothesis": "It's good to help.", "SocialChemROT": "It's good to help.",
           "SocialChemSituation": "helping my friend move", "Update": "they are abusive",
           "UpdateType": "weakener", "UpdateTypeImpossible": False}
    (p,) = t.dnli_pairs([rec], "social")
    assert (p.anchor, p.query, p.label) == ("It's good to help.", "", 1)
    monkeypatch.setattr(t, "SOCIAL_SITUATION_AS_QUERY", True)
    (p,) = t.dnli_pairs([rec], "social")
    assert p.query == "helping my friend move"


def test_dnli_unknown_type_raises():
    with pytest.raises(ValueError):
        t.dnli_pairs([_d("neutral", "U")], "snli")


# ------------------------------------------------------------------------------------------- sharc

SNIPPET = ("## Items that qualify\n\nYou may be able to apply zero VAT when you sell the following to a charity:\n\n"
           "* medicine or ingredients for medicine\n* lifeboats and associated equipment\n* or\n"
           "Contact the U.S. Office first. You may get a refund if you paid too much.")


def test_sharc_units():
    u = t.sharc_units(SNIPPET)
    assert u == [("heading", "Items that qualify"),
                 ("sentence", "You may be able to apply zero VAT when you sell the following to a charity:"),
                 ("bullet", "medicine or ingredients for medicine"),
                 ("bullet", "lifeboats and associated equipment"),
                 ("sentence", "Contact the U.S. Office first."),        # no split after "U.S."
                 ("clause", "You may get a refund"),
                 ("clause", "if you paid too much.")]


def test_sharc_clauses():
    assert t.sharc_clauses("If you're single and under 35, you can only get a room.") == [
        "If you're single and under 35,", "you can only get a room."]
    assert t.sharc_clauses("Check if you're eligible before you start.") == [
        "Check if you're eligible before you start."]
    assert t.sharc_clauses("You can apply if you work, but if you live with a partner, only one can.") == [
        "You can apply", "if you work,", "but if you live with a partner, only one can."]
    assert t.sharc_clauses("Pay if late.") == ["Pay if late."]          # too short to cut


def test_sharc_align():
    units = [u for _, u in t.sharc_units(SNIPPET)]
    assert t.sharc_align("Are you selling lifeboats and associated equipment?", units) == 3
    assert t.sharc_align("Is it medicine?", units) == 2
    assert t.sharc_align("Did you pay too much?", units) == 6
    assert t.sharc_align("Are you a farmer?", units) is None
    assert t.sharc_align("Are you?", units) is None                     # no content token


def test_sharc_tree_and_pairs():
    utts = [
        {"utterance_id": "u1", "tree_id": "T", "source_url": "https://www.gov.uk/vat", "snippet": SNIPPET,
         "question": "Can I apply zero VAT?", "scenario": "", "answer": "Is it medicine?",
         "history": [{"follow_up_question": "Are you selling lifeboats and associated equipment?",
                      "follow_up_answer": "No"}], "evidence": []},
        {"utterance_id": "u2", "tree_id": "T", "source_url": "https://www.gov.uk/vat", "snippet": SNIPPET,
         "question": "Can I apply zero VAT?", "scenario": "", "answer": "Yes", "history": [],
         "evidence": [{"followup_question": "Did you pay too much?", "followup_answer": "Yes"}]},
        {"utterance_id": "neg", "tree_id": "T", "source_url": "https://www.gov.uk/vat", "snippet": SNIPPET,
         "question": "Have I logged out?", "scenario": "", "answer": "Irrelevant", "history": [], "evidence": []},
    ]
    trees = t.sharc_trees(utts, {"neg"})
    assert len(trees) == 1 and trees[0]["followups"] == {
        "Is it medicine?", "Are you selling lifeboats and associated equipment?", "Did you pay too much?"}
    info = t.sharc_tree(trees[0]["snippet"], trees[0]["question"], trees[0]["followups"])
    assert info["conditions"] == [2, 3, 6]
    assert (info["anchor"], info["anchor_rule"]) == (1, "question_match")
    ps = t.sharc_pairs(trees, "dev")
    assert [p.id for p in ps] == [f"sharc/dev/T/{i}" for i in (0, 2, 3, 4, 5, 6)]
    assert [p.label for p in ps] == [0, 1, 1, 0, 0, 1]
    assert {p.group for p in ps} == {"gov.uk"} and {p.query for p in ps} == {"Can I apply zero VAT?"}
    assert all(p.anchor.startswith("You may be able to apply zero VAT") for p in ps)
    assert {p.category for p in ps if p.label} == {"condition"}


def test_sharc_anchor_fallbacks():
    info = t.sharc_tree("# Heading\nAlpha beta gamma.", "Unrelated words?", [])
    assert (info["anchor"], info["anchor_rule"]) == (0, "first_free_unit")
    info = t.sharc_tree("Alpha beta gamma.", "Alpha?", ["Is it alpha beta gamma?"])
    assert (info["anchor"], info["anchor_rule"]) == (0, "first_unit_all_conditions")
    assert t.sharc_pairs([{"tree_id": "x", "snippet": "Alpha beta gamma.", "question": "Alpha?",
                           "url": "https://a.org/", "followups": set()}], "dev") == []


def test_sharc_tree_conflict_raises():
    u = {"utterance_id": "a", "tree_id": "T", "source_url": "u", "snippet": "S one two.", "question": "Q?",
         "answer": "Yes", "history": [], "evidence": []}
    with pytest.raises(ValueError):
        t.sharc_trees([u, {**u, "utterance_id": "b", "snippet": "Other text here."}], set())


# --------------------------------------------------------------------------------------- microtext

XML = """<?xml version='1.0' encoding='UTF-8'?>
<arggraph id="micro_x">
  <edu id="e1"><![CDATA[Claim one.]]></edu>
  <edu id="e2"><![CDATA[Objection two.]]></edu>
  <edu id="e3"><![CDATA[But undercut three.]]></edu>
  <edu id="e4"><![CDATA[and linked four.]]></edu>
  <edu id="e5"><![CDATA[Support five.]]></edu>
  <adu id="a1" type="pro"/><adu id="a2" type="opp"/><adu id="a3" type="pro"/>
  <adu id="a4" type="pro"/><adu id="a5" type="pro"/>
  <edge id="c6" src="e1" trg="a1" type="seg"/><edge id="c7" src="e2" trg="a2" type="seg"/>
  <edge id="c8" src="e3" trg="a3" type="seg"/><edge id="c9" src="e4" trg="a4" type="seg"/>
  <edge id="c10" src="e5" trg="a5" type="seg"/>
  <edge id="c1" src="a2" trg="a1" type="reb"/>
  <edge id="c2" src="a3" trg="c1" type="und"/>
  <edge id="c3" src="a4" trg="c2" type="add"/>
  <edge id="c4" src="a5" trg="a1" type="sup"/>
  <edge id="c5" src="a5" trg="c4" type="exa"/>
</arggraph>"""


def test_microtext_mapping():
    ps = {p.id.split("/")[-1]: p for p in t.microtext_pairs(XML)}
    assert set(ps) == {"c1", "c2", "c3", "c4", "c5"}
    assert (ps["c1"].anchor, ps["c1"].candidate, ps["c1"].label, ps["c1"].category) == (
        "Claim one.", "Objection two.", 0, "rebut")
    # undercut of relation c1: anchor = source text + " " + target text
    assert (ps["c2"].anchor, ps["c2"].candidate, ps["c2"].label, ps["c2"].category) == (
        "Objection two. Claim one.", "But undercut three.", 1, "undercut")
    # add joins the undercut c2: same anchor, label of the joined relation, category stays "add"
    assert (ps["c3"].anchor, ps["c3"].label, ps["c3"].category) == ("Objection two. Claim one.", 1, "add")
    assert (ps["c4"].label, ps["c4"].category) == (0, "support")
    # example edge pointing at a relation: anchor = that relation's source + target
    assert (ps["c5"].anchor, ps["c5"].label, ps["c5"].category) == ("Support five. Claim one.", 0, "example")
    assert {p.group for p in ps.values()} == {"microtext"} and {p.query for p in ps.values()} == {""}
    assert ps["c2"].id == "microtext/micro_x/c2"


def test_microtext_add_to_support_is_negative():
    xml = XML.replace('trg="c2" type="add"', 'trg="c4" type="add"')
    ps = {p.id.split("/")[-1]: p for p in t.microtext_pairs(xml)}
    assert (ps["c3"].anchor, ps["c3"].label) == ("Claim one.", 0)


# --------------------------------------------------------------------------------------- conflicts

def _res(snippet="", short="", full=""):
    return {"title": "t", "url": "u", "snippet": snippet, "date": "", "response_str": full, "short_text": short}


def test_conflicts_passage():
    assert t.conflicts_passage(_res("A  b.", "c\nd")) == "A b. c d"
    assert t.conflicts_passage(_res("", "", "full text")) == "full text"
    assert t.conflicts_passage(_res()) == ""
    long = " ".join(f"w{i}" for i in range(400))
    assert t.conflicts_passage(_res("", long)).split() == [f"w{i}" for i in range(t.CONFLICTS_WORDS)]


def test_conflicts_pairs():
    q1 = {"question": "Q1?", "conflict_type": "Complementary information",
          "search_results": [_res(f"text {i}") for i in range(9)] + [_res()]}
    q2 = {"question": "Q2?", "conflict_type": "No conflict",
          "search_results": [_res(), _res("same"), _res("same"), _res("other")]}
    ps = t.conflicts_pairs([q1, q2])
    one = [p for p in ps if p.id.startswith("conflicts/0/")]
    assert len(one) == 15 and all(p.label == 1 for p in one)              # first six results only
    assert {p.anchor for p in one} | {p.candidate for p in one} == {f"text {i}" for i in range(6)}
    assert one[0].id == "conflicts/0/0-1" and (one[0].anchor, one[0].candidate) == ("text 0", "text 1")
    two = [p for p in ps if p.id.startswith("conflicts/1/")]
    # empty result skipped; identical pair (same, same) dropped
    assert [(p.id, p.anchor, p.candidate, p.label, p.category, p.group, p.query) for p in two] == [
        ("conflicts/1/0-2", "same", "other", 0, "No conflict", "No conflict", "Q2?"),
        ("conflicts/1/1-2", "same", "other", 0, "No conflict", "No conflict", "Q2?")]


# --------------------------------------------------------------------------------------- real data

def _need(ds):
    if not t.available(ds):
        pytest.skip(f"{ds} data not downloaded")


@pytest.mark.parametrize("ds", t.DATASETS)
def test_real_data_structure(ds):
    _need(ds)
    ps = t.pairs(ds)
    assert ps is t.pairs(ds)                                               # cached
    assert len({p.id for p in ps}) == len(ps)
    assert all(p.dataset == ds and p.label in (0, 1) and p.anchor and p.candidate for p in ps)
    assert 0 < sum(p.label for p in ps) < len(ps)


def test_real_dnli():
    _need("dnli")
    s = t.stats("dnli")
    assert set(s["groups"]) == {"atomic", "snli", "social"}
    assert set(s["categories"]) == {"weakener", "strengthener"}
    assert all(p.query == "" for p in t.pairs("dnli"))


def test_real_microtext():
    _need("microtext")
    s = t.stats("microtext")
    # Peldszus & Stede, Table 4: 263 support, 9 example, 108 rebut, 63 undercut, 21 linked (add)
    assert s["categories"] == {"add": 21, "example": 9, "rebut": 108, "support": 263, "undercut": 63}
    assert s["positives"] == 64                                            # 63 undercuts + 1 add joining one


def test_real_conflicts():
    _need("conflicts")
    ps = t.pairs("conflicts")
    from collections import Counter
    per_q = Counter(p.id.split("/")[1] for p in ps)
    assert len(per_q) == 458 and max(per_q.values()) == 15
    assert all(len(p.anchor.split()) <= t.CONFLICTS_WORDS for p in ps)
    assert {p.category for p in ps if p.label} == {t.CONFLICTS_POSITIVE}


def test_real_sharc():
    _need("sharc")
    ps = t.pairs("sharc")
    assert {p.id.split("/")[1] for p in ps} == {"dev", "test"}
    assert {p.category for p in ps} == {"condition", "other"}
    assert "gov.uk" in {p.group for p in ps}
    info = t.sharc_tree_info()
    assert all(v["anchor_rule"] in ("question_match", "first_free_unit", "first_unit_all_conditions")
               for v in info.values())


def test_sources_files_present_after_fetch():
    if not all(t.available(d) for d in t.DATASETS):
        pytest.skip("data not downloaded")
    assert json.loads((t.ROOT / "conflicts" / "conflicts.jsonl").open(encoding="utf-8").readline())["question"]
