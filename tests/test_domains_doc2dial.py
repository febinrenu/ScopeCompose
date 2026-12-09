"""doc2dial loader: the window rule on synthetic dialogues, element tagging, and (if the data is
present) the loaded collection."""

from __future__ import annotations

import pytest

from study.domains import doc2dial as m


def T(role, da, utt="", pre=(), sol=()):
    refs = [{"sp_id": s, "label": "precondition"} for s in pre] + [{"sp_id": s, "label": "solution"} for s in sol]
    return {"role": role, "da": da, "utterance": utt, "references": refs}


def ident(sp):
    return int(sp)


def test_window_collects_preconditions_of_both_roles_since_last_solution():
    turns = [
        T("user", "query_condition", "I want to transfer benefits.", pre=["4"]),
        T("agent", "query_condition", "Are you on active duty?", pre=["6"]),
        T("user", "response_positive", "Yes.", pre=["6"]),
        T("agent", "respond_solution", "You can transfer them.", sol=["5"]),
        T("user", "query_solution", "How do I apply?", sol=["9", "10"]),
        T("agent", "respond_solution", "Apply online.", sol=["10", "9"]),
    ]
    w = m.windows(turns)
    assert [x["turn"] for x in w] == [3, 5]
    assert w[0]["window"] == (0, 1, 2, 3) and w[0]["answer"] == ["5"] and w[0]["conditions"] == ["4", "6"]
    assert w[0]["users"] == [0, 2]
    # the second window starts after the first solution turn; user "solution" refs are not conditions
    assert w[1]["window"] == (4, 5) and w[1]["conditions"] == [] and w[1]["answer"] == ["10", "9"]

    kept, dropped = m.dialogue_questions(turns, ident)
    assert [q["answer"] for q in kept] == [[5], [9, 10]]
    assert [q["conditions"] for q in kept] == [[4, 6], []]
    assert kept[0]["query"] == "I want to transfer benefits. Yes." and kept[0]["scenario"] == "Yes."
    assert kept[1]["query"] == "How do I apply?" and kept[1]["scenario"] == ""
    assert not +dropped


def test_precondition_on_the_solution_turn_itself_counts_and_repeats_are_merged():
    turns = [
        T("user", "query_condition", "What if I moved?", pre=["3", "3"]),
        T("agent", "query_condition", "Did you move abroad?", pre=["3"]),
        T("user", "response_negative", "No.", pre=["3"]),
        T("agent", "respond_solution", "Then update your address.", pre=["7"], sol=["8", "8"]),
    ]
    (w,) = m.windows(turns)
    assert w["conditions"] == ["3", "7"] and w["answer"] == ["8"]


def test_agent_turn_without_solution_does_not_close_a_window():
    turns = [
        T("user", "query_condition", "Hi.", pre=["1"]),
        T("agent", "respond_solution", "Hello.", sol=["2"]),
        T("agent", "query_condition", "Are you over 18?", pre=["5"]),
        T("user", "response_positive", "Yes.", pre=["5"]),
        T("agent", "respond_solution", "You qualify.", sol=["6"]),
    ]
    w = m.windows(turns)
    assert w[1]["window"] == (2, 3, 4) and w[1]["conditions"] == ["5"]


def test_window_without_user_turn_gives_no_question():
    turns = [
        T("user", "query_solution", "How?", sol=["2"]),
        T("agent", "respond_solution", "Like this.", sol=["2"]),
        T("agent", "respond_solution", "And also this.", pre=["1"], sol=["3"]),
    ]
    kept, dropped = m.dialogue_questions(turns, ident)
    assert [q["answer"] for q in kept] == [[2]]
    assert dropped["no_user_utterance"] == 1


def test_heading_spans_are_never_gold_but_still_bound_windows():
    heads = {"1", "4"}

    def element_of(sp):
        return None if sp in heads else int(sp)

    turns = [
        T("user", "query_condition", "Tell me about loans.", pre=["1"]),
        T("agent", "respond_solution", "See the section.", sol=["4"]),        # all-heading answer: no question
        T("user", "query_condition", "If I am a student?", pre=["5"]),
        T("agent", "query_condition", "Want to know about grants?", pre=["4"]),
        T("user", "response_positive", "Sure.", pre=["4"]),
        T("agent", "respond_solution", "You get a grant.", sol=["6"]),
    ]
    kept, dropped = m.dialogue_questions(turns, element_of)
    assert len(kept) == 1
    q = kept[0]
    assert q["window"] == (2, 3, 4, 5)          # window starts after the all-heading solution turn
    assert q["answer"] == [6] and q["conditions"] == [5]
    assert q["query"] == "If I am a student? Sure."
    assert dropped["no_answer_element"] == 1
    assert dropped["heading_precondition_refs"] == 2   # "1" in the first window, "4" in the second
    assert dropped["heading_solution_refs"] == 1


def test_condition_that_is_also_the_answer_is_kept_in_conditions():
    turns = [
        T("agent", "query_condition", "Do you need documents?", pre=["3"]),
        T("user", "response_positive", "Yes."),
        T("agent", "respond_solution", "We may ask for these:", sol=["3", "4"]),
    ]
    (q,) = m.dialogue_questions(turns, ident)[0]
    assert q["conditions"] == [3] and q["answer"] == [3, 4]


def test_span_elements_and_list_items():
    html = ('<main><h2 text_id="1">How to apply</h2><div><u text_id="2">Do this:</u></div>'
            '<ul><li><u><u text_id="3">If you are a Veteran ,</u><u text_id="4">or</u></u></li></ul>'
            '<br><p><u text_id="5">Done.</u></p></main>')
    assert m.list_item_spans(html) == {"3", "4"}
    assert m.span_element({"tag": "h2", "text_sp": "\n\nHow to apply \n"}, False) == "<h2>How to apply</h2>"
    assert m.span_element({"tag": "h6", "text_sp": "Small"}, False) == "<h4>Small</h4>"
    assert m.span_element({"tag": "u", "text_sp": "If you are a  Veteran , "}, True) == "<li>If you are a Veteran ,</li>"
    assert m.span_element({"tag": "u", "text_sp": "Done. "}, False) == "<p>Done.</p>"
    assert m._doc_title("VA home loans | Veterans Affairs#2") == "VA home loans | Veterans Affairs"


def _data_present() -> bool:
    return all((m.HERE / f).exists() for f in ("doc2dial_doc.json", "doc2dial_dial_train.json",
                                                "doc2dial_dial_validation.json"))


@pytest.mark.skipif(not _data_present(), reason="doc2dial data not fetched")
def test_loaded_collection():
    from study import cqa

    c = m.load()
    counts = c.check()
    assert counts["docs"] == 488 and counts["elements"] == 35659
    assert counts["questions"] == counts["conditional"] + counts["unconditional"] > 0
    for q in c.questions[:2000]:
        assert q.scope == () and q.meta["split"] in m.SPLITS
        for d, i in (*q.answer, *q.conditions):
            assert cqa.split_element(c.docs[d].elements[i])[0] in ("p", "li")   # headings are never gold
