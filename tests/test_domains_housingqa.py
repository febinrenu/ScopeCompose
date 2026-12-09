"""Housing Statute QA loader: citation parsing, element cutting and the answer/condition rule.

The parser cases are real caveat and gold-citation strings from ``reglab/housing_qa`` ``questions.json``.
Only the last test needs the 3.4 GB statute corpus; it is skipped when the file is absent.
"""

import pytest

from study.domains import housingqa as h


def _cites(text, state=""):
    return [(c.title, c.words, c.section, c.subsections) for c in h.parse_citations(text, state)]


# --------------------------------------------------------------------------- #
# Citation parser on real caveats
# --------------------------------------------------------------------------- #

CAVEATS = [
    # (state, caveat, [(title, section, subsections)])
    ("California", "A registered process server may execute the writ if the sheriff or marshal fails to do so. "
                   "Cal. Civil Procedure code § 715.040(a).",
     [("", "715.040", (("a",),))]),
    ("Connecticut", "These protections apply only to sales relating to conversion to condominiums. "
                    "See Conn. Gen. Stat. § 47-88b(b), (f), (g).",
     [("", "47-88b", (("b",), ("f",), ("g",)))]),
    ("New Hampshire", "For evictions due to nonpayment, the landlord and tenant can enter into a payment agreement, "
                      "filed with the court, which will prevent issuance of the writ so long as the tenant tenders "
                      "rent in accordance with the agreement. N.H. Rev. Stat. § 540:13-c(II).",
     [("", "540:13-c", (("ii",),))]),
    ("Illinois", "The summons in an emergency eviction requires information on what the defendant should be "
                 "prepared to present at the hearing. 735 Ill. Comp. Stat. 5/9-118.",
     [("735", "5/9-118", ())]),
    ("Delaware", "The notice requirement is only for evictions for material breach. Del Code tit. 25 § 5513.",
     [("25", "5513", ())]),
    ("Maine", "The causes for eviction stated apply to tenancies where the lease does not include a provision to "
              "terminate the tenancy. 14 M.R.S.A. § 6001(1-B).",
     [("14", "6001", (("1-b",),))]),
    ("Missouri", "Execution is stayed only if the tenant pays bond. Mo. Rev. Stat. § 512.190(1), § 534.350, § 535.110.",
     [("", "512.190", (("1",),)), ("", "534.350", ()), ("", "535.110", ())]),
    ("Maryland", "For nonpayment actions, personal service and mail, and posting and mail is permitted. "
                 "Md. Code, Real Property § 8-401(b)(3)-(4). For holdover and breach actions, only personal service "
                 "is permitted. Md. Code, Real Property § 8-402(b)(1)(ii); § 8-402.1(a)(2)",
     [("", "8-401", (("b", "3"), ("b", "4"))), ("", "8-402", (("b", "1", "ii"),)),
      ("", "8-402.1", (("a", "2"),))]),
    ("Vermont", "Injunctive relief is an available remedy for an illegal eviction generally, but not explicitly for a "
                "retaliatory eviction. Vt. Stat. tit. 9, §4464 (a); Vt. Stat. tit. 9, §4465 (b).",
     [("9", "4464", (("a",),)), ("9", "4465", (("b",),))]),
    ("Massachusetts", "Information on how to cure is only required on a notice terminating an estate at will for "
                      "nonpayment. Mass. Gen. Laws ch. 186 § 12.",
     [("186", "12", ())]),
    ("Colorado", "A landlord need not accept a cure for repeat breaches. Colo. Rev. Stat. § 13-40-104(1)(e.5)(II).",
     [("", "13-40-104", (("1", "e.5", "ii"),))]),
    ("Oklahoma", '"The sheriff of the county or the law enforcement agency of the city or town in which the premises '
                 'are located" may be summoned to assist with execution. Okla. Stat. tit. 12 § 1148.10A.',
     [("12", "1148.10a", ())]),
    ("Idaho", "If the breach involves subletting the home or committing waste, the landlord is not required to accept "
              "a tenant's attempt to cure. Idaho Code § 6-303 (4).",
     [("", "6-303", (("4",),))]),
    ("New Jersey", "Extended notice is required when the dwelling unit use is being converted to another use. "
                   "N.J. Stat 2A:18-61.27.",
     [("", "2a:18-61.27", ())]),
    ("California", "Tenants receive protections for domestic violence and calling for emergency assistance only if "
                   "they meet certain documentation requirements. Cal. Civil Procedure Code § 1161.3(a)-(b), § 1946.8.",
     [("", "1161.3", (("a",), ("b",))), ("", "1946.8", ())]),
]


@pytest.mark.parametrize("state,text,want", CAVEATS, ids=[f"{s}-{i}" for i, (s, _, _) in enumerate(CAVEATS)])
def test_caveat_citations(state, text, want):
    got = [(t, s, subs) for t, _, s, subs in _cites(text, state)]
    assert got == want


def test_no_statute_citation():
    for text in ("During the COVID-19 pandemic, evictions were limited to only certain causes. Executive Order 9T(1)(a).",
                 "See the caution note in question 12.2 for instances where notice is not required.",
                 "During the COVID-19 pandemic, certain eviction actions are suspended until February 14, 2021. "
                 "Seventeenth Proclamation related to the COVID-19 emergency."):
        assert h.parse_citations(text, "Connecticut") == []


def test_code_words_and_prose():
    (c,) = h.parse_citations("A registered process server may execute the writ if the sheriff or marshal fails to "
                             "do so. Cal. Civil Procedure code § 715.040(a).", "California")
    assert c.words == ("civil", "procedure")          # no words from the sentence before
    (c,) = h.parse_citations("MD. CODE, REAL PROPERTY § 8-401", "Maryland")
    assert c.words == ("real", "property")


def test_mis_decoded_section_sign_and_gold_case():
    assert _cites("CONN. GEN. STAT. � 47-88B(G)")[0][2:] == ("47-88b", (("g",),))
    assert _cites("Va. Code Â§ 55.1-1245.")[0][2:] == ("55.1-1245", ())
    assert _cites("ALASKA STAT. § 09.45.105")[0][2] == "9.45.105"          # leading zero
    assert _cites("KAN. STAT. § 58-25,120")[0][2] == "58-25,120"            # Kansas comma numbering
    assert h.corpus_cite("KS Stat § 58-25,120 (2021)", "Kansas").section == "58-25,120"
    assert _cites("ME. REV. STAT. TIT. 14, § 6024-A(1)-(2)")[0] == ("14", (), "6024-a", (("1",), ("2",)))


def test_corpus_citations():
    cases = {
        ("12 OK Stat § 12-1148.1 (2021)", "Oklahoma"): ("12", (), "1148.1"),
        ("MA Gen L ch 239 § 2A (2021)", "Massachusetts"): ("239", (), "2a"),
        ("735 ILCS 5/9-102", "Illinois"): ("735", (), "5/9-102"),
        ("CA Civ Pro Code § 1161b (2021)", "California"): ("", ("civ", "pro"), "1161b"),
        ("30-A ME Rev Stat § 6005 (2021)", "Maine"): ("30-a", (), "6005"),
        ("9 V.S.A. § 4467", "Vermont"): ("9", (), "4467"),
        ("CT Gen Stat § 19a-109. (Formerly Sec. 19-65) (2020)", "Connecticut"): ("", (), "19a-109"),
        ("LA Civ Code art. 2686 (2021)", "Louisiana"): ("", ("civ",), "2686"),
    }
    for (cit, state), want in cases.items():
        c = h.corpus_cite(cit, state)
        assert (c.title, c.words, c.section) == want, cit


def test_resolve_prefers_title_gold_and_code_words():
    rows = [h.Row(1, "Maryland", "MD. State Personnel and Pensions Code Ann. §  8-401 (2021)", "p|a|s"),
            h.Row(2, "Maryland", "MD. Real Property Code Ann. §  8-401 (2021)", "p|b|s")]
    (c,) = h.parse_citations("Md. Code, Real Property § 8-401.", "Maryland")
    assert h.resolve(c, rows)[0].idx == 2
    vt = [h.Row(3, "Vermont", "32 V.S.A. § 4467", "p|a|s"), h.Row(4, "Vermont", "9 V.S.A. § 4467", "p|b|s")]
    (c,) = h.parse_citations("Vt. Stat. tit. 9, §4467", "Vermont")
    assert h.resolve(c, vt)[0].idx == 4
    (c,) = h.parse_citations("Vt. Stat. § 4467", "Vermont")                  # no title: ambiguous ...
    assert h.resolve(c, vt) == (None, "ambiguous code")
    assert h.resolve(c, vt, prefer={4})[0].idx == 4                          # ... unless one is the gold section
    assert h.resolve(c, []) == (None, "section not in corpus")


# --------------------------------------------------------------------------- #
# Elements, excerpts, subsections
# --------------------------------------------------------------------------- #

CA_1161B = ("1161b.\xa0\xa0(a)\xa0Notwithstanding Section 1161a, a tenant shall be given 90 days’ written notice to "
            "quit pursuant to Section 1162.(b)\xa0In addition to the rights set forth in subdivision (a), the tenancy "
            "may be terminated upon 90 days’ notice if any of the following conditions apply:(1)\xa0The purchaser "
            "will occupy the housing unit as a primary residence.(2)\xa0The lessee is the mortgagor.(c)\xa0The "
            "purchaser shall bear the burden of proof.")


def test_segment_and_markers():
    els = h.segment(CA_1161B)
    assert [h.leading_markers(e) for e in els] == [["a"], ["b"], ["1"], ["2"], ["c"]]
    assert els[2] == "(1) The purchaser will occupy the housing unit as a primary residence."
    # stripped enumerators (Colorado style): breaks survive at sentence ends, "fourteen (14) days" is not cut
    co = "  Such summons may be served as in any civil action.    If personal service cannot be had, fourteen (14) days apply."
    assert h.segment(co) == ["Such summons may be served as in any civil action.",
                             "If personal service cannot be had, fourteen (14) days apply."]
    assert len(h.segment("See Sec. 9-210 and U.S. Code 5 for the rule. Then it ends.")) == 2
    assert h.segment("534.350. Execution may issue. 1. It is stayed.") == ["534.350. Execution may issue.",
                                                                         "1. It is stayed."]


def test_locate_ignores_stripped_enumerators():
    els = ["Such summons may be served by personal service as in any civil action.",
           "A copy of the complaint must be served with the summons.",
           "If personal service cannot be had, posting is allowed."]
    found, share, how = h.locate("(1) Such summons may be served by personal service as in any civil action. "
                                 "A copy of the complaint must be served with the summons.", els)
    assert found == (0, 1) and share == 1.0 and how == "exact"
    assert h.locate("(b) Something the section does not say at all, anywhere in it.", els)[::2] == ((), "")


def test_locate_aligns_amended_text():
    # NE § 20-318: the 2021 text inserted "disability," into the list the excerpt quotes
    els = ["Except as exempted by section 20-322, it shall be unlawful to:",
           "(1) Refuse to sell or rent after the making of a bona fide offer, refuse to show, or refuse to receive "
           "and transmit an offer for a dwelling to any person because of race, color, religion, national origin, "
           "disability, familial status, or sex;",
           "(2) Discriminate against any person in the terms of sale or rental of a dwelling."]
    found, share, how = h.locate("(1) Refuse to sell or rent after the making of a bona fide offer, refuse to show, "
                                 "or refuse to receive and transmit an offer for a dwelling to any person because "
                                 "of race, color, religion, national origin, familial status, or sex;", els)
    assert found == (1,) and how == "aligned" and share > 0.9


def test_find_subsection():
    els = h.segment(CA_1161B)
    assert h.find_subsection(("b",), els) == (1, 2, 3)          # (b) with its (1) and (2)
    assert h.find_subsection(("b", "2"), els) == (3,)
    assert h.find_subsection(("c",), els) == (4,)
    assert h.find_subsection(("f",), els) == ()


# --------------------------------------------------------------------------- #
# The answer / condition rule
# --------------------------------------------------------------------------- #


def _gold(idx, elements, sub=None):
    cite = h.parse_citations(f"X § 1{sub or ''}")[0]
    return h._Gold(citation="", idx=idx, elements=elements, cite=cite)


def test_split_gold():
    a, c = h.split_gold([(0, 1), (0, 2), (1, 0)], [(0, 2)])
    assert a == [(0, 1), (1, 0)] and c == [(0, 2)]
    a, c = h.split_gold([(0, 1)], [(0, 1)])                     # every gold element is caveat-cited
    assert a == [(0, 1)] and c == [(0, 1)]
    a, c = h.split_gold([(0, 1)], [(3, 4)])                     # condition outside the gold
    assert a == [(0, 1)] and c == [(3, 4)]


def test_caveat_elements_rules():
    row = h.Row(7, "California", "CA Civ Pro Code § 1161b (2021)", "p|c|s")
    els = h.segment(CA_1161B)
    golds = [_gold(7, (0,), "(a)"), _gold(7, (2,), "(b)(1)")]
    cite = lambda s: h.parse_citations(s)[0]
    assert h._caveat_elements(cite("X § 1(a)"), row, els, golds) == ({0}, "gold same subsection")
    assert h._caveat_elements(cite("X § 1(b)"), row, els, golds) == ({2}, "gold deeper subsection")
    assert h._caveat_elements(cite("X § 1(c)"), row, els, golds) == ({4}, "enumerator search")
    assert h._caveat_elements(cite("X § 1(b)(1)(A)"), row, els, golds) == ({2}, "gold shallower subsection")
    assert h._caveat_elements(cite("X § 1(q)"), row, els, golds)[0] == set()
    # a section-only citation: the gold in that section; else only a one-element section
    assert h._caveat_elements(cite("X § 1"), row, els, golds) == ({0, 2}, "section: gold in section")
    assert h._caveat_elements(cite("X § 1"), row, els, []) == (set(), "section only, several elements, no gold")
    assert h._caveat_elements(cite("X § 1"), row, ["One sentence only."], []) == ({0}, "section: single element")


# --------------------------------------------------------------------------- #
# The real collection (needs the corpus)
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not (h.HERE / "statutes.tsv").exists(), reason="statutes.tsv (3.4 GB) not downloaded")
def test_collection_checks():
    col = h.load()
    counts = col.check()
    assert counts["conditional"] > 0 and counts["unconditional"] > 0
    for q in col.questions:
        assert q.scope and all(d in q.scope for d, _ in (*q.answer, *q.conditions))
        assert len({col.docs[d].url for d in q.scope}) > 0
        assert q.meta["state"] not in h.EXCLUDED_STATES
        assert bool(q.meta["caveat"]) == (q.kind == "conditional")
