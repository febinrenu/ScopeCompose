"""doc2dial: U.S. government service pages, as a second collection with answer and condition labels.

Source
------
doc2dial v1.0.1 (Feng et al., "doc2dial: A Goal-Oriented Document-Grounded Dialogue Dataset",
EMNLP 2020), https://doc2dial.github.io/file/doc2dial_v1.0.1.zip, CC-BY-3.0. 488 documents from four
sites (``dmv``, ``ssa``, ``studentaid``, ``va``) and crowd-written dialogues about them. ``fetch()``
downloads the official zip into ``data/external/doc2dial/`` and unpacks the five data files; the
zip's SHA-256 is pinned below. Train and validation dialogues are used (the zip also carries a
``test`` file, which is not read here).

How the labels were made
------------------------
Every dialogue turn names the document spans it is grounded in, each labelled ``precondition`` or
``solution``. These labels were not written by the crowd workers who wrote the utterances: they come
from the dialogue *flow* the workers were shown, which a tool generated from a span graph. The paper
(Section 2.1.1, "Processing document contents") says:

    "Then we extract text-spans to create a graph with the spans as nodes and semantic relations
    as edges. Some spans in the graph correspond to a piece of information for solving user
    problems, while some correspond to the conditional context of those solutions, such as SP2 and
    SP1 in Figure 1 respectively. The semantic relations are largely determined by the heuristics
    derived from the document structures (Mukherjee et al., 2003) and semantic connectives (Das et
    al., 2018) between discourse units or clauses. Both spans and semantic relations are labeled
    automatically via our tool. The labels can be reviewed and annotated via crowdsourcing
    platforms, which is also supported by our tool."

In Figure 1, SP1 is "If your clothing has been damaged," and SP2 "you may be able to get money each
year to help you buy new clothes": a *precondition* is the conditional context of a solution, a
*solution* the information that resolves the user's problem. Spans inside a sentence were cut "via
constituency parsers (Joshi et al., 2018)" (Section 2.2). The human check is at the level of the
turn (Section 2.3, "Dialogue flows"): "we also ask the contributors to reject a dialogue turn when it
is considered as infeasible to write a coherent utterance ... Out of 700 sampled dialogue flows,
annotators reject about 4% of the turns. Among the rejected turns, 70% is due to not being able to
interpret the selected span as applicable conditional context for user requests. In this dataset, we
exclude the (sub)dialogues with rejected turns accordingly." The paper does not say the relation
labels themselves were reviewed for this release ("can be reviewed"), and the release's
DATA_README warns: 'labels "precondition"/"solution" are fuzzy annotations that indicate whether a
span is for describing a conditional context or a solution.' So the gold here is heuristic span
relations that survived a crowd feasibility check, not independent human condition labels.

Mapping (fixed, deterministic; no model, nothing annotated anew)
-----------------------------------------------------------------
Documents. One ``cqa.Doc`` per doc2dial document, in (domain, doc_id) order. Its elements are all
the document's spans, ordered by ``start_sp`` (the same order as ``id_sp`` = 1, 2, ...; spans do not
overlap and ``doc_text[start_sp:end_sp] == text_sp`` for every span), text with whitespace runs
collapsed:

* a span whose source ``tag`` is a heading (``h1``..``h6``; 4,057 spans) is a heading element with its
  source level, ``h5``/``h6`` (21 spans) clamped to ``<h4>`` (``cqa`` knows ``h1``..``h4``). doc2dial
  already makes every section title a span of its own, so no heading is inserted: every change of a
  span's ``title`` field is at a heading span, except the first span of 57 documents that open with
  untitled text (``title == ""``);
* a body span (source ``tag == "u"``) that ``doc_html_ts`` places inside an ``<li>`` is ``<li>``;
  every other body span is ``<p>``. (No span lies inside a table.)

Elements are therefore the units the labels refer to: sentence or clause spans, not paragraphs. A
clause split off a sentence ("If you accumulate 11 or more points in 18 months ,") is its own
element, so a chunk boundary can fall between it and the rest of its sentence.

Questions. One ``DQuestion`` per agent turn that references at least one ``solution`` span:

* answer = that turn's ``solution`` spans;
* conditions = the ``precondition`` spans referenced by any turn (user or agent) in the *window*:
  the turns after the previous agent turn that references a ``solution`` span in the same dialogue
  (or after the start of the dialogue) up to and including this turn. This is the clarifying
  exchange before the answer: the user states a situation, or the agent asks whether one holds and
  the user confirms or denies it (both polarities count: either way the answer was given conditional
  on that span);
* heading spans are never gold. A precondition that points at a heading is the agent offering a
  section ("Do you want to know about the reduction of points?") or the user naming the page's
  topic, not a requirement, and a heading is repeated in every chunk's text prefix anyway. These
  references are dropped and counted in ``notes``; an agent turn whose solution spans are all
  headings gives no question (the window boundary is still taken from the raw labels);
* ``query`` = the user utterances of the window, in order, joined by a space (the first is usually
  the request); ``scenario`` = the user utterances after the first. A window with no user utterance
  (the agent continues after its own answer) gives no question: there is no user request to
  retrieve for. Counted in ``notes``;
* ``scope = ()``: the retriever searches all 488 documents;
* ``meta``: split, domain, doc_id, dial_id, turn_id, the agent's dialogue act, the window's turn ids,
  and the user dialogue acts in the window.

A question is conditional iff it keeps at least one condition element. A precondition span that is
also one of the question's solution spans stays in ``conditions`` (``DQuestion.condition_only``
removes it); their number is in ``notes``.

Alternatives considered and rejected:

* *only the turn just before the answer*: loses the agent-question / user-answer pair, which spans
  two turns before the answer (agent ``query_condition``, user ``response_*``, agent solution);
* *whole dialogue*: attaches every precondition of a 14-turn dialogue to every answer in it;
* *same section only* (precondition and solution share a ``title``): a filter on proximity would
  build the stage-1 outcome (is a condition chunked apart from its answer?) into the gold;
  ``notes`` reports how many condition elements share a section with an answer element instead;
* *a ``<h2>`` before each section*: the source's own heading spans already do this, at their level;
* *keeping heading spans as gold*: see above; ``notes`` gives the counts that would change.

Caveats, as measured on v1.0.1 (train + validation): 19,460 questions, 7,443 conditional.

* Questions are not independent. Each document has about ten dialogue flows drawn from one span
  graph, so the same solution spans recur: 6,579 distinct answer sets, 8,862 distinct (answer,
  conditions) pairs. Resample by document, not by question.
* The window can carry a precondition from an earlier, finished sub-exchange (the user rejects a
  context, then asks something else). 86% of condition elements lie under the same heading as an
  answer element; of condition elements that are not also answer elements, 67% are adjacent to an
  answer element and 11% are more than ten elements away.
* In 964 questions every user turn of the window is a yes/no reply to the agent, so ``query`` is a
  short reply ("Yes, I recently received a response ...") and carries little of the request.
* Kept as conditions if headings were gold: 12,678 of the 19,460 questions would be conditional.

Run ``python -m study.domains.doc2dial`` to print ``check()`` and the notes.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable

from study import cqa
from study.domains import DATA_ROOT, Collection, DQuestion

HERE = DATA_ROOT / "doc2dial"
URL = "https://doc2dial.github.io/file/doc2dial_v1.0.1.zip"
ZIP = "doc2dial_v1.0.1.zip"
#: local file name -> url
SOURCES: dict[str, str] = {ZIP: URL}
#: SHA-256 of the official zip as downloaded on 2026-12-09.
ZIP_SHA256 = "94499fa5259f69018d2458cb948552e7a05f424711a95a562bb9e816a515dc23"
#: files unpacked from the zip (top level of the archive; macOS ``__MACOSX`` entries are skipped)
FILES = ("doc2dial_doc.json", "doc2dial_dial_train.json", "doc2dial_dial_validation.json",
         "doc2dial_dial_test.json", "DATA_README.md")
SPLITS = ("train", "validation")
DOMAIN = "U.S. government service pages (doc2dial: dmv, ssa, studentaid, va)"

_WS = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch() -> dict[str, str]:
    """Download the official zip (streamed) if missing, check its hash, unpack the data files.

    Returns ``{file name: SHA-256}`` for the zip and every unpacked file.
    """
    HERE.mkdir(parents=True, exist_ok=True)
    dest = HERE / ZIP
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(URL, headers={"User-Agent": "research-data-fetch"})
        with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:  # noqa: S310 (fixed https URL)
            shutil.copyfileobj(resp, fh, 1 << 20)
        tmp.replace(dest)
    digest = _sha256(dest)
    if digest != ZIP_SHA256:
        raise SystemExit(f"hash mismatch: {dest} is {digest[:12]}, pinned {ZIP_SHA256[:12]}")
    out = {ZIP: digest}
    with zipfile.ZipFile(dest) as zf:
        for name in FILES:                      # only the named top-level members: no path from the archive is trusted
            target = HERE / name
            if not target.exists():
                with zf.open(name) as src, target.open("wb") as fh:
                    shutil.copyfileobj(src, fh, 1 << 20)
            out[name] = _sha256(target)
    return out


def _read(name: str):
    path = HERE / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `python -c \"from study.domains import doc2dial; doc2dial.fetch()\"`")
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #


class _ListItems(HTMLParser):
    """Collects the ``text_id`` of every annotated span that sits inside an ``<li>`` of ``doc_html_ts``."""

    _VOID = {"br", "img", "hr", "input", "meta", "link", "wbr", "area", "base", "col", "source"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.in_li: set[str] = set()
        self.seen: set[str] = set()

    def handle_starttag(self, tag, attrs):
        if tag not in self._VOID:
            self.stack.append(tag)
        tid = dict(attrs).get("text_id")
        if tid is not None and tid not in self.seen:
            self.seen.add(tid)
            if "li" in self.stack:
                self.in_li.add(tid)

    def handle_endtag(self, tag):
        if tag in self.stack:                   # close up to the matching open tag
            while self.stack and self.stack.pop() != tag:
                pass


def list_item_spans(html: str) -> set[str]:
    p = _ListItems()
    p.feed(html)
    p.close()
    return p.in_li


def is_heading(span: dict) -> bool:
    return span["tag"].startswith("h")


def span_element(span: dict, in_li: bool) -> str:
    text = _WS.sub(" ", span["text_sp"]).strip()
    if is_heading(span):
        tag = f"h{min(int(span['tag'][1:]), 4)}"
    else:
        tag = "li" if in_li else "p"
    return f"<{tag}>{text}</{tag}>"


def _doc_title(title: str) -> str:
    """``"... | Veterans Affairs#1"`` -> ``"... | Veterans Affairs"`` (doc2dial numbers page parts)."""
    return re.sub(r"#\d+$", "", title).strip()


# --------------------------------------------------------------------------- #
# Questions: the window rule (pure, tested on synthetic dialogues)
# --------------------------------------------------------------------------- #


def _refs(turn: dict, label: str) -> list[str]:
    out: list[str] = []
    for r in turn.get("references", ()):
        if r["label"] == label and r["sp_id"] not in out:
            out.append(r["sp_id"])
    return out


def is_solution_turn(turn: dict) -> bool:
    return turn["role"] == "agent" and bool(_refs(turn, "solution"))


def windows(turns: list[dict]) -> list[dict]:
    """One record per solution-grounded agent turn.

    ``{"turn": i, "window": (j, ..., i), "answer": [sp_id..], "conditions": [sp_id..], "users": [i..]}``
    where ``window`` are the positions after the previous solution-grounded agent turn up to ``i``,
    ``conditions`` the precondition spans those turns reference (first mention order, no repeats),
    ``users`` the positions of the user turns among them. Labels are taken as given; nothing is
    filtered here.
    """
    out: list[dict] = []
    start = 0
    for i, t in enumerate(turns):
        if not is_solution_turn(t):
            continue
        win = list(range(start, i + 1))
        conds: list[str] = []
        for j in win:
            for sp in _refs(turns[j], "precondition"):
                if sp not in conds:
                    conds.append(sp)
        out.append({"turn": i, "window": tuple(win), "answer": _refs(t, "solution"), "conditions": conds,
                    "users": [j for j in win if turns[j]["role"] == "user"]})
        start = i + 1
    return out


def dialogue_questions(turns: list[dict], element_of: Callable[[str], int | None]) -> tuple[list[dict], Counter]:
    """Apply the window rule, map spans to element indices and drop non-gold (heading) spans.

    ``element_of(sp_id)`` gives the element index of a gold-eligible span, or ``None`` for a span that
    is never gold (a heading). Returns the kept records (``answer``/``conditions`` as sorted element
    indices, ``query``, ``scenario``) and a counter of what was dropped.
    """
    kept: list[dict] = []
    dropped: Counter = Counter()
    for w in windows(turns):
        answer = [element_of(sp) for sp in w["answer"]]
        conds = [element_of(sp) for sp in w["conditions"]]
        dropped["heading_solution_refs"] += answer.count(None)
        dropped["heading_precondition_refs"] += conds.count(None)
        answer = sorted({e for e in answer if e is not None})
        conds = sorted({e for e in conds if e is not None})
        utts = [_WS.sub(" ", turns[j]["utterance"]).strip() for j in w["users"]]
        utts = [u for u in utts if u]
        if not answer:
            dropped["no_answer_element"] += 1
            continue
        if not utts:
            dropped["no_user_utterance"] += 1
            continue
        kept.append({**w, "answer": answer, "conditions": conds,
                     "query": " ".join(utts), "scenario": " ".join(utts[1:])})
    return kept, dropped


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=None)
def load() -> Collection:
    raw = _read("doc2dial_doc.json")["doc_data"]
    keys = sorted((dom, did) for dom, ds in raw.items() for did in ds)
    docs: list[cqa.Doc] = []
    doc_index: dict[tuple[str, str], int] = {}
    el_of: dict[tuple[str, str], dict[str, int | None]] = {}
    for dom, did in keys:
        d = raw[dom][did]
        in_li = list_item_spans(d["doc_html_ts"])
        spans = sorted(d["spans"].values(), key=lambda s: s["start_sp"])
        elements: list[str] = []
        mapping: dict[str, int | None] = {}
        for s in spans:
            mapping[s["id_sp"]] = None if is_heading(s) else len(elements)
            elements.append(span_element(s, s["id_sp"] in in_li))
        doc_index[(dom, did)] = len(docs)
        el_of[(dom, did)] = mapping
        docs.append(cqa.Doc(len(docs), f"doc2dial:{dom}/{did}", _doc_title(d["title"]), tuple(elements)))

    questions: list[DQuestion] = []
    notes: Counter = Counter()
    for split in SPLITS:
        dial = _read(f"doc2dial_dial_{split}.json")["dial_data"]
        for dom in sorted(dial):
            for did in sorted(dial[dom]):
                k = doc_index[(dom, did)]
                mapping = el_of[(dom, did)]

                def element_of(sp: str, _m=mapping, _d=did) -> int | None:
                    if sp not in _m:
                        raise ValueError(f"doc2dial: span {sp} not in document {_d}")
                    return _m[sp]

                for dl in sorted(dial[dom][did], key=lambda x: x["dial_id"]):
                    turns = dl["turns"]
                    notes["dialogues"] += 1
                    kept, dropped = dialogue_questions(turns, element_of)
                    notes.update(dropped)
                    for q in kept:
                        t = turns[q["turn"]]
                        questions.append(DQuestion(
                            id=f"{dl['dial_id']}:{t['turn_id']}",
                            query=q["query"],
                            answer=tuple((k, e) for e in q["answer"]),
                            conditions=tuple((k, e) for e in q["conditions"]),
                            scenario=q["scenario"],
                            scope=(),
                            meta={"split": split, "domain": dom, "doc_id": did, "dial_id": dl["dial_id"],
                                  "turn_id": t["turn_id"], "da": t["da"],
                                  "window": tuple(turns[j]["turn_id"] for j in q["window"]),
                                  "user_das": tuple(turns[j]["da"] for j in q["users"])},
                        ))
    return Collection(name="doc2dial", domain=DOMAIN, docs=tuple(docs), questions=tuple(questions),
                      notes=_notes(docs, questions, notes))


def _notes(docs: list, questions: Iterable[DQuestion], counts: Counter) -> dict:
    qs = list(questions)
    overlap = sum(len(set(q.conditions) & set(q.answer)) for q in qs)
    n_cond = sum(len(q.conditions) for q in qs)
    same_section = 0
    for q in qs:                                 # a condition element under the same heading as an answer element
        d = docs[q.answer[0][0]]
        sec = _sections(d)
        ans = {sec[i] for _, i in q.answer}
        same_section += sum(sec[i] in ans for _, i in q.conditions)
    return {
        "source": URL, "zip_sha256": ZIP_SHA256, "splits": SPLITS,
        "dialogues": counts["dialogues"],
        "dropped_heading_precondition_refs": counts["heading_precondition_refs"],
        "dropped_heading_solution_refs": counts["heading_solution_refs"],
        "agent_turns_without_answer_element": counts["no_answer_element"],
        "agent_turns_without_user_utterance": counts["no_user_utterance"],
        "condition_elements": n_cond,
        "condition_elements_also_answer": overlap,
        "questions_with_condition_also_answer": sum(bool(set(q.conditions) & set(q.answer)) for q in qs),
        "condition_elements_same_section_as_answer": same_section,
        "by_split": dict(Counter(q.meta["split"] for q in qs)),
    }


@lru_cache(maxsize=None)
def _section_cache(doc_id: str, elements: tuple[str, ...]) -> tuple[int, ...]:
    sec, cur = [], -1
    for i, e in enumerate(elements):
        if cqa.split_element(e)[0] in ("h1", "h2", "h3", "h4"):
            cur = i
        sec.append(cur)
    return tuple(sec)


def _sections(doc) -> tuple[int, ...]:
    """Element index -> index of the nearest heading at or above it (-1 before the first heading)."""
    return _section_cache(doc.url, doc.elements)


def main(argv: list[str] | None = None) -> int:
    c = load()
    print(json.dumps(c.check(), indent=1))
    print(json.dumps(c.notes, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
