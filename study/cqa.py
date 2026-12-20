"""ConditionalQA as a chunked open-retrieval testbed.

ConditionalQA (Sun et al., ACL 2022) gives, for each question, the gov.uk page
it is about, a user scenario, the answers, and for each answer the *conditions*
under which it holds. Conditions and evidence are annotated as HTML elements of
the page (``<p>``, ``<li>``, ``<tr>``, headings), quoted verbatim.

That element-level gold is what this module is built around. A chunk here is a
contiguous run of whole elements, so "which chunk holds this condition" has an
exact answer, and the benchmark's official metric -- which scores predicted
conditions by exact element match -- can be applied to a system that only ever
saw chunks.

Nothing in this file calls a model.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from study.fetch_data import path_of

DEFAULT_CHUNK_WORDS = 150
STRATEGIES = ("fixed", "section", "rulex", "semantic", "dependency", "llmseg", "oracle")
#: Words at the start of an element that make it qualify the element before it (rule-exception
#: association chunking keeps the two together).
CONDITION_CUES = ("if ", "unless ", "only ", "except", "provided ", "but ", "however")
_CHUNKING = Path(__file__).resolve().parent / "artifacts" / "chunking"
SEMANTIC_BREAKS = _CHUNKING / "semantic_breaks.json"
#: Per-element links to the text before it, and the break threshold (``python -m study.round8 links``).
DEPENDENCY_LINKS = _CHUNKING / "dependency_links.json"
#: Where an LLM starts each passage of a page (``python -m study.round8 llmseg``).
LLMSEG_STARTS = _CHUNKING / "llmseg_starts.json"
#: An NLI relation (entailment or contradiction) at least this likely links two elements outright.
NLI_LINK = 0.5
#: Adaptive segments shorter than this are merged into a neighbour.
MIN_SEGMENT_WORDS = 20

_TAG_RE = re.compile(r"^<(\w+)>(.*)</\1>$", re.DOTALL)
_HEADINGS = ("h1", "h2", "h3", "h4")


def split_element(element: str) -> tuple[str, str]:
    """``"<li>already claiming</li>"`` -> ``("li", "already claiming")``."""
    m = _TAG_RE.match(element.strip())
    return (m.group(1).lower(), m.group(2).strip()) if m else ("p", element.strip())


def n_words(text: str) -> int:
    return len(text.split())


# --------------------------------------------------------------------------- #
# Documents and chunks
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Doc:
    index: int
    url: str
    title: str
    elements: tuple[str, ...]          # verbatim, tags included: the unit the gold is written in

    @property
    def id(self) -> str:
        return f"d{self.index}"


@dataclass(frozen=True)
class Chunk:
    """Elements ``[start, end)`` of one document."""

    doc: int
    index: int
    start: int
    end: int
    title: str
    heading: str                        # the nearest heading above the chunk's first element
    elements: tuple[str, ...]

    @property
    def id(self) -> str:
        return f"d{self.doc}c{self.index}"

    @property
    def element_ids(self) -> tuple[tuple[int, int], ...]:
        return tuple((self.doc, i) for i in range(self.start, self.end))

    @property
    def body(self) -> str:
        return "\n".join(_render(e) for e in self.elements)

    @property
    def text(self) -> str:
        """What is indexed: the page title and section heading, then the elements.

        Without the title, chunks from different gov.uk guides that share
        boilerplate ("You must be 18 or over.") are indistinguishable to a
        retriever. Prefixing it is standard practice and is applied to every
        system alike.
        """
        head = self.title if not self.heading or self.heading == self.title else f"{self.title} - {self.heading}"
        return f"{head}\n{self.body}"

    @property
    def n_words(self) -> int:
        return sum(n_words(split_element(e)[1]) for e in self.elements)


def _render(element: str) -> str:
    tag, text = split_element(element)
    if tag == "li":
        return f"- {text}"
    if tag in _HEADINGS:
        return f"## {text}"
    return text


def chunk_doc(doc: Doc, *, words: int = DEFAULT_CHUNK_WORDS, strategy: str = "fixed") -> list[Chunk]:
    """Cut a document into chunks of whole elements.

    ``fixed``
        Greedy packing up to ``words``. Blind to structure: a chunk boundary
        falls wherever the budget runs out. This is the default fixed-size
        chunker of most RAG stacks.
    ``section``
        The same budget, but a top-level heading always starts a new chunk and
        a heading is never left as the last element of a chunk.
    ``rulex``
        Rule-exception association: elements that belong together are packed as
        one unit -- a heading with what follows it, a list with the sentence that
        opens it, and an element that opens with a condition cue ("if", "unless",
        "only", "except", ...) with the element it qualifies. Units are packed
        greedily up to the budget; a unit over twice the budget is cut as ``fixed``.
    ``semantic``
        Greedy packing up to the budget that also breaks wherever the embedding
        similarity of two neighbouring elements falls below a corpus-wide
        threshold (breakpoints precomputed by ``study.round7``).
    ``dependency``
        Adaptive, with no budget to fill: each element is linked to the text
        before it, and a segment ends at the first link weaker than a threshold.
        A link is certain when ``rulex`` would glue the two elements or when the
        NLI model finds entailment or contradiction (at least ``NLI_LINK``)
        between the element and the most similar of the three before it
        (neither a heading), so an exception that contradicts its rule stays
        with it; otherwise it is that embedding similarity. The threshold is set on the tuning pages so that
        segments average the fixed chunks' size there. A segment over twice the
        budget is cut at its weakest link; one under ``MIN_SEGMENT_WORDS`` joins
        the neighbour it is more strongly linked to (links precomputed by
        ``study.round8``).
    ``llmseg``
        Adaptive: an LLM read the page as numbered elements and chose where each
        passage starts, keeping a rule with its conditions and exceptions, a
        list with its lead-in and a heading with what follows (precomputed by
        ``study.round8``). A part of a page whose answer could not be used is
        packed as ``fixed``; a passage over twice the budget is cut as
        ``fixed``; one under ``MIN_SEGMENT_WORDS`` joins the passage after it.
    ``oracle``
        An upper bound that reads the annotation: as many chunks per page as
        ``fixed`` makes (so the same mean size), of at most twice the budget,
        with cuts placed so that the gold of the labelled questions on the page
        is split as little as possible. No system could build it.

    An element is never split. One longer than the budget is a chunk by itself.
    ``dependency``, ``llmseg`` and ``oracle`` read artifacts keyed by ConditionalQA's page index, so they
    apply to ConditionalQA's pages only.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; one of {STRATEGIES}")
    if words < 1:
        raise ValueError("words must be positive")
    if strategy == "rulex":
        return _spans_to_chunks(doc, _rulex_spans(doc, words))
    if strategy == "semantic":
        return _spans_to_chunks(doc, _semantic_spans(doc, words))
    if strategy == "dependency":
        return _spans_to_chunks(doc, dependency_spans(doc, words))
    if strategy == "llmseg":
        return _spans_to_chunks(doc, _llmseg_spans(doc, words))
    if strategy == "oracle":
        return _spans_to_chunks(doc, oracle_spans(doc, words))
    spans: list[tuple[int, int]] = []
    start, cur = 0, 0
    for i, el in enumerate(doc.elements):
        tag, text = split_element(el)
        n = n_words(text)
        breaks = i > start and (cur + n > words or (strategy == "section" and tag in ("h1", "h2")))
        if breaks:
            end = i
            if strategy == "section":            # do not strand a heading at the end of a chunk
                while end - 1 > start and split_element(doc.elements[end - 1])[0] in _HEADINGS:
                    end -= 1
            spans.append((start, end))
            start = end
            cur = sum(n_words(split_element(e)[1]) for e in doc.elements[start:i])
        cur += n
    if start < len(doc.elements):
        spans.append((start, len(doc.elements)))
    return _spans_to_chunks(doc, spans)


def _glued(doc: Doc, i: int) -> bool:
    """Element ``i`` must stay in the same chunk as element ``i - 1`` (rule-exception association)."""
    tag, text = split_element(doc.elements[i])
    ptag, ptext = split_element(doc.elements[i - 1])
    if tag in ("h1", "h2"):
        return False
    if ptag in _HEADINGS:
        return True
    if tag in ("li", "tr") and (ptag in ("li", "tr") or ptext.rstrip().endswith(":")):
        return True
    return text.lower().startswith(CONDITION_CUES)


def _rulex_spans(doc: Doc, words: int) -> list[tuple[int, int]]:
    units: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(doc.elements)):
        if not _glued(doc, i):
            units.append((start, i))
            start = i
    if doc.elements:
        units.append((start, len(doc.elements)))
    sizes = [sum(n_words(split_element(e)[1]) for e in doc.elements[s:e]) for s, e in units]
    pieces: list[tuple[int, int, int]] = []          # (start, end, words); an oversized unit cut greedily
    for (s, e), n in zip(units, sizes):
        if n <= 2 * words:
            pieces.append((s, e, n))
            continue
        cs, cur = s, 0
        for i in range(s, e):
            m = n_words(split_element(doc.elements[i])[1])
            if i > cs and cur + m > words:
                pieces.append((cs, i, cur))
                cs, cur = i, 0
            cur += m
        pieces.append((cs, e, cur))
    spans: list[tuple[int, int]] = []
    cs, ce, cur = None, None, 0
    for s, e, n in pieces:
        if cs is not None and cur + n > words:
            spans.append((cs, ce))
            cs, cur = None, 0
        if cs is None:
            cs = s
        ce, cur = e, cur + n
    if cs is not None:
        spans.append((cs, ce))
    return spans


@lru_cache(maxsize=None)
def _semantic_breaks() -> dict[str, list[int]]:
    if not SEMANTIC_BREAKS.exists():
        raise FileNotFoundError(f"{SEMANTIC_BREAKS} is missing; run `python -m study.round7 breaks`")
    return json.loads(SEMANTIC_BREAKS.read_text(encoding="utf-8"))


def _semantic_spans(doc: Doc, words: int) -> list[tuple[int, int]]:
    breaks = set(_semantic_breaks().get(str(doc.index), []))
    spans: list[tuple[int, int]] = []
    start, cur = 0, 0
    for i, el in enumerate(doc.elements):
        n = n_words(split_element(el)[1])
        if i > start and (cur + n > words or i in breaks):
            spans.append((start, i))
            start, cur = i, 0
        cur += n
    if start < len(doc.elements):
        spans.append((start, len(doc.elements)))
    return spans


def element_words(doc: Doc) -> list[int]:
    return [n_words(split_element(e)[1]) for e in doc.elements]


def _greedy(sizes: Sequence[int], s: int, e: int, words: int) -> list[tuple[int, int]]:
    """Elements ``[s, e)`` packed as ``fixed`` does."""
    out: list[tuple[int, int]] = []
    cs, cur = s, 0
    for i in range(s, e):
        if i > cs and cur + sizes[i] > words:
            out.append((cs, i))
            cs, cur = i, 0
        cur += sizes[i]
    if cs < e:
        out.append((cs, e))
    return out


# --- dependency: adaptive segmentation on element links ---------------------- #


@lru_cache(maxsize=None)
def _dependency_links() -> dict:
    if not DEPENDENCY_LINKS.exists():
        raise FileNotFoundError(f"{DEPENDENCY_LINKS} is missing; run `python -m study.round8 links`")
    return json.loads(DEPENDENCY_LINKS.read_text(encoding="utf-8"))


def link_strengths(doc: Doc, cos: Sequence, ent: Sequence, con: Sequence) -> list[float]:
    """``s[i]``: how strongly element ``i`` is tied to the text before it (``s[0]`` is 0).

    1 when ``rulex`` glues the two or the NLI relation is at least ``NLI_LINK``; otherwise the
    embedding similarity to the most similar of the elements before it."""
    out = [0.0]
    for i in range(1, len(doc.elements)):
        nli = max(ent[i] or 0.0, con[i] or 0.0)
        out.append(1.0 if _glued(doc, i) or nli >= NLI_LINK else float(cos[i]))
    return out


def dependency_spans(doc: Doc, words: int = DEFAULT_CHUNK_WORDS, *, tau: float | None = None,
                     strength: Sequence[float] | None = None) -> list[tuple[int, int]]:
    if not doc.elements:
        return []
    if strength is None or tau is None:
        links = _dependency_links()
        if strength is None:
            rec = links["pages"][str(doc.index)]
            strength = link_strengths(doc, rec["cos"], rec["ent"], rec["con"])
        if tau is None:
            tau = links["tau"]
    return segment(strength, element_words(doc), tau, cap=2 * words)


def segment(strength: Sequence[float], sizes: Sequence[int], tau: float, *, cap: int) -> list[tuple[int, int]]:
    """Break before every link weaker than ``tau``; cut a segment over ``cap`` words at its weakest
    link (the more even cut on ties) until it fits; merge a segment under ``MIN_SEGMENT_WORDS`` into
    the neighbour it is more strongly linked to (the one before on ties)."""
    n = len(sizes)
    starts = [0] + [i for i in range(1, n) if strength[i] < tau]
    spans: list[tuple[int, int]] = []
    for s, e in zip(starts, starts[1:] + [n]):
        todo = [(s, e)]
        while todo:
            a, b = todo.pop()
            total = sum(sizes[a:b])
            if b - a <= 1 or total <= cap:
                spans.append((a, b))
                continue
            before, best, cut = 0, None, a + 1
            for k in range(a + 1, b):
                before += sizes[k - 1]
                key = (strength[k], abs(2 * before - total))
                if best is None or key < best:
                    best, cut = key, k
            todo += [(cut, b), (a, cut)]
    spans.sort()
    while len(spans) > 1:
        short = next((k for k, (a, b) in enumerate(spans) if sum(sizes[a:b]) < MIN_SEGMENT_WORDS), None)
        if short is None:
            break
        a, b = spans[short]
        back = strength[a] if short > 0 else -1.0
        fwd = strength[b] if short + 1 < len(spans) else -1.0
        if back >= fwd:
            spans[short - 1:short + 1] = [(spans[short - 1][0], b)]
        else:
            spans[short:short + 2] = [(a, spans[short + 1][1])]
    return spans


# --- llmseg: where an LLM starts each passage --------------------------------- #


@lru_cache(maxsize=None)
def _llmseg_starts() -> dict:
    if not LLMSEG_STARTS.exists():
        raise FileNotFoundError(f"{LLMSEG_STARTS} is missing; run `python -m study.round8 llmseg`")
    return json.loads(LLMSEG_STARTS.read_text(encoding="utf-8"))


def _llmseg_spans(doc: Doc, words: int) -> list[tuple[int, int]]:
    rec = _llmseg_starts()["pages"].get(str(doc.index))
    if rec is None:
        raise FileNotFoundError(f"page {doc.index} is not segmented yet; run `python -m study.round8 llmseg`")
    return llmseg_spans(doc, rec["windows"], words)


def llmseg_spans(doc: Doc, windows: Sequence, words: int = DEFAULT_CHUNK_WORDS) -> list[tuple[int, int]]:
    """``windows``: ``[start, end, starts]`` per part of the page the LLM read; ``starts`` is None
    where its answer could not be used, and that part is packed as ``fixed``."""
    sizes = element_words(doc)
    out: list[tuple[int, int]] = []
    for s, e, starts in windows:
        if starts is None:
            out += _greedy(sizes, s, e, words)
            continue
        cuts = sorted({s, *(k for k in starts if s < k < e)})
        for a, b in zip(cuts, cuts[1:] + [e]):
            out += _greedy(sizes, a, b, words) if sum(sizes[a:b]) > 2 * words else [(a, b)]
    merged: list[tuple[int, int]] = []
    carry = None
    for a, b in out:                           # a short passage (a lone heading, say) joins the next
        a = carry if carry is not None else a
        carry = a if sum(sizes[a:b]) < MIN_SEGMENT_WORDS else None
        if carry is None:
            merged.append((a, b))
    if carry is not None:                      # a short last passage joins the one before
        merged[-1:] = [(merged[-1][0], len(sizes))] if merged else [(carry, len(sizes))]
    return merged


# --- oracle: cuts placed with the annotation ---------------------------------- #


@lru_cache(maxsize=None)
def gold_spans() -> dict[int, tuple[tuple[int, int], ...]]:
    """``doc -> ((first, last), ...)``: the elements from the first to the last gold element of each
    labelled question on the page that has gold in more than one element. A gold string that occurs
    more than once on the page is taken at the occurrence nearest the question's other gold."""
    import statistics

    docs = documents()
    out: dict[int, list[tuple[int, int]]] = {}
    for q in questions():
        if q.kind == "unanswerable":
            continue
        gold = set(q.evidences) | q.conditions
        pos: dict[str, list[int]] = {}
        for i, e in enumerate(docs[q.doc].elements):
            if e in gold:
                pos.setdefault(e, []).append(i)
        if not pos:
            continue
        anchor = [v[0] for v in pos.values() if len(v) == 1] or [i for v in pos.values() for i in v]
        mid = statistics.median(anchor)
        idx = [min(v, key=lambda i: (abs(i - mid), i)) for v in pos.values()]
        if max(idx) > min(idx):
            out.setdefault(q.doc, []).append((min(idx), max(idx)))
    return {k: tuple(v) for k, v in out.items()}


def oracle_spans(doc: Doc, words: int = DEFAULT_CHUNK_WORDS, n_chunks: int | None = None) -> list[tuple[int, int]]:
    """``n_chunks`` chunks (by default as many as ``fixed`` makes of the page, so the mean size is the
    same) of at most ``2 * words`` words each (a longer element alone), with cuts placed to split
    the fewest gold spans, then to even out the sizes; dynamic programming over the cut points."""
    n = len(doc.elements)
    if not n:
        return []
    sizes = element_words(doc)
    k = n_chunks or len(_greedy(sizes, 0, n, words))
    cross = [0] * (n + 1)                  # cross[p]: gold spans cut by a boundary before element p
    for a, b in gold_spans().get(doc.index, ()):
        cross[a + 1] += 1
        cross[b + 1] -= 1
    for p in range(1, n + 1):
        cross[p] += cross[p - 1]
    cap, inf = 2 * words, (float("inf"), 0)
    prev = [(0, 0)] + [inf] * n            # prev[j]: best (crossings, sum of squared sizes) for [0, j)
    backs: list[list[int]] = []
    for c in range(1, k + 1):
        cur, back = [inf] * (n + 1), [0] * (n + 1)
        for j in range(c, n + 1):
            used = 0
            for i in range(j - 1, c - 2, -1):
                used += sizes[i]
                if i < j - 1 and used > cap:
                    break
                p = prev[i]
                if p is inf:
                    continue
                v = (p[0] + (cross[i] if i else 0), p[1] + used * used)
                if v < cur[j]:
                    cur[j], back[j] = v, i
        backs.append(back)
        prev = cur
    if prev[n] is inf:                      # cannot happen when k is the fixed count; kept safe
        return _greedy(sizes, 0, n, words)
    spans, j = [], n
    for c in range(k, 0, -1):
        i = backs[c - 1][j]
        spans.append((i, j))
        j = i
    return spans[::-1]


def _spans_to_chunks(doc: Doc, spans: list[tuple[int, int]]) -> list[Chunk]:
    out: list[Chunk] = []
    heading, pos = "", 0
    for k, (s, e) in enumerate(spans):
        while pos < s:                               # the last heading above this chunk
            tag, text = split_element(doc.elements[pos])
            if tag in _HEADINGS:
                heading = text
            pos += 1
        out.append(Chunk(doc.index, k, s, e, doc.title, heading, doc.elements[s:e]))
    return out


# --------------------------------------------------------------------------- #
# Questions
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Question:
    id: str
    split: str                          # the benchmark's split: "train" | "dev"
    doc: int
    scenario: str
    question: str
    not_answerable: bool
    answers: tuple[tuple[str, tuple[str, ...]], ...]
    evidences: tuple[str, ...]

    @property
    def conditions(self) -> frozenset[str]:
        return frozenset(c for _, conds in self.answers for c in conds)

    @property
    def answer_evidence(self) -> frozenset[str]:
        """Evidence that is not itself a condition: where the answer is stated."""
        return frozenset(self.evidences) - self.conditions

    @property
    def kind(self) -> str:
        if self.not_answerable or not self.answers:
            return "unanswerable"
        return "conditional" if self.conditions else "unconditional"

    @property
    def answer_type(self) -> str:
        if self.kind == "unanswerable":
            return "none"
        return "yesno" if any(a.strip().lower() in ("yes", "no") for a, _ in self.answers) else "extractive"

    @property
    def opposite_outcomes(self) -> bool:
        """Both "yes" and "no" are gold: the closest thing here to a rule and its exception."""
        got = {a.strip().lower() for a, _ in self.answers}
        return {"yes", "no"} <= got

    def reference(self) -> list[list]:
        """The answers in the official scorer's format."""
        return [[a, list(conds)] for a, conds in self.answers]

    @property
    def retrieval_query(self) -> str:
        return f"{self.question} {self.scenario}".strip()


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def _read(name: str):
    return json.loads(path_of("conditionalqa", name).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def documents() -> tuple[Doc, ...]:
    return tuple(Doc(i, d["url"], d["title"], tuple(d["contents"])) for i, d in enumerate(_read("documents.json")))


@lru_cache(maxsize=None)
def _doc_by_url() -> dict[str, int]:
    return {d.url: d.index for d in documents()}


@lru_cache(maxsize=None)
def questions() -> tuple[Question, ...]:
    """Every labelled question (train and dev). The test split's answers are not public."""
    out: list[Question] = []
    urls = _doc_by_url()
    for split in ("train", "dev"):
        for q in _read(f"{split}.json"):
            out.append(Question(
                id=q["id"], split=split, doc=urls[q["url"]], scenario=q.get("scenario", ""),
                question=q["question"], not_answerable=bool(q.get("not_answerable")),
                answers=tuple((a, tuple(conds)) for a, conds in q.get("answers") or ()),
                evidences=tuple(q.get("evidences") or ())))
    return tuple(out)


@lru_cache(maxsize=None)
def chunks(words: int = DEFAULT_CHUNK_WORDS, strategy: str = "fixed") -> tuple[Chunk, ...]:
    """Every chunk of every document, in a stable order (the retrieval index order)."""
    return tuple(c for d in documents() for c in chunk_doc(d, words=words, strategy=strategy))


@lru_cache(maxsize=None)
def chunks_by_doc(words: int = DEFAULT_CHUNK_WORDS, strategy: str = "fixed") -> dict[int, tuple[Chunk, ...]]:
    out: dict[int, list[Chunk]] = {}
    for c in chunks(words, strategy):
        out.setdefault(c.doc, []).append(c)
    return {k: tuple(v) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Where the gold sits
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GoldLocation:
    """The chunks of the question's page that hold its gold elements.

    An element string can occur more than once on a page (a repeated list item).
    Each gold string is assigned to **one** occurrence, preferring a chunk that
    already holds other gold, so separation is never overstated by an arbitrary
    choice between duplicates.
    """

    condition_chunks: frozenset[str]
    answer_chunks: frozenset[str]
    unlocated: tuple[str, ...] = ()
    string_chunk: dict[str, str] = field(default_factory=dict, compare=False, hash=False)

    @property
    def all_chunks(self) -> frozenset[str]:
        return self.condition_chunks | self.answer_chunks

    @property
    def condition_only_chunks(self) -> frozenset[str]:
        """Chunks that hold a condition and no other evidence."""
        return self.condition_chunks - self.answer_chunks

    @property
    def separated(self) -> bool:
        """The gold does not fit in one chunk."""
        return len(self.all_chunks) > 1


def locate_gold(q: Question, *, words: int = DEFAULT_CHUNK_WORDS, strategy: str = "fixed") -> GoldLocation:
    doc_chunks = chunks_by_doc(words, strategy)[q.doc]
    where: dict[str, list[str]] = {}
    for c in doc_chunks:
        for el in c.elements:
            where.setdefault(el, []).append(c.id)

    strings = sorted(set(q.evidences) | q.conditions)
    unlocated = tuple(s for s in strings if s not in where)
    chosen: dict[str, str] = {s: where[s][0] for s in strings if s in where and len(set(where[s])) == 1}
    for s in strings:                                 # duplicates: join gold that is already placed
        if s in where and s not in chosen:
            used = set(chosen.values())
            chosen[s] = next((cid for cid in where[s] if cid in used), where[s][0])

    return GoldLocation(
        condition_chunks=frozenset(chosen[s] for s in q.conditions if s in chosen),
        answer_chunks=frozenset(chosen[s] for s in q.answer_evidence if s in chosen),
        unlocated=unlocated, string_chunk=chosen)


# --------------------------------------------------------------------------- #
# The study's question sets
# --------------------------------------------------------------------------- #

SPLITS_FILE = Path(__file__).with_name("splits.json")
N_TUNING_DOCS = 40
N_UNCONDITIONAL = 400


def build_splits(*, seed: int = 0) -> dict:
    """The tuning and evaluation sets, disjoint by document.

    * **tuning** -- every question on ``N_TUNING_DOCS`` randomly chosen training
      pages. Prompts and thresholds are chosen here and nowhere else.
    * **eval** -- from the remaining pages: every conditional question, every
      unanswerable one, and ``N_UNCONDITIONAL`` unconditional ones sampled at
      random. No evaluated system is trained on the benchmark (the generator sees
      only four in-context demonstrations from the tuning pages), so its training
      questions are as unseen as its dev questions; using both is what
      gives the conditional stratum enough questions to test anything.

    Deterministic in ``seed``. The result is written to ``splits.json`` and
    committed: the sets are fixed before any system is run on them.
    """
    rng = random.Random(seed)
    qs = questions()
    train_docs = sorted({q.doc for q in qs if q.split == "train"})
    tuning_docs = set(rng.sample(train_docs, N_TUNING_DOCS))
    tuning = [q.id for q in qs if q.doc in tuning_docs]
    rest = [q for q in qs if q.doc not in tuning_docs]
    conditional = [q.id for q in rest if q.kind == "conditional"]
    unanswerable = [q.id for q in rest if q.kind == "unanswerable"]
    pool = sorted(q.id for q in rest if q.kind == "unconditional")
    unconditional = sorted(rng.sample(pool, min(N_UNCONDITIONAL, len(pool))))
    return {
        "seed": seed, "n_tuning_docs": N_TUNING_DOCS,
        "tuning": sorted(tuning),
        "eval": {"conditional": sorted(conditional), "unconditional": unconditional,
                 "unanswerable": sorted(unanswerable)},
    }


@lru_cache(maxsize=None)
def splits() -> dict:
    if not SPLITS_FILE.exists():
        raise FileNotFoundError(f"{SPLITS_FILE} is missing; run `python -m study.cqa --write-splits`")
    return json.loads(SPLITS_FILE.read_text(encoding="utf-8"))


def by_id() -> dict[str, Question]:
    return {q.id: q for q in questions()}


def eval_questions(strata: Iterable[str] = ("conditional", "unconditional", "unanswerable")) -> list[Question]:
    idx = by_id()
    return [idx[i] for s in strata for i in splits()["eval"][s]]


HOSTED_SIZES = {"conditional": 150, "unconditional": 100, "unanswerable": 50}


def hosted_questions(*, seed: int = 0) -> list[Question]:
    """The stratified evaluation subsample the hosted models answer (analysis plan, *Models*).

    Drawn from the evaluation set, so every hosted answer has a local
    counterpart on the same question.
    """
    rng = random.Random(seed)
    out: list[Question] = []
    for stratum, n in HOSTED_SIZES.items():
        ids = splits()["eval"][stratum]
        out += [by_id()[i] for i in sorted(rng.sample(ids, min(n, len(ids))))]
    return out


def tuning_questions() -> list[Question]:
    idx = by_id()
    return [idx[i] for i in splits()["tuning"]]


def folds(qs: Sequence[Question], k: int = 5, *, seed: int = 0) -> dict[int, int]:
    """``doc -> fold`` for document-disjoint cross-fitting."""
    docs = sorted({q.doc for q in qs})
    random.Random(seed).shuffle(docs)
    return {d: i % k for i, d in enumerate(docs)}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-splits", action="store_true")
    args = ap.parse_args(argv)
    if args.write_splits:
        if SPLITS_FILE.exists():
            raise SystemExit(f"{SPLITS_FILE} already exists; the question sets are fixed. Delete it deliberately to redraw.")
        s = build_splits()
        SPLITS_FILE.write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")
    s = splits()
    print(json.dumps({"tuning": len(s["tuning"]), **{k: len(v) for k, v in s["eval"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
