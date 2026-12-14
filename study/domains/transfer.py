"""Transfer pairs for the qualifier scorer from four independently annotated datasets (journal revision, R1.8).

The qualifier scorer reads (query + anchor passage, candidate passage) and scores whether the
candidate states a condition, exception or qualification on what the anchor says. This module turns
the existing human labels of four public datasets into such pairs by fixed rules; nothing is
annotated anew, no language model is used, and every rule below is deterministic (file order, no
sampling). ``pairs(dataset)`` returns the pairs; ``study.domains.scorer_transfer`` scores them.

    from study.domains import transfer
    transfer.fetch()                   # downloads into data/external/transfer/<dataset>/ (gitignored)
    transfer.pairs("dnli")             # tuple[TPair, ...]

Label 1 means "the candidate qualifies the anchor" in the dataset's own terms (a weakener, a rule
condition, an undercutter, complementary partial answers); label 0 is every other pair the rule
builds. ``category`` keeps the dataset's own fine-grained label, ``group`` the part / sub-domain.

dnli -- Defeasible NLI (Rudinger et al., Findings of EMNLP 2020), MIT licence
-----------------------------------------------------------------------------
Files: the TEST split of each part (defeasible-atomic, -snli, -social), pinned commit c675ffc.
One record = one (premise, hypothesis, update) written by a crowd worker as a strengthener or a
weakener of the hypothesis.

* Records with ``UpdateTypeImpossible`` true (the worker declared no update possible; ``Update`` is
  empty) are dropped, as in the paper's experiments (repository README); so are records whose
  update is empty after stripping.
* atomic, snli: anchor = ``Premise + " " + Hypothesis``; query = "".
* social: there is no premise; anchor = ``Hypothesis`` (the rule of thumb, identical to
  ``SocialChemROT``). The records also carry ``SocialChemSituation`` (the Reddit situation the rule of
  thumb was written for), but workers were shown only the hypothesis when writing updates (paper
  section 5.2) and the paper's social task is (no premise, H, U) (Table 3). The situation is
  therefore NOT used as the query by default (query = ""); set ``SOCIAL_SITUATION_AS_QUERY = True``
  to put it there instead.
* candidate = ``Update``; label 1 = weakener, 0 = strengthener; category = ``UpdateType``;
  group = part ("atomic", "snli", "social").
* Exact duplicates of (query, anchor, candidate, label) within a part are kept once (first in file
  order). Identical (anchor, candidate) texts written with opposite labels are kept both ways: they
  are the dataset's own labels.
* Labels are the elicitation intent of the writer, not the validators' judgement (the validation
  labels are not released per record).

sharc -- ShARC (Saeidi et al., EMNLP 2018), CC BY-SA 3.0
---------------------------------------------------------
File: ``sharc1-official.zip``. Splits: dev AND test. The brief said dev because the test set may be
hidden; the official package now ships the test set ("made public as of the 9th February, 2024"),
so both held-out splits are used to make the set larger (the split is the second field of the id;
nothing here was trained on ShARC). Train is not used.

A *tree* is one (rule snippet, input question) with all its utterances. Utterances listed in
``sharc_negative_question_utterance_ids.txt`` (a question paired with another tree's snippet,
answer "Irrelevant") are dropped. The follow-up questions of a tree are the union over its
utterances of ``history[].follow_up_question``, ``evidence[].follow_up_question`` and ``answer``
when the answer is not Yes/No/Irrelevant (i.e. is itself a follow-up question). Crowd workers wrote
each follow-up question to ask about one piece of information in the rule text needed to answer the
input question (paper section 3.3).

Units (``sharc_units``): the snippet is split into lines; empty lines are skipped.

1. A line starting with ``#`` is one *heading* unit (the ``#`` marks removed).
2. A line starting with one or more of ``*``, ``-``, ``+``, ``•`` or with ``<digits>.``/``<digits>)``,
   then whitespace, is one *bullet* unit (marker removed; the whole bullet kept, never split).
3. Any other line is split into sentences at whitespace that follows ``.``, ``!`` or ``?``
   (optionally followed by a closing quote or bracket) and precedes an upper-case letter, digit,
   opening quote or bracket -- except after an abbreviation (a one-letter word, a word with an
   inner dot such as ``U.S.``/``e.g.``, or one of ``_ABBREV``).
4. Each sentence is split into clauses (``sharc_clauses``), because many rule sentences state the
   outcome and its condition together ("You may get X if you Y"):
   a. a sentence starting with if / unless / provided / providing / as long as / only if / even if
      is cut after the first comma that is followed by a subject-like word (pronoun, determiner,
      ``_SUBJ``) or a capitalised word: "If you're single and under 35," | "you can only get ...";
   b. every piece is then cut before each internal marker (if, unless, provided, providing, as long
      as, except, only if, even if, but if, but only if, but unless) unless the preceding word is in
      ``_NOSPLIT`` (e.g. "check if", "only if", "otherwise provided").
   A cut is made only if both sides have at least ``MIN_CLAUSE_WORDS`` (3) words. A sentence that is
   cut yields *clause* units, an uncut one a *sentence* unit.
5. Units with no content token (below) are dropped (e.g. a bare "or" between bullets).

Content tokens (``_content``): lower-cased ``[a-z0-9]+`` tokens (curly apostrophes normalised; a
trailing ``'s``/``n't`` split off), minus a fixed stop-word list (function words, pronouns,
auxiliaries and the question words of follow-ups), crude suffix stripping (``ies``->``y``; ``ing``,
``ed`` removed from tokens longer than 5 letters; plural ``s`` removed from tokens longer than 3 not
ending in ``ss``/``us``/``is``).

Alignment (``sharc_align``): a follow-up question F *targets* the unit U that maximises the recall
``|F & U| / |F|`` of F's content tokens in U, ties broken by the precision ``|F & U| / |U|`` and then
by the earlier unit, provided the recall is at least ``SHARC_MIN_RECALL`` (0.5). A unit is a
*condition unit* of the tree if some follow-up question of the tree targets it. Follow-ups with no
content token, or whose best recall is below the threshold, target nothing.

Anchor: the non-condition unit that best matches the tree's input question by the same recall /
precision / position rule; if no non-condition unit shares a content token with the question, the
first non-condition unit; if every unit is a condition unit, the first unit. Candidates: every other
unit of the snippet. Label 1 = candidate is a condition unit; category = "condition" / "other";
query = the input question only (scenarios differ between the utterances of one tree, many are
empty, and one set of pairs per tree is wanted); group = source website (``source_url`` host without
``www.``). Ids: ``sharc/<split>/<tree_id>/<candidate unit index>``.

``sharc_tree_info()`` returns, per tree, the units, alignments, anchor and the anchor rule used
("question_match" / "first_free_unit" / "first_unit_all_conditions"), for sensitivity analyses
(e.g. keeping only trees whose anchor was found by question match).

Validation (inspection of printed examples while this module was written): 30 follow-up questions drawn with
``random.Random(99)`` from the final rule's 546 (tree, follow-up) alignments: 29 aligned, of which
28 point to the unit that states what the follow-up asks (precision 28/29; the error aligns "Are you
living in the UK?" to the outcome sentence "You may be able to claim tax credits, just as if you were
living in the UK."; one further case, "Are you married to your employer?" -> the heading "Married
Couples in Business", was judged correct but is arguable); 1 follow-up was left unaligned although a
matching clause exists ("Are you willing to voluntarily accept the loan?"). Over all trees 525 of
546 follow-ups align (96%). An earlier sample of 30 (seed 2026, used while developing the splitter)
had 27/27 correct alignments and 2 misses that the final rule (bullets left whole) fixes.

Known limits: a unit that is a condition but that no follow-up asked about (the input question did
not need it) is labelled 0; the alignment is lexical; alternatives in one list ("one of the
following") are condition units only if a follow-up asked about them; the anchor is the outcome
statement in roughly half of the trees inspected -- in the rest it is a heading (fallback) or a
neighbouring sentence, and snippets whose single sentence carries both the outcome and the
condition without a marker give one unit and no pair.

microtext -- Argumentative microtext corpus (Peldszus & Stede 2016), CC BY-NC-SA 4.0
------------------------------------------------------------------------------------
Files: the 112 English ``corpus/en/micro_*.xml`` graphs, pinned commit 6707c13. Every ADU is one EDU
in this release (checked), so the text of an ADU is the text of the EDU(s) linked to it by ``seg``
edges, joined in document order. One pair per argumentative edge (``sup``, ``exa``, ``reb``,
``und``, ``add``):

* candidate = the text of the edge's source ADU.
* target is an ADU: anchor = its text.
* target is a relation (undercuts attack a relation): anchor = text of the relation's source + " " +
  text of the relation's target (applied recursively when that target is itself a relation).
* ``add`` (a linked co-premise; it joins the relation it points to): anchor = the anchor of the
  joined relation, and the pair takes the joined relation's function for its label (1 iff that
  relation, followed through further ``add`` edges, is ``und``: one pair in the corpus); category
  stays "add".
* label 1 = ``und`` (undercut), 0 = ``sup``/``exa``/``reb``/``add``-to-non-undercut. category = the
  edge type spelled out ("support", "example", "rebut", "undercut", "add"); group = "microtext";
  query = "" (texts have a topic id but no question). Ids: ``microtext/<text id>/<edge id>``.

conflicts -- CONFLICTS (Cattan et al. 2025), Apache-2.0
-------------------------------------------------------
File: ``conflicts.jsonl``, pinned commit 81ba921. Labels are per query (expert annotators: two
independent, reconciliation, third-expert review). Pairs are (search result i, search result j),
i < j, within a query: anchor = result i, candidate = result j (the scorer is applied in both
directions downstream).

* Passage text of a result: its Google ``snippet`` (if any) followed by its ``short_text`` (the
  512-token query-relevant window the annotators saw), whitespace-normalised and cut to the first
  ``CONFLICTS_WORDS`` (150) words -- the chunk length the scorer was trained on, and short enough
  that query + anchor + candidate fit its 512-token input. If both are empty, the first 150 words of
  ``response_str``; if that is empty too, the result is skipped.
* Cap (fixed rule): only the first ``CONFLICTS_TOP`` (6) usable results in file order are paired,
  giving at most C(6, 2) = 15 pairs per query. Pairs whose two passages are identical are dropped.
* label 1 iff the query's ``conflict_type`` is "Complementary information"; category =
  ``conflict_type``; group = ``conflict_type``; query = ``question``.
  Ids: ``conflicts/<line index>/<i>-<j>``.
* The label is a query-level label copied to every pair of the query: within a "complementary"
  query some pairs are redundant or off-topic, and "complementary" also covers queries with several
  distinct valid answers (not only conditional ones). Treat it as a weak, query-level signal.

Agreement statistics (``AGREEMENT``) are quoted from the papers with page and section.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from study.domains import DATA_ROOT

ROOT = DATA_ROOT / "transfer"
DATASETS = ("dnli", "sharc", "microtext", "conflicts")

_DNLI = "https://raw.githubusercontent.com/rudinger/defeasible-nli/c675ffc1b0eec5fa56287f08490da8ed43c1ecc5"
_MT = "https://raw.githubusercontent.com/peldszus/arg-microtexts/6707c133de713130cabe647f2f218681d65fdc15"
_CONF = "https://raw.githubusercontent.com/google-research-datasets/rag_conflicts/81ba921dd684a93db41a7e9dda6b6a7c67348a88"

DNLI_PARTS = ("atomic", "snli", "social")
MICROTEXT_IDS = (
    *(f"micro_b{i:03d}" for i in range(1, 65) if i not in (43, 63)),
    *(f"micro_d{i:02d}" for i in range(1, 24)),
    *(f"micro_k{i:03d}" for i in (*range(1, 5), *range(6, 26), 27, 29, 31)),
)

#: dataset -> {local file (under data/external/transfer/<dataset>/): url}
SOURCES: dict[str, dict[str, str]] = {
    "dnli": {
        **{f"{p}_test.jsonl": f"{_DNLI}/data/defeasible-nli/defeasible-{p}/test.jsonl" for p in DNLI_PARTS},
        "README.md": f"{_DNLI}/README.md",
        "LICENSE.txt": f"{_DNLI}/LICENSE",
    },
    "sharc": {
        "sharc1-official.zip": "https://sharc-data.github.io/data/sharc1-official.zip",
    },
    "microtext": {
        **{f"en/{i}.xml": f"{_MT}/corpus/en/{i}.xml" for i in MICROTEXT_IDS},
        "README.md": f"{_MT}/README.md",
        "LICENSE.txt": f"{_MT}/LICENSE",
    },
    "conflicts": {
        "conflicts.jsonl": f"{_CONF}/conflicts.jsonl",
        "README.md": f"{_CONF}/README.md",
        "LICENSE.txt": f"{_CONF}/LICENSE",
    },
}

#: dataset -> published agreement statistic, quoted with its source
AGREEMENT: dict[str, str] = {
    "dnli": (
        "Krippendorff's alpha = 0.62 (SNLI), 0.67 (ATOMIC), 0.69 (Social Norms): three crowd workers rated "
        "each collected update on a 5-point scale from 'weakens a lot' to 'strengthens a lot' "
        "(Rudinger et al., Findings of EMNLP 2020, section 5.3 'Validation', p. 4665). The same page "
        "(Figure 2) reports that validators assigned the intended type to 77.2/69.0/84.6% of weakeners "
        "and 89.7/87.4/90.1% of strengtheners (SNLI/ATOMIC/SOCIAL)."
    ),
    "sharc": (
        "Dialog construction: 'a three-way annotator agreement at a Fleiss' Kappa level of 0.71' "
        "(Saeidi et al., EMNLP 2018, section 1, p. 2088). On 200 rule texts annotated by three workers each, "
        "deciding YES / NO / follow-up question: 72.3% three-way answer agreement, Cohen's kappa 0.82 "
        "(two of three annotators, 100 random draws averaged), BLEU-1..4 between annotators' follow-up "
        "questions 0.71/0.63/0.58/0.58 (section 4.1, p. 2091). No agreement is reported for which "
        "rule-text unit a follow-up question asks about; the unit alignment here is this module's own rule."
    ),
    "microtext": (
        "Fleiss' kappa = 0.83 on the full label set (role, function incl. support/rebut/undercut, "
        "attachment), 0.95 for supporting vs attacking, perfect agreement for proponent vs opponent: "
        "three expert annotators (two guideline authors, one postdoc) on 23 microtexts "
        "(Peldszus 2014, ArgMining workshop at ACL, section 3 'Reliability of annotation', p. 90; "
        "restated in Peldszus & Stede 2016, ECA proceedings, section 4). The full corpus was then "
        "annotated by one expert annotator, checked, with controversial instances reconciled by two or "
        "more experts (Peldszus & Stede, section 4); annotation was done on the German originals and "
        "carried to the professional English translation, which preserves segmentation and order. "
        "No per-category kappa for undercut is reported."
    ),
    "conflicts": (
        "No inter-annotator agreement statistic is reported. Each instance 'was annotated by two "
        "independent annotators with linguistic expertise, followed by a reconciliation phase to resolve "
        "discrepancies and a review step performed by a third expert annotator' (Cattan et al. 2025, "
        "arXiv:2506.08500v2, section 3 'Annotation Process', p. 5). Label counts (Table 2, p. 5): no "
        "conflict 161, complementary information 115, conflicting opinions 115, outdated information 62, "
        "misinformation 5 (458 queries)."
    ),
}

#: the headline statistic of ``AGREEMENT`` in structured form, for the paper's transfer table
#: (low == high when one value is published; None when no statistic is reported)
AGREEMENT_STAT: dict[str, dict] = {
    "dnli": {"statistic": "Krippendorff's alpha", "low": 0.62, "high": 0.69},
    "sharc": {"statistic": "Fleiss' kappa", "low": 0.71, "high": 0.71},
    "microtext": {"statistic": "Fleiss' kappa", "low": 0.83, "high": 0.83},
    "conflicts": {"statistic": None, "low": None, "high": None},
}

SOCIAL_SITUATION_AS_QUERY = False
SHARC_SPLITS = ("dev", "test")
SHARC_MIN_RECALL = 0.5
CONFLICTS_WORDS = 150
CONFLICTS_TOP = 6
CONFLICTS_POSITIVE = "Complementary information"


@dataclass(frozen=True)
class TPair:
    id: str
    dataset: str        # "dnli", "sharc", "microtext", "conflicts"
    query: str          # question or context the pair is judged under ("" if none)
    anchor: str         # the rule / statement / claim being qualified
    candidate: str      # the passage that may qualify it
    label: int          # 1 = candidate qualifies the anchor, 0 = not
    category: str       # the dataset's own fine-grained label for this pair
    group: str          # sub-domain or part


# --------------------------------------------------------------------------------------------- fetch

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, attempts: int = 4) -> None:
    """Stream ``url`` to ``dest`` via a ``.part`` file; retries transient network errors."""
    tmp = dest.with_name(dest.name + ".part")
    for k in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-data-fetch"})
            with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:  # noqa: S310 (fixed https URLs)
                for block in iter(lambda: resp.read(1 << 20), b""):
                    fh.write(block)
            tmp.replace(dest)
            return
        except (OSError, http.client.HTTPException):
            tmp.unlink(missing_ok=True)
            if k == attempts - 1:
                raise
            time.sleep(2 * (k + 1))


def fetch() -> dict[str, dict[str, str]]:
    """Download what is missing; return ``{dataset: {file: sha256}}`` for every file."""
    out: dict[str, dict[str, str]] = {}
    for ds, files in SOURCES.items():
        for name, url in files.items():
            dest = ROOT / ds / name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                _download(url, dest)
            out.setdefault(ds, {})[name] = _sha256(dest)
    return out


def available(dataset: str) -> bool:
    return all((ROOT / dataset / name).exists() for name in SOURCES[dataset])


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _ws(text: str) -> str:
    return " ".join((text or "").split())


# ---------------------------------------------------------------------------------------------- dnli

def dnli_pairs(records, part: str) -> list[TPair]:
    out: list[TPair] = []
    seen: set[tuple] = set()
    for n, r in enumerate(records):
        update = _ws(r.get("Update", ""))
        if r.get("UpdateTypeImpossible") or not update:
            continue
        kind = r["UpdateType"]
        if kind not in ("weakener", "strengthener"):
            raise ValueError(f"dnli/{part}: unknown UpdateType {kind!r}")
        hyp = _ws(r["Hypothesis"])
        if part == "social":
            anchor = hyp
            query = _ws(r.get("SocialChemSituation", "")) if SOCIAL_SITUATION_AS_QUERY else ""
        else:
            anchor = f"{_ws(r['Premise'])} {hyp}"
            query = ""
        label = int(kind == "weakener")
        key = (query, anchor, update, label)
        if key in seen:
            continue
        seen.add(key)
        out.append(TPair(f"dnli/{part}/{n}", "dnli", query, anchor, update, label, kind, part))
    return out


def _dnli() -> list[TPair]:
    out: list[TPair] = []
    for part in DNLI_PARTS:
        out += dnli_pairs(_jsonl(ROOT / "dnli" / f"{part}_test.jsonl"), part)
    return out


# --------------------------------------------------------------------------------------------- sharc

_STOP = frozenset("""
a about above after again against all also am an and any are aren as at be because been before being below
between both but by can cannot could did didn do does doesn doing don down during each either etc few for
from further had has hasn have haven having he her here hers herself him himself his how i if in into is
isn it its itself just may me might more most must my myself no nor not now of off on once only or other
our ours ourselves out over own per please same shall she should so some such than that the their theirs
them themselves then there these they this those through to too under until up upon us very via was wasn
we were weren what when where whether which while who whom whose why will with within without would you
your yours yourself yourselves s t ll ve re d m nt n
""".split())


def _stem(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 5 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 5 and t.endswith("ed"):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def _content(text: str) -> frozenset[str]:
    t = text.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"'s\b", " ", t)
    return frozenset(_stem(w) for w in re.findall(r"[a-z0-9]+", t) if w not in _STOP)


_BULLET = re.compile(r"^(?:[*+\-•]+|\d+[.)])\s+")
_SENT = re.compile(r"([.!?][\"'”’)]?)\s+(?=[A-Z0-9\"'“‘(])")
_ABBREV = frozenset("e.g i.e etc no nos mr mrs ms dr st inc ltd co vs approx sec ch para art fig cf".split())


def _abbrev(head: str) -> bool:
    """True if ``head`` ends in an abbreviation rather than a sentence (``U.S.``, ``e.g.``, ``No.``, ``A.``)."""
    if not head.endswith("."):
        return False
    words = head[:-1].split()
    w = words[-1].lower().strip("(\"'“‘") if words else ""
    return len(w) <= 1 or "." in w or w in _ABBREV


_LEAD = re.compile(r"^(?:if|unless|provided|providing|as long as|only if|even if)\b", re.I)
_SUBJ = frozenset("""you your yours they their it its the this that these those we our he she his her there an a any
all no each every people someone some anyone nobody one""".split())
_MARK = re.compile(r"\s(?=(?:if|unless|provided|providing|as long as|except|only if|even if|but if|but only if|but unless)\b)")
_NOSPLIT = frozenset("only even but and or as otherwise check see ask know out decide tell whether matter what".split())
MIN_CLAUSE_WORDS = 3


def _split_leading(s: str) -> list[str]:
    """``If X, Y`` -> [``If X,``, ``Y``] at the first comma followed by a subject-like word."""
    if not _LEAD.match(s):
        return [s]
    for m in re.finditer(r",\s+(\S+)", s):
        w = m.group(1).strip("\"'“‘(")
        if w.lower() in _SUBJ or w[:1].isupper():
            head, tail = s[:m.start() + 1], s[m.start(1):]
            if len(head.split()) >= MIN_CLAUSE_WORDS and len(tail.split()) >= MIN_CLAUSE_WORDS:
                return [head, tail]
            return [s]
    return [s]


def _split_marked(s: str) -> list[str]:
    """Split before each internal condition marker (if, unless, provided, as long as, except, ...)."""
    out, start = [], 0
    for m in _MARK.finditer(s):
        if m.start() <= start:
            continue
        prev = re.findall(r"[a-z]+", s[start:m.start()].lower())
        if not prev or prev[-1] in _NOSPLIT:
            continue
        head, tail = s[start:m.start()], s[m.end():]
        if len(head.split()) >= MIN_CLAUSE_WORDS and len(tail.split()) >= MIN_CLAUSE_WORDS:
            out.append(head)
            start = m.end()
    out.append(s[start:])
    return out


def sharc_clauses(sentence: str) -> list[str]:
    return [_ws(c) for p in _split_leading(sentence) for c in _split_marked(p) if _ws(c)]


def sharc_units(snippet: str) -> list[tuple[str, str]]:
    """``[(kind, text)]`` with kind in heading / bullet / sentence / clause, in snippet order."""
    units: list[tuple[str, str]] = []
    for raw in snippet.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            units.append(("heading", _ws(line.lstrip("#"))))
            continue
        if _BULLET.match(line):
            kind, sents = "bullet", [_ws(_BULLET.sub("", line, count=1))]
        else:
            # a closing quote/bracket stays with the sentence it ends
            kind, sents, last = "sentence", [], 0
            for m in _SENT.finditer(line):
                if _abbrev(line[last:m.end(1)]):
                    continue
                sents.append(line[last:m.end(1)])
                last = m.end()
            sents.append(line[last:])
        for s in (_ws(x) for x in sents):
            cl = [] if not s else [s] if kind == "bullet" else sharc_clauses(s)
            units += [(kind if len(cl) == 1 else "clause", c) for c in cl]
    return [(k, u) for k, u in units if _content(u)]


def _best(tokens: frozenset[str], unit_tokens: list[frozenset[str]], allowed) -> tuple[int, float]:
    """Index of the allowed unit maximising (recall of ``tokens``, precision, -index), and that recall."""
    best, key = -1, None
    for i in allowed:
        u = unit_tokens[i]
        inter = len(tokens & u)
        k = (inter / len(tokens), inter / len(u), -i)
        if key is None or k > key:
            best, key = i, k
    return best, (key[0] if key else 0.0)


def sharc_align(followup: str, unit_texts: list[str]) -> int | None:
    """Index of the unit ``followup`` targets, or None (see module docstring)."""
    f = _content(followup)
    if not f or not unit_texts:
        return None
    toks = [_content(u) for u in unit_texts]
    i, rec = _best(f, toks, range(len(toks)))
    return i if rec >= SHARC_MIN_RECALL else None


def sharc_tree(snippet: str, question: str, followups) -> dict:
    """Units, condition units, anchor and which rule chose it, for one tree."""
    units = sharc_units(snippet)
    texts = [u for _, u in units]
    toks = [_content(u) for u in texts]
    targets = {f: sharc_align(f, texts) for f in sorted(set(followups)) if f}
    cond = sorted({i for i in targets.values() if i is not None})
    free = [i for i in range(len(units)) if i not in cond]
    q = _content(question)
    if not free:
        anchor, rule = 0, "first_unit_all_conditions"
    else:
        i, rec = _best(q, toks, free) if q else (-1, 0.0)
        anchor, rule = (i, "question_match") if rec > 0 else (free[0], "first_free_unit")
    return {"units": units, "targets": targets, "conditions": cond, "anchor": anchor, "anchor_rule": rule}


def _sharc_negq(z: zipfile.ZipFile) -> set[str]:
    raw = z.read("sharc1-official/negative_sample_utterance_ids/sharc_negative_question_utterance_ids.txt")
    return set(raw.decode("utf-8").split())


def sharc_trees(utterances, negative_ids: set[str]) -> list[dict]:
    """Group utterances into trees (first-appearance order); collect follow-up questions."""
    trees: dict[str, dict] = {}
    for u in utterances:
        if u["utterance_id"] in negative_ids:
            continue
        t = trees.setdefault(u["tree_id"], {"tree_id": u["tree_id"], "snippet": u["snippet"],
                                            "question": u["question"], "url": u["source_url"], "followups": set()})
        if (t["snippet"], t["question"]) != (u["snippet"], u["question"]):
            raise ValueError(f"sharc: tree {u['tree_id']} has more than one snippet/question")
        for h in (*u.get("history", ()), *u.get("evidence", ())):
            # one dev evidence item spells the key "followup_question"
            t["followups"].add(_ws(h.get("follow_up_question", h.get("followup_question", ""))))
        if u["answer"] not in ("Yes", "No", "Irrelevant"):
            t["followups"].add(_ws(u["answer"]))
    return list(trees.values())


def sharc_pairs(trees: list[dict], split: str) -> list[TPair]:
    out: list[TPair] = []
    for t in trees:
        tr = sharc_tree(t["snippet"], t["question"], t["followups"])
        units, cond, a = tr["units"], set(tr["conditions"]), tr["anchor"]
        host = urlparse(t["url"]).netloc.lower().removeprefix("www.")
        for i, (_, text) in enumerate(units):
            if i == a:
                continue
            lab = int(i in cond)
            out.append(TPair(f"sharc/{split}/{t['tree_id']}/{i}", "sharc", _ws(t["question"]), units[a][1], text,
                             lab, "condition" if lab else "other", host))
    return out


def _sharc_load() -> dict[str, list[dict]]:
    with zipfile.ZipFile(ROOT / "sharc" / "sharc1-official.zip") as z:
        neg = _sharc_negq(z)
        return {sp: sharc_trees(json.loads(z.read(f"sharc1-official/json/sharc_{sp}.json")), neg)
                for sp in SHARC_SPLITS}


def sharc_tree_info() -> dict[str, dict]:
    """``{"<split>/<tree_id>": sharc_tree(...) + host}`` for every tree that ``pairs("sharc")`` uses."""
    out: dict[str, dict] = {}
    for sp, trees in _sharc_load().items():
        for t in trees:
            out[f"{sp}/{t['tree_id']}"] = {**sharc_tree(t["snippet"], t["question"], t["followups"]),
                                           "question": t["question"], "url": t["url"]}
    return out


def _sharc() -> list[TPair]:
    out: list[TPair] = []
    for sp, trees in _sharc_load().items():
        out += sharc_pairs(trees, sp)
    return out


# ----------------------------------------------------------------------------------------- microtext

_MT_TYPES = {"sup": "support", "exa": "example", "reb": "rebut", "und": "undercut", "add": "add"}


def microtext_pairs(xml_text: str) -> list[TPair]:
    root = ET.fromstring(xml_text)
    tid = root.get("id")
    edus = {e.get("id"): _ws(e.text or "") for e in root.iter("edu")}
    order = {e: k for k, e in enumerate(edus)}
    edges = {e.get("id"): e for e in root.iter("edge")}
    adu_edus: dict[str, list[str]] = {}
    for e in edges.values():
        if e.get("type") == "seg":
            adu_edus.setdefault(e.get("trg"), []).append(e.get("src"))
    adu_text = {a: " ".join(edus[x] for x in sorted(xs, key=order.__getitem__)) for a, xs in adu_edus.items()}

    def text(node: str, depth: int = 0) -> str:
        if depth > 20:
            raise ValueError(f"microtext {tid}: relation cycle at {node}")
        if node in adu_text:
            return adu_text[node]
        e = edges[node]
        return f"{text(e.get('src'), depth + 1)} {text(e.get('trg'), depth + 1)}"

    def joined(edge_id: str, depth: int = 0):
        """For an add edge: the relation it joins, followed through further add edges."""
        e = edges[edges[edge_id].get("trg")]
        if depth > 20:
            raise ValueError(f"microtext {tid}: add cycle at {edge_id}")
        return joined(e.get("id"), depth + 1) if e.get("type") == "add" else e

    out: list[TPair] = []
    for eid, e in edges.items():
        typ = e.get("type")
        if typ == "seg":
            continue
        if typ not in _MT_TYPES:
            raise ValueError(f"microtext {tid}: unknown edge type {typ!r}")
        rel = joined(eid) if typ == "add" else e
        anchor = text(rel.get("trg"))
        label = int(rel.get("type") == "und")
        out.append(TPair(f"microtext/{tid}/{eid}", "microtext", "", anchor, adu_text[e.get("src")],
                         label, _MT_TYPES[typ], "microtext"))
    return out


def _microtext() -> list[TPair]:
    out: list[TPair] = []
    for i in MICROTEXT_IDS:
        out += microtext_pairs((ROOT / "microtext" / "en" / f"{i}.xml").read_text(encoding="utf-8"))
    return out


# ----------------------------------------------------------------------------------------- conflicts

def conflicts_passage(result: dict) -> str:
    text = _ws(f"{result.get('snippet') or ''} {result.get('short_text') or ''}")
    if not text:
        text = _ws(result.get("response_str") or "")
    return " ".join(text.split()[:CONFLICTS_WORDS])


def conflicts_pairs(records) -> list[TPair]:
    out: list[TPair] = []
    for n, r in enumerate(records):
        cat = _ws(r["conflict_type"])
        texts = [t for t in (conflicts_passage(s) for s in r["search_results"]) if t][:CONFLICTS_TOP]
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if texts[i] == texts[j]:
                    continue
                out.append(TPair(f"conflicts/{n}/{i}-{j}", "conflicts", _ws(r["question"]), texts[i], texts[j],
                                 int(cat == CONFLICTS_POSITIVE), cat, cat))
    return out


def _conflicts() -> list[TPair]:
    return conflicts_pairs(_jsonl(ROOT / "conflicts" / "conflicts.jsonl"))


# ---------------------------------------------------------------------------------------------- api

_BUILDERS = {"dnli": _dnli, "sharc": _sharc, "microtext": _microtext, "conflicts": _conflicts}


@lru_cache(maxsize=None)
def pairs(dataset: str) -> tuple[TPair, ...]:
    if dataset not in _BUILDERS:
        raise KeyError(f"unknown dataset {dataset!r}; one of {DATASETS}")
    if not available(dataset):
        raise FileNotFoundError(f"{dataset}: data missing under {ROOT / dataset}; run transfer.fetch()")
    out = tuple(_BUILDERS[dataset]())
    ids = [p.id for p in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{dataset}: duplicate pair ids")
    return out


def stats(dataset: str) -> dict:
    """Counts for the record: pairs, positives, negatives, per category, per group."""
    from collections import Counter

    ps = pairs(dataset)
    return {"pairs": len(ps), "positives": sum(p.label for p in ps), "negatives": sum(1 - p.label for p in ps),
            "categories": dict(sorted(Counter(p.category for p in ps).items())),
            "groups": dict(sorted(Counter(p.group for p in ps).items())),
            "positives_by_group": dict(sorted(Counter(p.group for p in ps if p.label).items()))}
