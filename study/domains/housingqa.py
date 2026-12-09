"""Housing Statute QA: U.S. state housing and eviction statutes (journal revision, R1.2; exploratory).

Source
    Hugging Face ``reglab/housing_qa`` at revision ``761550cc974fa1d9141ffd39014db89efa2a7230``
    (files pinned by SHA-256 in ``PINNED``), licence CC-BY-SA-4.0. Zheng, Guha et al., "A
    Reasoning-Focused Legal Retrieval Benchmark", CS&Law 2025. ``questions.json`` has 6,853 yes/no
    questions about the housing law of one jurisdiction each, written from the Legal Services
    Corporation Eviction Laws Database, with gold statutes (``statutes[].statute_idx``, ``citation``,
    ``excerpt``) chosen by legally trained researchers and a ``caveats`` list of researcher-written
    qualifiers (1,512 questions have a non-empty caveat). ``statutes.tsv`` (columns ``citation``,
    ``path``, ``state``, ``text``, ``idx``; 1,837,403 rows) is the Justia statute corpus as of 2020/21.

What the corpus actually is (checked on the file, not assumed)
    * One row per statute **section**, not per subsection: ``idx`` is the row number, ``path`` is the
      heading hierarchy joined by ``|`` (code | title | chapter | ... | section heading), and the
      subsections live inside ``text``. Several gold citations of one question therefore share one
      ``statute_idx`` (e.g. ``CONN. GEN. STAT. § 47-88B(B)``, ``(F)``, ``(G)`` -> row 390208).
    * Some ``statute_idx`` values point to a section with the right number in the wrong title or code
      (``MD. CODE, REAL PROPERTY § 8-401`` -> ``MD. State Personnel and Pensions Code Ann. § 8-401``;
      ``VT. STAT. TIT. 9, § 4467`` -> ``32 V.S.A. § 4467``); the gold excerpt is not in that text.
    * In some states (Colorado, Georgia, Mississippi, Tennessee) Justia dropped the ``(a)``/``(1)``
      enumerators from ``text``; the paragraph breaks survive only as runs of spaces.
    * The Puerto Rico corpus is in Spanish; its gold excerpts and questions are in English.

Mapping rules (every one deterministic; no model, no new annotation)

1. *Elements.* A section's ``text`` is cut into elements, each tagged ``<p>..</p>``, by a rule that
   never looks at the gold: a break at every ``|``; before an enumerator (``(a)``, ``(1)``, ``(ii)``,
   ``(e.5)``, ``1.``) that follows ``.``, ``:`` or ``;`` or a run of two or more spaces (a ``1.``
   not directly after a number's full stop, so ``534.350.`` stays whole), and before
   ``A.`` or ``II.`` after one of those marks and a space (so ``U.S.`` is not cut); at a
   sentence end (``.``, ``?`` or ``!`` then a space and a capital, digit, quote or bracket, unless
   the word before the full stop is a citation abbreviation such as ``Sec.``, ``Stat.``, ``ch.`` or
   a single letter); and after ``:`` or ``;`` followed by three or more spaces. Whitespace is
   collapsed; a piece without a word of three letters (a bare ``(a)`` or ``1.``) is joined to the
   next. Elements are thus sentences and enumerated items -- the units a chunker can put a boundary
   between.
2. *Documents.* One ``cqa.Doc`` per corpus row (section), elements in text order, ``title`` = the
   corpus citation (year dropped) and the section heading from ``path``, ``url`` = the citation.
3. *Which sections.* A section's *chapter* is its ``path`` without the last component (the section's
   own heading), i.e. the smallest heading unit that contains it (an article in California, a
   chapter in most states, the whole title where the code has no chapters, e.g. Arizona, New
   Jersey, Oklahoma). Two exceptions forced by the file: Illinois paths stop at the article (no
   section component), so the whole path is the chapter; New York paths are one string, cut before
   ``" <section number> - "``. For each state the collection holds every section of every chapter
   that contains a gold section or a caveat-cited section of one of the state's kept questions.
   ``scope`` = that state's documents.
4. *Gold passages.* A gold entry is located by its ``excerpt``, which is the researchers' own text
   of the provision. Text is compared after lower-casing, deleting parenthesised enumerators and
   keeping only letters and digits (so a stripped ``(a)`` is not a mismatch). The excerpt is looked
   for whole; failing that, sentence by sentence (pieces of 20+ characters, in order), and it is
   *located* if pieces covering at least half of it are found. The gold elements are the elements
   that overlap the located text. The sections searched are the row ``statute_idx`` names, then the
   other sections of the same state with the same section number (other codes or titles, and other
   versions), best citation match first (rule 5); the first in which the excerpt is located wins
   and an entry located outside the named row is recorded as *relinked*. Only if no section holds
   the excerpt verbatim (whole or by pieces) are the same sections tried, in the same order, by word
   alignment (``difflib``, runs of 4+ words in common covering at least half of the excerpt's
   words): the corpus is the 2021 text and some excerpts quote an earlier version of an amended
   section. How each entry was located is kept in ``meta``. A gold entry located nowhere is
   dropped; a question none of whose gold is located is excluded.
5. *Citations.* Parsed from text (caveats and gold citations alike) by: normalising the section sign
   (``§``, a mis-decoded ``\\ufffd`` or ``Â§``), dashes and spaces; taking each ``§``/``§§`` (and
   Louisiana ``art.``), plus the sign-less forms ``<ch> ILCS``/``Ill. Comp. Stat. <act>/<sec>`` and
   ``N.J. Stat. <title>:<sec>``; reading the section number after it (Kansas numbers keep their
   comma, ``58-25,120``) and the subsection groups
   after that: ``(b)(1)(ii)``, an optional space before ``(``, lists ``(b), (f), (g)`` (a listed
   group replaces the deepest level of the same kind -- number, letter or roman numeral -- of the
   group before it) and ranges ``(b)-(d)``, ``(3)-(4)`` (expanded when both ends are numbers,
   single letters or roman numerals of the same kind). The code is read from the words between the
   previous sentence end or citation and the sign: a title or chapter number (``tit. 25``,
   ``ch. 186``, a leading ``14 M.R.S.A.``/``9 V.S.A.``) and the code-name words with state names,
   ``Stat.``, ``Ann.``, ``Code``, ``Gen.``, ``Rev.``, ``Laws`` etc. removed; a citation preceded only
   by punctuation (``§ 512.190(1), § 534.350``) inherits the code of the one before it. Case is
   ignored everywhere (gold citations are upper-cased). A leading zero of the first number and a
   repeated title prefix (``12 OK Stat § 12-1148.1``) are removed. A citation is resolved to a
   section of the question's state by section number; candidates in another title are dropped; if
   one of the question's own gold sections is a candidate, the candidates are restricted to those;
   among the rest, the one whose code words best match (each corpus code word that abbreviates or
   is abbreviated by a cited word scores +1, each other corpus code word -1) wins; a tie between
   different citations is *ambiguous* (unmatched), a tie between versions of one citation takes the
   first row.
6. *Caveat passages.* For a resolved caveat citation with a subsection, in order: the gold entries
   of the question in that section with the same subsection; else gold entries in a deeper
   subsection of it; else the subsection found by its enumerators in the section's elements (the
   element that opens -- after any section number, as in ``1161b. (a)`` -- with the last enumerator
   of the cited path, inside the elements of its parent, up to the next element that opens with an
   enumerator of the same kind or of an ancestor's kind); else gold entries of a
   shallower subsection containing it; else unmatched. A caveat citing only a section: the
   question's gold elements in that section if any; otherwise the section's elements only if it
   has a single element; otherwise unmatched.
7. *Questions.* Every question with at least one located gold entry, outside Puerto Rico. Condition
   elements = elements matched by the question's caveat. Answer elements = gold elements not among
   them; if every gold element is caveat-matched, answer = all gold elements (condition and answer
   then share elements and ``condition_only`` is empty). A question whose caveat is non-empty but
   matches no element is **excluded** (not counted as unconditional); a question whose caveat
   strings are all empty is unconditional. ``query`` = the question (written generically; the
   state is the scope). ``meta`` keeps the state, answer, caveat, parsed citations and the match
   status of each, and the relinked gold entries.

Building reads ``statutes.tsv`` twice as a stream (never whole): pass 1 keeps only the rows whose
section number some citation names; pass 2 keeps the full rows of the chapters those rows belong to
(peak memory about 0.3 GB; about 9 minutes on a laptop CPU). The result is cached in
``data/external/housingqa/collection.pkl`` under a key made of the input files' sizes and times and
the source of this module and of ``study.cqa``. ``notes`` records every count and exclusion, and
``notes["caveat_unmatched_questions"]`` lists each excluded caveat question with the reason.

    python -m study.domains.housingqa            # fetch if missing, then print check() and the counts
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import pickle
import re
import statistics as st
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from study import cqa
from study.domains import DATA_ROOT, Collection, DQuestion

HERE = DATA_ROOT / "housingqa"
_REV = "761550cc974fa1d9141ffd39014db89efa2a7230"
_HF = f"https://huggingface.co/datasets/reglab/housing_qa/resolve/{_REV}"

#: local file name -> URL (pinned to one revision of the dataset repository)
SOURCES: dict[str, str] = {
    "questions.json.zip": f"{_HF}/data/questions.json.zip",
    "statutes.tsv": f"{_HF}/data/statutes.tsv",
    "README.md": f"{_HF}/README.md",
    "housing_qa.py.txt": f"{_HF}/housing_qa.py",          # the dataset's loading script, kept as text
}

#: SHA-256 of each file as first fetched (the two data files equal the repository's LFS object ids)
PINNED: dict[str, str] = {
    "questions.json.zip": "7e7722c267d44ecc1f9f52d69109116d8a0a352b89f002438585872f67de9985",
    "statutes.tsv": "d974d2878a059dcaa41584a967ccc608bd6efaf91d78253100de7a187c06ac3a",
    "README.md": "62f947c0d969b5d66d4a376756ce7f68db6b4665d1842993d955d97de117aee6",
    "housing_qa.py.txt": "ae38e40ff6f72311dc39f7228685f342cd315fd75bd23b503e559e50032716db",
}

#: jurisdictions left out, and why
EXCLUDED_STATES = {"Puerto Rico": "corpus text is Spanish; questions and gold excerpts are English"}

LOCATE_MIN = 0.5            # share of an excerpt that must be found for it to count as located
PIECE_MIN = 20              # shortest normalised excerpt piece searched on its own
RUN_MIN = 4                 # shortest run of words that counts in the word alignment


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch() -> dict[str, str]:
    """Download missing files (streamed to disk) and return ``{file: sha256}``; a changed file is an error."""
    HERE.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, url in SOURCES.items():
        dest = HERE / name
        if not dest.exists():
            part = dest.with_name(dest.name + ".part")
            req = urllib.request.Request(url, headers={"User-Agent": "research-data-fetch"})
            with urllib.request.urlopen(req, timeout=300) as resp, part.open("wb") as fh:  # noqa: S310
                for block in iter(lambda: resp.read(1 << 22), b""):
                    fh.write(block)
            part.replace(dest)
        out[name] = _sha256(dest)
        if PINNED.get(name) and out[name] != PINNED[name]:
            raise RuntimeError(f"{dest}: sha256 {out[name]} != pinned {PINNED[name]}")
    return out


# --------------------------------------------------------------------------- #
# Elements: cutting a section's text
# --------------------------------------------------------------------------- #

# an enumerator in parentheses: (a) (1) (ii) (e.5) (1-B) (a-1) (A)
_ENUM = r"\((?:\d{1,3}[A-Za-z]{0,2}|[A-Za-z]{1,6})(?:[.\-][0-9A-Za-z]{1,3})?\)"
_AFTER_BREAK = r"(?:(?<=[.:;])|(?<=[.:;] )|(?<=\s\s))"
_BREAKS = [
    re.compile(_AFTER_BREAK + rf"(?={_ENUM})"),                                  # before (a)
    re.compile(r"(?:(?<=[.:;])(?<!\d[.:])|(?<=[.:;] )|(?<=\s\s))(?=\d{1,3}[A-Za-z]?\.\s)"),  # 1. (not 534.350.)
    re.compile(r"(?:(?<=[.:;] )|(?<=\s\s))(?=(?:[A-Za-z]|[IVX]{2,5})\.\s)"),      # before A. / II. (not U.S.)
    re.compile(r"(?<=[:;])(?=\s{3,})"),                                         # ;   (paragraph)
]
_SENT_END = re.compile(r"[.?!][\"”’')\]]?(?=\s+[\"“‘(\[A-Z0-9])")
_ABBREV = {
    "sec", "secs", "stat", "stats", "ch", "chs", "par", "pars", "no", "nos", "art", "arts", "ann", "rev",
    "gen", "gov", "govt", "dept", "st", "subd", "subds", "subch", "cl", "pt", "pts", "tit", "mr", "mrs",
    "ms", "dr", "jr", "sr", "inc", "co", "corp", "ltd", "v", "vs", "cf", "e.g", "i.e", "approx", "ft",
    "sq", "civ", "proc", "pro", "crim", "comp", "cons", "supp", "reg", "regs", "ord", "res", "amend",
    "app", "div", "vol", "ed", "p", "pp", "l", "c", "s", "h.b", "s.b", "a.b", "u.s", "u.s.c", "c.f.r",
}
_WORD3 = re.compile(r"[A-Za-z]{3}")


def _is_abbrev(text: str, end: int) -> bool:
    """Is the full stop at ``end`` the end of an abbreviation rather than of a sentence?"""
    m = re.search(r"([A-Za-z][A-Za-z.]*)$", text[:end])
    if not m:
        return False                       # "9-210." or "(a)." end sentences
    word = m.group(1).lower().rstrip(".")
    return len(word) == 1 or word in _ABBREV or bool(re.fullmatch(r"(?:[a-z]\.)+[a-z]", word))


def segment(text: str) -> list[str]:
    """Cut a section's text into elements (rule 1 of the module docstring)."""
    text = text.replace("\xa0", " ").replace(" ", " ").replace(" ", " ")
    cuts = {0, len(text)}
    for m in re.finditer(r"\|", text):
        cuts.update((m.start(), m.end()))
    for rx in _BREAKS:
        cuts.update(m.start() for m in rx.finditer(text))
    for m in _SENT_END.finditer(text):
        if text[m.start()] != "." or not _is_abbrev(text, m.start()):
            cuts.add(m.end())
    pos = sorted(cuts)
    pieces = [" ".join(text[a:b].replace("|", " ").split()) for a, b in zip(pos, pos[1:])]
    pieces = [p for p in pieces if any(ch.isalnum() for ch in p)]
    out: list[str] = []
    carry = ""
    for p in pieces:
        p = f"{carry} {p}".strip() if carry else p
        if _WORD3.search(p):
            out.append(p)
            carry = ""
        else:
            carry = p
    if carry:
        if out:
            out[-1] = f"{out[-1]} {carry}"
        else:
            out.append(carry)
    return out


_NORM_ENUM = re.compile(r"\((?:\d{1,3}[a-z]{0,2}|[a-z]{1,6})(?:[.\-][0-9a-z]{1,3})?\)")


def norm(text: str) -> str:
    """Lower-case, parenthesised enumerators deleted, letters and digits only (for locating excerpts)."""
    return re.sub(r"[^a-z0-9]", "", _NORM_ENUM.sub("", text.lower()))


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", _NORM_ENUM.sub(" ", text.lower()))


def locate(excerpt: str, elements: list[str]) -> tuple[tuple[int, ...], float, str]:
    """Element indices overlapping ``excerpt`` in a section, the share of the excerpt found, and how.

    ``exact`` (the whole normalised excerpt), ``pieces`` (its sentences, in order) or ``aligned`` (word
    alignment: runs of at least ``RUN_MIN`` words in common, for text amended since the excerpt was
    taken); ``""`` when less than ``LOCATE_MIN`` of the excerpt is found.
    """
    got, share = _locate_text(excerpt, elements)
    if got:
        return got, share, "exact" if share == 1.0 else "pieces"
    ex = _words(excerpt)
    owner = [i for i, e in enumerate(elements) for _ in _words(e)]
    body = [w for e in elements for w in _words(e)]
    if len(ex) < 8 or not body:
        return (), share, ""
    blocks = [b for b in difflib.SequenceMatcher(None, ex, body, autojunk=False).get_matching_blocks()
              if b.size >= RUN_MIN]
    aligned = sum(b.size for b in blocks) / len(ex)
    if aligned < LOCATE_MIN:
        return (), max(share, aligned), ""
    return tuple(sorted({owner[j] for b in blocks for j in range(b.b, b.b + b.size)})), aligned, "aligned"


def _locate_text(excerpt: str, elements: list[str]) -> tuple[tuple[int, ...], float]:
    norms = [norm(e) for e in elements]
    starts, at = [], 0
    for n in norms:
        starts.append(at)
        at += len(n)
    body = "".join(norms)

    def hit(a: int, b: int) -> set[int]:
        return {i for i, s in enumerate(starts) if s < b and s + len(norms[i]) > a}

    ex = norm(excerpt)
    if len(ex) < 8:
        return (), 0.0
    k = body.find(ex)
    if k >= 0:
        return tuple(sorted(hit(k, k + len(ex)))), 1.0
    found, pos, got = 0, 0, set()
    for piece in (norm(p) for p in segment(excerpt)):
        if len(piece) < PIECE_MIN:
            continue
        k = body.find(piece, pos)
        if k < 0:
            k = body.find(piece)
        if k >= 0:
            found += len(piece)
            got |= hit(k, k + len(piece))
            pos = k + len(piece)
    share = found / len(ex)
    return (tuple(sorted(got)), share) if share >= LOCATE_MIN else ((), share)


_LEAD = re.compile(r"^\s*(?:\(([0-9A-Za-z]{1,6}(?:[.\-][0-9A-Za-z]{1,3})?)\)|(\d{1,3}[A-Za-z]?|[A-Za-z]|[IVX]{2,5})\.(?=\s))\s*")
_SECTION_NO = re.compile(r"^(?:Sec\.\s*|§\s*)?\d[0-9A-Za-z.:\-]*\.?\s+(?=\()")


def leading_markers(element: str) -> list[str]:
    """``"(a)(1) Except ..."`` -> ``["a", "1"]``; ``"2. A notice"`` -> ``["2"]``; ``"1161b. (a) ..."`` -> ``["a"]``."""
    out, s = [], _SECTION_NO.sub("", element, count=1)
    while len(out) < 5:
        m = _LEAD.match(s)
        if not m:
            break
        out.append((m.group(1) or m.group(2)).lower())
        s = s[m.end():]
    return out


_ROMAN = re.compile(r"^(?=[ivxlc])m*(?:c[md]|d?c{0,3})(?:x[cl]|l?x{0,3})(?:i[xv]|v?i{0,3})$")


def kind(marker: str) -> str:
    """``num``, ``roman`` or ``alpha``; single ``i``/``v``/``x`` count as ``alpha`` (see ``_same_kind``)."""
    m = marker.lower()
    if m[:1].isdigit():
        return "num"
    if len(m) > 1 and _ROMAN.match(m):
        return "roman"
    return "alpha"


def _same_kind(a: str, b: str) -> bool:
    ka, kb = kind(a), kind(b)
    if ka == kb:
        return True
    amb = {"i", "v", "x"}
    return {ka, kb} == {"alpha", "roman"} and (a.lower() in amb or b.lower() in amb)


def find_subsection(path: tuple[str, ...], elements: list[str]) -> tuple[int, ...]:
    """Elements of the subsection ``path`` (e.g. ``("b", "3")``), found by enumerators; () if not found."""
    marks = [leading_markers(e) for e in elements]
    lo, hi = 0, len(elements)
    for depth, comp in enumerate(path):
        comp = comp.lower()
        start = next((i for i in range(lo, hi) if comp in marks[i]), None)
        if start is None:
            return ()
        end = hi
        for j in range(start + 1, hi):
            if marks[j] and marks[j][0] != comp and _same_kind(marks[j][0], comp):
                end = j
                break
            if depth and marks[j] and any(_same_kind(marks[j][0], p) for p in path[:depth]):
                end = j
                break
        lo, hi = start, end
    return tuple(range(lo, hi))


# --------------------------------------------------------------------------- #
# Citations
# --------------------------------------------------------------------------- #

_STATE_ABBR = {
    "ala", "al", "alaska", "ak", "ariz", "az", "ark", "ar", "cal", "calif", "ca", "colo", "co", "conn",
    "ct", "del", "de", "dc", "fla", "fl", "ga", "haw", "hawaii", "hi", "idaho", "id", "ill", "il",
    "ind", "in", "iowa", "ia", "kan", "kans", "ks", "ky", "la", "me", "md", "mass", "ma", "mich", "mi",
    "minn", "mn", "miss", "ms", "mo", "mont", "mt", "neb", "nebr", "ne", "nev", "nv", "nh", "nj", "nm",
    "ny", "nc", "nd", "ohio", "oh", "okla", "ok", "or", "ore", "pa", "pr", "ri", "sc", "sd", "tenn",
    "tn", "tex", "tx", "utah", "ut", "vt", "va", "wash", "wa", "wis", "wisc", "wi", "wva", "wv", "wyo",
    "wy", "vi", "new", "york", "jersey", "hampshire", "mexico", "north", "south", "west", "rhode",
    "island", "district", "columbia", "carolina", "dakota", "virginia", "massachusetts", "maryland",
    "maine", "vermont", "connecticut", "delaware", "california", "colorado", "texas", "tennessee",
    "oklahoma", "illinois", "michigan", "missouri", "nevada", "nebraska", "montana", "oregon",
    "washington", "wisconsin", "wyoming", "kansas", "indiana", "georgia", "florida", "alabama",
    "arizona", "arkansas", "mississippi", "louisiana", "kentucky", "minnesota", "pennsylvania",
    "puerto", "rico",
}
_GENERIC = {
    "see", "also", "cf", "eg", "code", "codes", "ann", "annot", "annotated", "stat", "stats", "statute",
    "statutes", "st", "rev", "revised", "gen", "general", "laws", "law", "l", "comp", "compiled", "cons", "codified",
    "consol", "consolidated", "tit", "title", "ch", "chap", "chapter", "sec", "section", "art",
    "article", "and", "of", "the", "a", "an", "c", "d", "e", "h", "i", "j", "m", "n", "r", "s", "u", "w",
    "y", "sa", "vsa", "mrsa", "ilcs", "app", "lpra", "cs", "under", "per", "pursuant", "to", "in",
}
_STOP = _STATE_ABBR | _GENERIC

_SIGN = re.compile(r"§+|\bart\.?(?=\s*\d)", re.IGNORECASE)
_SEC = r"\d[0-9A-Za-z]*(?:[.:\-/](?:\d[0-9A-Za-z]*|[A-Za-z](?![A-Za-z]))|,\d{3}(?![\d,]))*"   # Kansas: 58-25,120
_SEC_RE = re.compile(_SEC)
_SUB_RE = re.compile(r"\s?\(\s?([0-9A-Za-z]{1,6}(?:[.\-][0-9A-Za-z]{1,3})?)\s?\)")
_JOIN_RE = re.compile(r"\s*(,|and|or|through|to|-)\s*(?=\(\s?[0-9A-Za-z])")
_IL_RE = re.compile(r"(?:\b(\d{1,3})\s+)?(?:ILCS|Ill\.?\s*Comp\.?\s*Stat\.?(?:\s*Ann\.?)?)\s*(?:§\s*)?(?=\d+/)",
                    re.IGNORECASE)
_NJ_RE = re.compile(r"N\.?\s*J\.?\s*(?:Rev\.?\s*)?Stat(?:utes)?\.?(?:\s*Ann\.?)?\s+(?=\d+[A-Za-z]?:\d)", re.IGNORECASE)
_TITLE_RES = (re.compile(r"\btit(?:le)?\.?\s*(\d+[A-Za-z]?(?:-[A-Za-z])?)\b", re.IGNORECASE),
              re.compile(r"\bch(?:apter)?\.?\s*(\d+[A-Za-z]?)\b", re.IGNORECASE),
              re.compile(r"^\W*(\d+[A-Za-z]?(?:-[A-Za-z])?)\s+(?=[A-Za-z])"))
_BOUNDARY = re.compile(r"(?:\b[a-z]{2,}|\d|\))[.!?]\s+(?=[A-Z0-9(\"“]|$)|[;:]\s")
_CODE_TOKENS = {"tit", "title", "ch", "chap", "chapter", "code", "of", "stat", "stats", "ann", "laws", "law", "and",
                "&", "§"}


def code_window(text: str) -> str:
    """The words naming the code just before a citation's sign (rule 5).

    Cut at the last sentence end or ``;``/``:`` (a full stop after an abbreviation such as ``tit.`` is not a
    sentence end), then keep the trailing run of citation-like tokens: capitalised words, numbers and
    ``tit.``/``ch.``/``code``/``of``.
    """
    cut = 0
    for m in _BOUNDARY.finditer(text):
        p = m.start() + re.search(r"[.!?;:]", m.group(0)).start()
        if text[p] in ";:" or not _is_abbrev(text, p):
            cut = m.end()
    toks = text[cut:].split()
    keep: list[str] = []
    for tok in reversed(toks):
        if re.match(r"^[A-Z0-9(§&,]", tok) or tok.lower().strip(".,") in _CODE_TOKENS:
            keep.append(tok)
        else:
            break
    return " ".join(reversed(keep))


def clean(text: str) -> str:
    """Normalise the section sign (incl. mis-decoded forms), dashes and spaces."""
    for bad in ("Â§", "�", "&sect;"):
        text = text.replace(bad, "§")
    text = text.replace("–", "-").replace("—", "-").replace("‑", "-")
    return re.sub(r"[\s\xa0  ]+", " ", text)


@dataclass(frozen=True)
class Cite:
    section: str                              # normalised section number, e.g. "47-88b"
    title: str = ""                           # title / chapter number, "" if the citation has none
    words: tuple[str, ...] = ()               # code-name words, e.g. ("civil", "procedure")
    subsections: tuple[tuple[str, ...], ...] = ()   # () = the whole section; else paths like ("b", "1")
    raw: str = field(default="", compare=False)

    def __str__(self) -> str:
        code = " ".join(self.words) + (f" t{self.title}" if self.title else "")
        subs = ",".join("".join(f"({c})" for c in p) for p in self.subsections)
        return f"[{code.strip()}] {self.section}{subs}"


def norm_section(sec: str, title: str = "") -> str:
    s = sec.lower().strip(".").replace("–", "-")
    if title and s.startswith(title.lower() + "-"):
        s = s[len(title) + 1:]
    m = re.match(r"0+(\d)", s)
    return s[m.end() - 1:] if m else s


def code_of(window: str) -> tuple[str, tuple[str, ...]]:
    """(title, code words) from the text that names the code, e.g. ``"Okla. Stat. tit. 12"`` -> ("12", ("okla"...))."""
    title = ""
    for rx in _TITLE_RES:
        m = rx.search(window)
        if m:
            title = m.group(1).lower()
            break
    words = tuple(w for w in re.findall(r"[a-z]+", window.lower()) if len(w) > 1 and w not in _STOP)
    return title, words


def _style(c: str) -> str:
    return kind(c)


def _expand(a: str, b: str) -> list[str]:
    """Range ``a``-``b`` of one kind, or just the ends."""
    al, bl = a.lower(), b.lower()
    if al.isdigit() and bl.isdigit() and 0 < int(bl) - int(al) <= 40:
        return [str(i) for i in range(int(al), int(bl) + 1)]
    romans = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv"]
    if al in romans and bl in romans and kind(al) == kind(bl) == "roman" and romans.index(al) < romans.index(bl):
        return romans[romans.index(al): romans.index(bl) + 1]
    if len(al) == len(bl) == 1 and al.isalpha() and bl.isalpha() and al < bl:
        return [chr(c) for c in range(ord(al), ord(bl) + 1)]
    return [al, bl]


def _subsections(text: str, pos: int) -> tuple[list[tuple[str, ...]], int]:
    """Subsection paths starting at ``text[pos:]``: groups, lists and ranges (rule 5)."""
    def group(p: int) -> tuple[list[str], int]:
        comps = []
        while True:
            m = _SUB_RE.match(text, p)
            if not m:
                return comps, p
            comps.append(m.group(1).lower())
            p = m.end()

    first, pos = group(pos)
    if not first:
        return [], pos
    paths = [tuple(first)]
    while True:
        j = _JOIN_RE.match(text, pos)
        if not j:
            break
        nxt, p2 = group(j.end())
        if not nxt:
            break
        base = paths[-1]
        if j.group(1) in ("-", "to", "through") and len(nxt) == 1:
            ends = _expand(base[-1], nxt[0])
            paths[-1:] = [base[:-1] + (e,) for e in ends]
        else:
            lvl = next((i for i in range(len(base) - 1, -1, -1) if _style(base[i]) == _style(nxt[0])), len(base) - 1)
            paths.append(base[:lvl] + tuple(nxt))
        pos = p2
    return paths, pos


def parse_citations(text: str, state: str = "") -> list[Cite]:
    """Every statute citation in ``text`` (a caveat or a gold citation), in order (rule 5)."""
    text = clean(text)
    hits: list[tuple[int, int]] = []           # (start of the sign, start of the section number)
    for m in _SIGN.finditer(text):
        if m.group(0).lower().startswith("art") and state != "Louisiana":
            continue
        hits.append((m.start(), m.end()))
    for rx in (_IL_RE, _NJ_RE):
        for m in rx.finditer(text):
            if not any(a <= m.end() <= b + 2 for a, b in hits):
                hits.append((m.start(), m.end()))
    hits.sort()
    out: list[Cite] = []
    prev_end, prev_code = 0, ("", ())
    for start, after in hits:
        m = _SEC_RE.match(text, after + len(text[after:]) - len(text[after:].lstrip()))
        if not m:
            continue
        gap = text[prev_end:start]
        window = code_window(gap)
        if not out or re.search(r"[A-Za-z]{2,}|\d", re.sub(r"\b(?:and|or|see|See|also)\b", "", gap)):
            title, words = code_of(window)
        else:
            title, words = prev_code
        il = _IL_RE.match(text, start)
        if il and il.group(1):
            title = il.group(1)
        secs = [m]
        pos = m.end()
        subs, pos = _subsections(text, pos)
        allsubs = [subs]
        if text[start:after].startswith("§§"):        # §§ 47a-23, 47a-26
            while True:
                j = re.match(r"\s*(?:,|and|&)\s*", text[pos:])
                if not j:
                    break
                m2 = _SEC_RE.match(text, pos + j.end())
                if not m2:
                    break
                secs.append(m2)
                s2, pos = _subsections(text, m2.end())
                allsubs.append(s2)
        for sm, sb in zip(secs, allsubs):
            out.append(Cite(norm_section(sm.group(0), title), title, words, tuple(sb),
                            raw=text[start:pos].strip()))
        prev_end, prev_code = pos, (title, words)
    return out


def _abbr(a: str, b: str) -> bool:
    """Does one word abbreviate the other (same first letter, letters of the shorter in order)?"""
    if a[0] != b[0]:
        return False
    s, t = (a, b) if len(a) <= len(b) else (b, a)
    it = iter(t)
    return all(ch in it for ch in s)


def code_score(cited: tuple[str, ...], corpus: tuple[str, ...]) -> int:
    return sum(1 if any(_abbr(w, c) for c in cited) else -1 for w in corpus)


# --------------------------------------------------------------------------- #
# Corpus rows
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Row:
    idx: int
    state: str                 # as in questions.json ("New York")
    citation: str
    path: str
    text: str = ""

    @property
    def cite(self) -> Cite:
        return corpus_cite(self.citation, self.state)

    @property
    def parts(self) -> list[str]:
        return re.split(r"(?<! )\|(?! )", self.path)

    @property
    def chapter(self) -> str:
        """Rule 3: the path without the section's own heading."""
        if self.state == "Illinois":
            return self.path
        parts = self.parts
        if len(parts) > 1:
            return "|".join(parts[:-1])
        sec = _raw_section(self.citation)
        k = self.path.lower().rfind(f" {sec.lower()} - ") if sec else -1
        return self.path[:k] if k > 0 else self.path

    @property
    def heading(self) -> str:
        if self.state == "Illinois":
            return ""
        parts = self.parts
        if len(parts) > 1:
            return parts[-1].strip()
        return self.path[len(self.chapter):].strip()

    @property
    def title(self) -> str:
        cit = re.sub(r"\s*\((?:19|20)\d\d\)\s*$", "", self.citation).strip()
        return f"{cit}: {self.heading}" if self.heading else cit


_YEAR = re.compile(r"\((?:19|20)\d\d\)|\(Formerly[^)]*\)", re.IGNORECASE)


def _raw_section(citation: str) -> str:
    c = _YEAR.sub("", clean(citation))
    m = re.search(r"(?:§+|\bart\.?|ILCS)\s*(" + _SEC + ")", c, re.IGNORECASE)
    return m.group(1).rstrip(".") if m else ""


@lru_cache(maxsize=65536)
def corpus_cite(citation: str, state: str) -> Cite:
    """The corpus's own citation of a row (``"12 OK Stat § 12-1148.1 (2021)"``) as a ``Cite``."""
    c = _YEAR.sub("", clean(citation)).strip()
    if state == "Illinois":
        m = re.match(r"(\d+)\s+ILCS\s+(\d+/[0-9A-Za-z.\-]+)", c)
        return Cite(norm_section(m.group(2)), m.group(1), ()) if m else Cite("")
    m = re.search(r"§+|\bart\.?(?=\s*\d)", c, re.IGNORECASE)
    if not m:
        return Cite("")
    title, words = code_of(c[:m.start()])
    s = _SEC_RE.match(c, m.end() + len(c[m.end():]) - len(c[m.end():].lstrip()))
    if not s:
        return Cite("", title, words)
    subs, _ = _subsections(c, s.end())
    return Cite(norm_section(s.group(0), title), title, words, tuple(subs))


def _key(cite: Cite) -> str:
    return cite.section + ("".join(f"({c})" for c in cite.subsections[0]) if cite.subsections else "")


def _state_name(corpus_state: str) -> str:
    return " ".join(w if w == "of" else w.capitalize() for w in corpus_state.split())


def _rows(tsv: Path):
    csv.field_size_limit(1 << 30)
    with tsv.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
        if header != ["citation", "path", "state", "text", "idx"]:
            raise ValueError(f"{tsv}: unexpected columns {header}")
        yield from reader


# --------------------------------------------------------------------------- #
# Questions
# --------------------------------------------------------------------------- #


def read_questions() -> list[dict]:
    with zipfile.ZipFile(HERE / "questions.json.zip") as z:
        name = next(n for n in z.namelist() if n.endswith("questions.json") and "__MACOSX" not in n)
        return json.loads(z.read(name).decode("utf-8"))


def caveat_text(q: dict) -> str:
    return " ".join(c.strip() for c in q.get("caveats") or [] if c and c.strip())


@dataclass
class _Plan:
    """What pass 1 decides: the rows each citation could mean."""

    cand: dict = field(default_factory=dict)           # (state, key) -> [Row] (no text)
    given: dict = field(default_factory=dict)          # statute_idx -> Row (no text)


def _needed_keys(questions: list[dict]) -> tuple[set, set[int]]:
    keys, given = set(), set()
    for q in questions:
        st_ = q["state"]
        for s in q["statutes"]:
            given.add(s["statute_idx"])
            for c in parse_citations(s["citation"], st_):
                keys.update({(st_, c.section), (st_, _key(c))})
        for c in parse_citations(caveat_text(q), st_):
            keys.update({(st_, c.section), (st_, _key(c))})
    return keys, given


def _scan(questions: list[dict], tsv: Path) -> tuple[dict, dict[int, Row]]:
    """Pass 1: rows whose section number some citation names, and the rows ``statute_idx`` names."""
    keys, given = _needed_keys(questions)
    states = {k[0] for k in keys}
    cand: dict = defaultdict(list)
    named: dict[int, Row] = {}
    for citation, path, state, _text, idx in _rows(tsv):
        st_ = _state_name(state)
        i = int(idx)
        if i in given:
            named[i] = Row(i, st_, citation, path)
        if st_ not in states:
            continue
        c = corpus_cite(citation, st_)
        if not c.section:
            continue
        for k in {c.section, _key(c)}:
            if (st_, k) in keys:
                cand[(st_, k)].append(Row(i, st_, citation, path))
    return dict(cand), named


def _read(tsv: Path, chapters: set[tuple[str, str]], extra: set[int]) -> dict[int, Row]:
    """Pass 2: full rows of every section in ``chapters`` and of the rows ``extra``."""
    states = {s for s, _ in chapters}
    out = {}
    for citation, path, state, text, idx in _rows(tsv):
        i = int(idx)
        st_ = _state_name(state)
        if st_ not in states and i not in extra:
            continue
        r = Row(i, st_, citation, path, text)
        if i in extra or (st_, r.chapter) in chapters:
            out[i] = r
    return out


def resolve(cite: Cite, cands: list[Row], prefer: set[int] = frozenset()) -> tuple[Row | None, str]:
    """Rule 5: the row a citation means among rows with its section number, and a status."""
    if not cands:
        return None, "section not in corpus"
    rows = cands
    if cite.title:
        rows = [r for r in rows if not r.cite.title or r.cite.title == cite.title]
        if not rows:
            return None, "title not in corpus"
    pref = [r for r in rows if r.idx in prefer]
    if pref:
        rows = pref
    scored = [(code_score(cite.words, r.cite.words), r) for r in rows]
    best = max(s for s, _ in scored)
    top = [r for s, r in scored if s == best]
    names = {(r.cite.title, r.cite.words, r.cite.section) for r in top}
    if len(names) > 1:
        return None, "ambiguous code"
    return min(top, key=lambda r: r.idx), "ok"


def _candidates(plan_cand: dict, state: str, cite: Cite) -> list[Row]:
    rows = plan_cand.get((state, _key(cite))) or plan_cand.get((state, cite.section)) or []
    return sorted({r.idx: r for r in rows}.values(), key=lambda r: r.idx)


# --------------------------------------------------------------------------- #
# Building the collection
# --------------------------------------------------------------------------- #


@dataclass
class _Gold:
    citation: str
    idx: int | None = None          # the row the excerpt was located in
    elements: tuple[int, ...] = ()
    share: float = 0.0
    relinked: bool = False
    cite: Cite | None = None
    how: str = ""                   # exact | pieces | aligned


def _locate_gold(s: dict, state: str, named: dict, cand: dict, text_of) -> _Gold:
    """Rule 4: the named row first, then same-number rows; verbatim matches anywhere before alignment."""
    cites = parse_citations(s["citation"], state)
    g = _Gold(s["citation"], cite=cites[0] if cites else None)
    order = []
    if s["statute_idx"] in named:
        order.append(named[s["statute_idx"]])
    if g.cite:
        rows = _candidates(cand, state, g.cite)
        rows = sorted(rows, key=lambda r: (-code_score(g.cite.words, r.cite.words), r.idx))
        order += [r for r in rows if r.idx != s["statute_idx"]]
    order = [(r, els) for r in order if (els := text_of(r.idx)) is not None]
    for verbatim in (True, False):
        for r, els in order:
            if verbatim:
                found, share = _locate_text(s["excerpt"], els)
                how = "exact" if share == 1.0 else "pieces"
            else:
                found, share, how = locate(s["excerpt"], els)
            g.share = max(g.share, share)
            if found:
                g.idx, g.elements, g.relinked, g.how = r.idx, found, r.idx != s["statute_idx"], how
                return g
    return g


def _caveat_elements(cite: Cite, row: Row, els: list[str], golds: list[_Gold]) -> tuple[set[int], str]:
    """Rule 6: elements of ``row`` that a caveat citation names, and how they were found."""
    here = [g for g in golds if g.idx == row.idx]
    if not cite.subsections:
        if here:
            return {e for g in here for e in g.elements}, "section: gold in section"
        if len(els) == 1:
            return {0}, "section: single element"
        return set(), "section only, several elements, no gold"
    out, how = set(), []
    for path in cite.subsections:
        gp = [(g, tuple(c.lower() for c in g.cite.subsections[0]) if g.cite and g.cite.subsections else ())
              for g in here]
        exact = [g for g, p in gp if p and p == path]
        deeper = [g for g, p in gp if p and len(p) > len(path) and p[:len(path)] == path]
        shallow = [g for g, p in gp if p and len(p) < len(path) and path[:len(p)] == p]
        if exact:
            out |= {e for g in exact for e in g.elements}
            how.append("gold same subsection")
        elif deeper:
            out |= {e for g in deeper for e in g.elements}
            how.append("gold deeper subsection")
        elif found := find_subsection(path, els):
            out |= set(found)
            how.append("enumerator search")
        elif shallow:
            out |= {e for g in shallow for e in g.elements}
            how.append("gold shallower subsection")
        else:
            how.append("subsection not found")
    return out, "; ".join(sorted(set(how)))


def split_gold(gold: list, condition: list) -> tuple[list, list]:
    """Rule 7: (answer, condition). Answer = gold not caveat-matched; all gold if every gold element is."""
    cset = set(condition)
    answer = [e for e in gold if e not in cset] or list(gold)
    return answer, list(condition)


def _cache_key() -> str:
    h = hashlib.sha256()
    for f in (Path(__file__), Path(cqa.__file__)):
        h.update(f.read_bytes())
    for name in ("questions.json.zip", "statutes.tsv"):
        p = HERE / name
        h.update(f"{name}:{p.stat().st_size}:{p.stat().st_mtime_ns}".encode())
    return h.hexdigest()


@lru_cache(maxsize=1)
def load() -> Collection:
    """The collection (built from the two data files; cached on disk under the inputs' and code's hash)."""
    tsv = HERE / "statutes.tsv"
    if not tsv.exists() or not (HERE / "questions.json.zip").exists():
        raise FileNotFoundError(f"{HERE}: run `python -m study.domains.housingqa` to fetch the data")
    cache = HERE / "collection.pkl"
    key = _cache_key()
    if cache.exists():
        with cache.open("rb") as fh:
            stored = pickle.load(fh)
        if stored.get("key") == key:
            return stored["collection"]
    col = build(read_questions(), tsv)
    with cache.open("wb") as fh:
        pickle.dump({"key": key, "collection": col}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return col


def build(questions: list[dict], tsv: Path) -> Collection:
    counts: Counter = Counter()
    kept_states = [q for q in questions if q["state"] not in EXCLUDED_STATES]
    counts["questions_in_file"] = len(questions)
    counts["excluded_state"] = len(questions) - len(kept_states)
    questions = [q for q in kept_states if q["statutes"]]
    counts["excluded_no_gold_statute"] = len(kept_states) - len(questions)

    cand, named = _scan(questions, tsv)
    chapters = {(r.state, r.chapter) for rows in cand.values() for r in rows}
    chapters |= {(r.state, r.chapter) for r in named.values()}
    rows = _read(tsv, chapters, set(named))
    elements: dict[int, list[str]] = {}

    def text_of(i: int) -> list[str] | None:
        if i not in rows:
            return None
        if i not in elements:
            elements[i] = segment(rows[i].text)
        return elements[i]

    # gold, then caveats, per question
    staged = []
    reasons: Counter = Counter()
    cite_status: Counter = Counter()
    how_count: Counter = Counter()
    gold_status: Counter = Counter()
    excluded: list[dict] = []
    for q in questions:
        st_ = q["state"]
        golds = [_locate_gold(s, st_, named, cand, text_of) for s in q["statutes"]]
        for g in golds:
            gold_status["not located" if g.idx is None else
                        f"located ({g.how}){', relinked' if g.relinked else ''}"] += 1
        golds_ok = [g for g in golds if g.idx is not None]
        if not golds_ok:
            reasons["no gold excerpt located"] += 1
            continue
        cav = caveat_text(q)
        cites = parse_citations(cav, st_) if cav else []
        cav_hits: list[tuple[int, int]] = []
        status = []
        for c in cites:
            row, why = resolve(c, [r for r in _candidates(cand, st_, c) if r.idx in rows],
                               prefer={g.idx for g in golds_ok})
            if row is None:
                status.append((str(c), why, None, ()))
                cite_status[why] += 1
                continue
            els, how = _caveat_elements(c, row, text_of(row.idx), golds_ok)
            how_count[how] += 1
            status.append((str(c), how if els else f"unmatched: {how}", row.idx, tuple(sorted(els))))
            cite_status["matched" if els else how] += 1
            cav_hits += [(row.idx, e) for e in sorted(els)]
        if cav and not cav_hits:
            reasons["caveat: no citation parsed" if not cites else "caveat: no citation matched"] += 1
            why = "no statute citation in caveat" if not cites else " | ".join(sorted({s[1] for s in status}))
            excluded.append({"idx": q["idx"], "state": st_, "caveat": cav, "why": why,
                             "citations": [s[0] for s in status]})
            staged.append((q, golds_ok, None, status))
            continue
        staged.append((q, golds_ok, cav_hits, status))

    # documents: every section of every chapter holding a kept gold or caveat-cited section
    keep_rows = set()
    for q, golds, hits, _ in staged:
        if hits is None:
            continue
        keep_rows |= {g.idx for g in golds} | {i for i, _ in hits}
    keep_ch = {(rows[i].state, rows[i].chapter) for i in keep_rows}
    doc_rows = sorted((r for r in rows.values() if (r.state, r.chapter) in keep_ch),
                      key=lambda r: (r.state, r.idx))
    docs, doc_of = [], {}
    for r in doc_rows:
        els = text_of(r.idx) or [r.citation]
        doc_of[r.idx] = len(docs)
        docs.append(cqa.Doc(len(docs), r.citation, r.title, tuple(f"<p>{e}</p>" for e in els)))
    scope: dict[str, list[int]] = defaultdict(list)
    for r in doc_rows:
        scope[r.state].append(doc_of[r.idx])

    out = []
    for q, golds, hits, status in staged:
        if hits is None:
            continue
        gold_el = list(dict.fromkeys((doc_of[g.idx], e) for g in golds for e in g.elements))
        answer, cond = split_gold(gold_el, list(dict.fromkeys((doc_of[i], e) for i, e in hits)))
        cset = set(cond)
        meta = {"state": q["state"], "idx": q["idx"], "answer": q["answer"],
                "question_group": q["question_group"], "caveat": caveat_text(q),
                "citations": [{"cite": s, "status": how, "row": row, "elements": list(els)}
                              for s, how, row, els in status],
                "gold": [{"citation": g.citation, "row": g.idx, "relinked": g.relinked,
                          "located_by": g.how, "share_found": round(g.share, 3), "doc": doc_of[g.idx],
                          "elements": list(g.elements)} for g in golds],
                "all_gold_cited": bool(cond) and not [e for e in gold_el if e not in cset]}
        out.append(DQuestion(f"hq{q['idx']}", q["question"], tuple(answer), tuple(cond),
                             scope=tuple(scope[q["state"]]), meta=meta))
    counts["excluded_no_gold_located"] = reasons["no gold excerpt located"]
    counts["excluded_caveat_unmatched"] = reasons["caveat: no citation parsed"] + reasons["caveat: no citation matched"]
    counts["kept"] = len(out)
    n_cav = sum(1 for q, *_ in staged if caveat_text(q))
    notes = {
        "source": f"huggingface reglab/housing_qa@{_REV} (CC-BY-SA-4.0)",
        "rules": "see the module docstring of study.domains.housingqa (rules 1-7)",
        "counts": dict(counts),
        "caveat_questions_with_located_gold": n_cav,
        "caveat_questions_matched": n_cav - counts["excluded_caveat_unmatched"],
        "caveat_unmatched_reasons": {k: v for k, v in reasons.items() if k.startswith("caveat")},
        "caveat_unmatched_why": dict(Counter(e["why"] for e in excluded).most_common()),
        "caveat_unmatched_questions": excluded,
        "caveat_citation_status": dict(cite_status),
        "caveat_citation_how": dict(how_count),
        "gold_entries": dict(gold_status),
        "excluded_states": EXCLUDED_STATES,
        "chapter_level": "path minus the section heading (Illinois: full path; New York: cut before the section number)",
    }
    return Collection("housingqa", "U.S. state housing statutes", tuple(docs), tuple(out), notes=notes)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def state_sizes(col: Collection) -> dict[str, dict[str, int]]:
    by: dict[str, dict[str, int]] = {}
    for q in col.questions:
        s = q.meta["state"]
        if s not in by:
            by[s] = {"docs": len(q.scope), "elements": sum(len(col.docs[d].elements) for d in q.scope)}
    return by


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(fetch(), indent=1))
    col = load()
    print(json.dumps(col.check(), indent=1))
    print(json.dumps({k: v for k, v in col.notes.items() if k != "caveat_unmatched_questions"}, indent=1))
    sizes = state_sizes(col)
    for k in ("docs", "elements"):
        v = sorted(x[k] for x in sizes.values())
        print(f"per state {k}: min {v[0]}  median {st.median(v)}  max {v[-1]}  ({len(v)} states)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
