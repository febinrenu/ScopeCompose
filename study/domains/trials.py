"""Clinical-trial eligibility: TrialGPT's criterion-level physician annotations on the SIGIR 2016 cohort.

    python -m study.domains.trials            # print the collection's check() counts and notes
    python -m study.domains.trials --fetch    # download (streaming) and print SHA-256 per file

Sources (all public; pinned to immutable revisions in ``SOURCES``)
------------------------------------------------------------------
* ``criterion_annotations.parquet`` -- Hugging Face ``ncbi/TrialGPT-Criterion-Annotations`` (Jin et
  al. 2024, Nature Communications 15:9074; public domain). 1,015 patient-criterion rows: 53 patients,
  103 trials, 105 (patient, trial) pairs; 356 inclusion and 659 exclusion criteria; each labelled by
  physicians (``expert_eligibility``) as included / not included / excluded / not excluded / not
  enough information / not applicable. Every patient is a SIGIR 2016 topic (``sigir-2014*``,
  ``sigir-2015*``: Koopman & Zuccon 2016, built on TREC CDS 2014/15 topics).
* ``sigir_corpus.jsonl``, ``sigir_queries.jsonl``, ``sigir_qrels.tsv`` -- the SIGIR cohort as TrialGPT
  redistributes it (GitHub ``ncbi-nlp/TrialGPT``, ``dataset/sigir``): 3,621 parsed ClinicalTrials.gov
  records (``metadata``: brief_title, diseases_list, drugs_list, brief_summary, inclusion_criteria,
  exclusion_criteria), 58 patient topics, and 3,835 graded judgments (0 would not refer, 1 would
  consider, 2 highly likely to refer) over 3,593 trials.
* Not used, and why. TrialGPT's FTP (``ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/``) holds exactly three
  files: ``trial_info.json`` (1.1 GB; the same parsed-record format for all of ClinicalTrials.gov),
  ``trec_2021_corpus.jsonl`` and ``trec_2022_corpus.jsonl`` (the TREC CT 2021/2022 corpora). None of
  the annotated patients is a TREC CT 2021/2022 topic, so the TREC qrels/corpora are not the
  relevance judgments for these pairs; and every trial needed here is in ``sigir_corpus.jsonl``.
  ``dataset/sigir/retrieved_trials.json`` (the per-patient trial records TrialGPT-Matching was run
  on) was checked once: its 2,991 trial records are byte-identical to the corresponding
  ``sigir_corpus.jsonl`` metadata, so the corpus file is the record the annotations were made on.

Documents
---------
One ``cqa.Doc`` per trial, ``title`` = brief title, ``url`` = the ClinicalTrials.gov page. Elements,
in the order TrialGPT's ``print_trial`` presents a trial to its matcher (and so to the annotators):

    <p>Title: {brief_title}</p>
    <p>Target diseases: {', '.join(diseases_list)}</p>       (only if the list is non-empty)
    <p>Interventions: {', '.join(drugs_list)}</p>            (only if the list is non-empty)
    <p>Summary: {brief_summary}</p>                          (only if non-empty)
    <h2>Inclusion criteria</h2>  then one <li> per inclusion criterion   (only if there are any)
    <h2>Exclusion criteria</h2>  then one <li> per exclusion criterion   (only if there are any)

Criterion splitting (``split_criteria``) follows TrialGPT-Matching's ``parse_criteria``
(``trialgpt_matching/TrialGPT.py``): split the field on blank lines (``"\\n\\n"``), strip, drop
blocks shorter than 5 characters. TrialGPT also drops every block that contains the phrase
"inclusion criteria" or "exclusion criteria" (meant to drop section headers). **Deviation:** here
such a block is dropped only if it has at most ``HEADER_MAX_WORDS`` (8) words (a header such as
"inclusion criteria:", "Key exclusion criteria:", "Phase II inclusion criteria:"); a longer block is
a criterion that merely mentions the phrase ("Individuals who do not meet the inclusion criteria
for being a case or control ...") and is kept. Reason: TrialGPT's rule silently deletes such
criteria -- of the 3,732 blocks in the SIGIR corpus that contain the phrase, 136 are longer than 8
words and are kept here (124 of them in this collection) -- and one annotated criterion
(NCT02105714) is such a block, so the annotators saw it and it must be an element. Elements are
verbatim (stripped) text; the summary is one ``<p>`` element (ClinicalTrials.gov's ``~`` paragraph
marker is left in place, since ``~`` also occurs as "approximately").

Matching annotated criteria to elements (``match_criterion``)
-------------------------------------------------------------
The annotators' ``criterion_text`` is not always TrialGPT's block: they split some blocks into
several criteria, merged a heading with its sub-items, dropped trailing punctuation and corrected a
few typos. Each annotated criterion is matched against the criteria of its own section by the first
tier that succeeds, and every tier's count is recorded in ``notes["match_tiers"]``:

1. ``exact``        -- identical to one element. If the text occurs more than once in the section
                       (only NCT00880347, which repeats its lists per subgroup: 8 rows), the first
                       occurrence, counted as ``exact_duplicate``; every occurrence is kept in
                       ``meta["duplicate_occurrences"]`` so a measurement can choose its own policy;
2. ``whitespace``   -- identical after collapsing whitespace;
3. ``case_punct``   -- identical after normalising: collapse whitespace, lower-case, strip a leading
                       bullet (``-``, ``•``, ``*``), trailing `` .;:,`` and a trailing "and"/"or";
4. ``contained``    -- (normalised) substring of exactly one element: the annotators split one
                       block into several criteria (e.g. NCT00163709's single exclusion sentence
                       became four); all of them map to that block;
5. ``span``         -- the annotated text contains a consecutive run of (normalised) elements
                       covering >= ``SPAN_MIN_COVER`` of its characters (the annotators merged a
                       heading with its sub-items); maps to every element of the run; every case and
                       its coverage is listed in ``notes["span_matches"]`` (all >= 0.97);
6. ``near``         -- ``difflib`` similarity >= ``NEAR_MIN_RATIO`` to exactly one best element
                       (typo corrections by the annotators); all three cases are listed in
                       ``notes["near_matches"]``: "lactifying"/"lactating" (0.99), "Finnish of
                       Swedish"/"Finnish or Swedish" (0.98), "age18"/"age 18" (0.97).
7. ``other_section`` -- found only in the trial's other section. One row: sigir-20149/NCT02615912,
                       an exclusion criterion duplicated as an "inclusion" row labelled "included"
                       whose explanation says the patient does *not* meet it. It is an annotation
                       error and the row is **ignored** (no element, not read by the pair rule); the
                       pair is ineligible through its correctly typed "excluded" row either way.

Rows whose ``criterion_text`` is empty/"None"/"none" (the trial has no criteria of that type; two
rows, both "not excluded") map to no element (``no_criterion``). Anything still unmatched would be
``unmatched`` and listed in notes (none are). No fuzzy matching is used beyond tier 6.

Result on the pinned data: of 1,013 rows with a criterion text, 900 (88.8%) match an element
exactly (892 uniquely + 8 duplicates), none more by whitespace alone, and 1,012 (99.9%) are mapped
(48 case_punct, 45 contained, 16 span, 3 near); the one remaining row is the ignored annotation error.

Questions (``pair_rule``)
-------------------------
One candidate ``DQuestion`` per annotated (patient, trial) pair; ``scenario`` = ``query`` = the
patient note (TREC CT/SIGIR use the note as the query). The note is the SIGIR topic text from
``sigir_queries.jsonl``, verbatim. ``load`` checks it against the annotation's ``note`` after
removing TrialGPT's sentence numbers ("0. ", "1. ", ...) and TrialGPT's appended sentence "The
patient will provide informed consent, and will comply with the trial protocol without any
practical issues." (not part of the patient's record): the two agree up to whitespace for all 52
patients that have a topic (2 differ only by a double space). sigir-201426 is annotated but is in
neither ``sigir_queries.jsonl`` nor the qrels (TrialGPT's SIGIR set has 58 topics without it); its
note is the cleaned annotation note, and its two annotated trials (NCT00373048, NCT00497471) have
no relevance grade (``meta["qrel"]`` is None; both pairs are dropped by the rule below anyway).

Using the physicians' ``expert_eligibility`` labels (never GPT-4's):

* a pair with any criterion labelled ``excluded`` or ``not included`` is dropped (the patient is
  ineligible, so conditions are moot): ``notes["dropped_ineligible"]``;
* else a pair with no ``included`` criterion is dropped (no answer evidence):
  ``notes["dropped_no_included"]``;
* answer elements = elements of criteria labelled ``included`` (inclusion criteria the note shows
  are met);
* condition elements = elements of criteria labelled ``not enough information`` (requirements the
  note leaves open -- ConditionalQA's definition of a condition), from either section;
* ``not excluded`` and ``not applicable`` criteria are neither.

The pair rule reads every annotated label, matched to an element or not. An element can carry
labels from several annotated criteria (tier 4); if it carries both ``included`` and ``not enough
information`` it is both an answer and a condition element (``DQuestion.condition_only`` excludes
it); such cases are counted in ``notes["answer_and_condition_elements"]``.

Annotation coverage and the unconditional stratum
-------------------------------------------------
TrialGPT's physicians labelled every criterion that TrialGPT-Matching listed for the pair, not a
sample: 98 of the 105 pairs have every criterion element of the trial covered by an annotated
criterion (mean coverage 0.988, ``notes["coverage"]``). The uncovered elements of the other seven
are mostly headings or fragments of TrialGPT's blank-line split ("Additional", "The subject:",
"(If any of the following apply, the subject MUST NOT enter the study):"); the exception is
NCT00880347 (sigir-201520, coverage 0.255), whose eligibility text repeats near-identical lists for
several subgroups, of which only one set was annotated. A pair with no ``not enough information``
label is unconditional only if no unannotated criterion could be one the note leaves open, so a pair
is kept as **unconditional** only if every criterion element of its trial is covered; otherwise it
is dropped (``notes["dropped_unconditional_incomplete"]``; 0 on the pinned data: all 10
unconditional pairs are fully covered). Conditional pairs are kept whatever their coverage; their
condition sets are then lower bounds (``meta["coverage"]``; 4 of 46 below 1).

Result on the pinned data: 105 pairs -> 26 dropped as ineligible, 23 dropped for no "included"
criterion, 56 kept: 46 conditional (all with at least one condition-only element), 10
unconditional. Two elements are both answer and condition (a block holding an "included" and a
"not enough information" sub-criterion, tier 4).

Retrieval scope
---------------
The documents are every trial judged (any grade) in the SIGIR qrels for any annotated patient and
present in ``sigir_corpus.jsonl``, plus the annotated trials (all present in the corpus), ordered by
NCT id: 3,408 judged trials, 5 absent from TrialGPT's corpus (NCT00565435, NCT01371591,
NCT01707485, NCT02084667, NCT02258243), plus sigir-201426's 2 unjudged annotated trials = 3,405
documents (61,979 elements). ``scope = ()`` -- the whole collection -- for every question: the study's
ConditionalQA measurements are open retrieval over the whole collection, and the judged pool is
itself a pool of topically close trials from many systems, so it is a hard distractor set. The
patient's own judged trials (the SIGIR/TREC CT re-ranking setting) are recorded as document indices
in ``meta["judged_docs"]`` for a re-ranking sensitivity analysis.

Nothing in this module calls a model; ``load`` is deterministic and cached.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from study import cqa
from study.domains import DATA_ROOT, Collection, DQuestion

ROOT = DATA_ROOT / "trials"

_HF = ("https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations/resolve/"
       "1cfcafde94a1560a33b4addc1638664fe28fc059")
_GH = "https://raw.githubusercontent.com/ncbi-nlp/TrialGPT/1b3242cd50c153a9c324661d4a0bd94fc68a4226"

#: local file name -> url (pinned revisions: HF dataset commit, TrialGPT GitHub commit)
SOURCES: dict[str, str] = {
    "criterion_annotations.parquet": f"{_HF}/data/train-00000-of-00001.parquet",
    "criterion_annotations_README.md": f"{_HF}/README.md",
    "criterion_annotations_LICENSE.txt": f"{_HF}/LICENSE",
    "sigir_corpus.jsonl": f"{_GH}/dataset/sigir/corpus.jsonl",
    "sigir_queries.jsonl": f"{_GH}/dataset/sigir/queries.jsonl",
    "sigir_qrels.tsv": f"{_GH}/dataset/sigir/qrels/test.tsv",
    "TrialGPT_LICENSE.txt": f"{_GH}/LICENSE",
}

HEADER_MAX_WORDS = 8
SPAN_MIN_COVER = 0.5
NEAR_MIN_RATIO = 0.9
CONSENT_SENTENCE = ("The patient will provide informed consent, and will comply with the trial protocol "
                    "without any practical issues.")

INCLUDED, NOT_INCLUDED = "included", "not included"
EXCLUDED, NOT_EXCLUDED = "excluded", "not excluded"
NEI, NOT_APPLICABLE = "not enough information", "not applicable"
LABELS = (INCLUDED, NOT_INCLUDED, EXCLUDED, NOT_EXCLUDED, NEI, NOT_APPLICABLE)
SECTIONS = ("inclusion", "exclusion")

_HEADER_PHRASE = re.compile(r"inclusion criteria|exclusion criteria", re.IGNORECASE)
_SENT_NO = re.compile(r"^\d+\.\s")


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(*, force: bool = False) -> dict[str, str]:
    """Stream every file in ``SOURCES`` into ``DATA_ROOT/"trials"``; return {file: SHA-256}."""
    ROOT.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, url in SOURCES.items():
        dest = ROOT / name
        if force or not dest.exists():
            tmp = dest.with_suffix(dest.suffix + ".part")
            req = urllib.request.Request(url, headers={"User-Agent": "research-data-fetch"})
            with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:  # noqa: S310
                for block in iter(lambda: resp.read(1 << 20), b""):
                    fh.write(block)
            tmp.replace(dest)
        out[name] = _sha256(dest)
    return out


# --------------------------------------------------------------------------- #
# Criterion splitting and matching
# --------------------------------------------------------------------------- #


def is_header_block(block: str) -> bool:
    """A block naming a criteria section (TrialGPT drops any block with the phrase; see docstring)."""
    return bool(_HEADER_PHRASE.search(block)) and len(block.split()) <= HEADER_MAX_WORDS


def split_criteria(field: str) -> list[str]:
    """TrialGPT's ``parse_criteria`` split, with the header-rule deviation documented above."""
    out = []
    for block in (field or "").split("\n\n"):
        block = block.strip()
        if len(block) < 5 or is_header_block(block):
            continue
        out.append(block)
    return out


def _ws(s: str) -> str:
    return " ".join(s.split())


_TRAILING = re.compile(r"(?:[\s.;:,]+|\s+(?:and|or))+$")
_LEADING = re.compile(r"^[-•*]\s*")


def _norm(s: str) -> str:
    """Collapse whitespace, lower-case, strip a leading bullet (``-``, ``•``, ``*``), trailing
    `` .;:,`` and a trailing "and"/"or"."""
    return _TRAILING.sub("", _LEADING.sub("", _ws(s).lower()))


def _match_section(text: str, crit: list[str]) -> tuple[str, list[int], float | None]:
    """Tiers 1-6 against one section's criteria; ``("", [], None)`` if none succeeds."""
    hits = [i for i, c in enumerate(crit) if c == text]
    if hits:
        return ("exact" if len(hits) == 1 else "exact_duplicate"), hits[:1], None
    w = _ws(text)
    hits = [i for i, c in enumerate(crit) if _ws(c) == w]
    if hits:
        return "whitespace", hits[:1], None
    n = _norm(text)
    if not n:
        return "", [], None
    normed = [_norm(c) for c in crit]
    hits = [i for i, c in enumerate(normed) if c == n]
    if hits:
        return "case_punct", hits[:1], None
    hits = [i for i, c in enumerate(normed) if n in c]
    if len(hits) == 1:
        return "contained", hits, None
    inside = [i for i, c in enumerate(normed) if c and c in n]
    if inside:
        runs, run = [], [inside[0]]
        for i in inside[1:]:
            if i == run[-1] + 1:
                run.append(i)
            else:
                runs.append(run)
                run = [i]
        runs.append(run)
        best = max(runs, key=lambda r: (sum(len(normed[i]) for i in r), -r[0]))
        cover = sum(len(normed[i]) for i in best) / len(n)
        if cover >= SPAN_MIN_COVER:
            return "span", best, round(cover, 3)
    ratios = [difflib.SequenceMatcher(None, n, c, autojunk=False).ratio() for c in normed]
    if ratios:
        top = max(ratios)
        best = [i for i, r in enumerate(ratios) if r == top]
        if top >= NEAR_MIN_RATIO and len(best) == 1:
            return "near", best, round(top, 3)
    return "", [], None


def match_criterion(text: str | None, own: list[str], other: list[str]) -> tuple[str, str, list[int], float | None]:
    """Map an annotated criterion to criterion indices: ``(tier, section, indices, score)``.

    ``section`` is ``"own"`` or ``"other"``; indices are positions in that section's criteria.
    """
    if text is None or text.strip().lower() in ("", "none"):
        return "no_criterion", "own", [], None
    tier, idx, score = _match_section(text, own)
    if tier:
        return tier, "own", idx, score
    tier, idx, score = _match_section(text, other)
    if tier:
        return "other_section", "other", idx, score
    return "unmatched", "own", [], None


# --------------------------------------------------------------------------- #
# Label rule
# --------------------------------------------------------------------------- #


def pair_rule(labels) -> str:
    """Classify a (patient, trial) pair from its criterion labels.

    ``"ineligible"`` (any excluded / not included), ``"no_included"`` (no included criterion),
    else ``"conditional"`` (any not enough information) or ``"unconditional"``.
    """
    labels = list(labels)
    unknown = set(labels) - set(LABELS)
    if unknown:
        raise ValueError(f"unknown eligibility labels: {sorted(unknown)}")
    if EXCLUDED in labels or NOT_INCLUDED in labels:
        return "ineligible"
    if INCLUDED not in labels:
        return "no_included"
    return "conditional" if NEI in labels else "unconditional"


def clean_note(numbered: str) -> str:
    """The annotation's sentence-numbered note -> the patient note (see docstring)."""
    sents = [_SENT_NO.sub("", s, count=1).strip() for s in numbered.split("\n") if s.strip()]
    if sents and sents[-1] == CONSENT_SENTENCE:
        sents = sents[:-1]
    return " ".join(sents)


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #


def trial_elements(meta: dict) -> tuple[list[str], dict[str, list[int]]]:
    """Elements of one trial and, per section, the element index of each criterion."""
    el = [f"<p>Title: {meta['brief_title'].strip()}</p>"]
    if meta.get("diseases_list"):
        el.append(f"<p>Target diseases: {', '.join(meta['diseases_list'])}</p>")
    if meta.get("drugs_list"):
        el.append(f"<p>Interventions: {', '.join(meta['drugs_list'])}</p>")
    if (meta.get("brief_summary") or "").strip():
        el.append(f"<p>Summary: {meta['brief_summary'].strip()}</p>")
    where: dict[str, list[int]] = {}
    for sec in SECTIONS:
        crit = split_criteria(meta.get(f"{sec}_criteria", ""))
        where[sec] = []
        if crit:
            el.append(f"<h2>{sec.capitalize()} criteria</h2>")
            for c in crit:
                where[sec].append(len(el))
                el.append(f"<li>{c}</li>")
    return el, where


def _read_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open(encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            if line.strip():
                q, c, s = line.rstrip("\n").split("\t")
                qrels[q][c] = int(s)
    return qrels


def _stream_corpus(path: Path, wanted: set[str]) -> dict[str, dict]:
    """Stream the corpus, keeping only the metadata of ``wanted`` trials."""
    keep = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            e = json.loads(line)
            if e["_id"] in wanted:
                keep[e["_id"]] = e["metadata"]
    return keep


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def load() -> Collection:
    missing = [n for n in ("criterion_annotations.parquet", "sigir_corpus.jsonl", "sigir_qrels.tsv",
                           "sigir_queries.jsonl") if not (ROOT / n).exists()]
    if missing:
        raise FileNotFoundError(f"run study.domains.trials.fetch() first; missing {missing} in {ROOT}")
    rows = sorted(_read_rows(ROOT / "criterion_annotations.parquet"), key=lambda r: int(r["annotation_id"]))
    qrels = _read_qrels(ROOT / "sigir_qrels.tsv")
    with (ROOT / "sigir_queries.jsonl").open(encoding="utf-8") as fh:
        topics = {e["_id"]: e["text"] for e in map(json.loads, fh)}

    patients = sorted({r["patient_id"] for r in rows})
    annotated_trials = {r["trial_id"] for r in rows}
    judged = {c for p in patients for c in qrels.get(p, {})}
    meta_by_id = _stream_corpus(ROOT / "sigir_corpus.jsonl", judged | annotated_trials)
    if annotated_trials - set(meta_by_id):
        raise ValueError(f"annotated trials missing from the corpus: {sorted(annotated_trials - set(meta_by_id))}")

    ids = sorted(meta_by_id)
    docs, where = [], {}
    for i, nct in enumerate(ids):
        el, w = trial_elements(meta_by_id[nct])
        docs.append(cqa.Doc(index=i, url=f"https://clinicaltrials.gov/study/{nct}",
                            title=meta_by_id[nct]["brief_title"].strip(), elements=tuple(el)))
        where[nct] = w
    doc_of = {nct: i for i, nct in enumerate(ids)}

    # notes per patient: the SIGIR topic text verbatim; the cleaned annotation note where the topic
    # is absent. The two must agree up to whitespace (TrialGPT's sentence split collapses spaces).
    cleaned, note_of, note_source = {}, {}, Counter()
    for r in rows:
        n = clean_note(r["note"])
        if cleaned.setdefault(r["patient_id"], n) != n:
            raise ValueError(f"{r['patient_id']}: more than one note in the annotations")
    for p, n in cleaned.items():
        if p in topics:
            if _ws(topics[p]) != _ws(n):
                raise ValueError(f"{p}: annotation note differs from the SIGIR topic beyond whitespace")
            note_of[p] = topics[p]
            note_source["sigir_topic"] += 1
            if topics[p] != n:
                note_source["sigir_topic_differs_in_whitespace_only"] += 1
        else:
            note_of[p] = n
            note_source["annotation_note"] += 1

    # match every annotated row
    tiers: Counter = Counter()
    near, spans, other, unmatched, no_crit = [], [], [], [], []
    by_pair: dict[tuple[str, str], list[tuple[dict, list[int]]]] = defaultdict(list)
    duplicates: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        nct, sec = r["trial_id"], r["criterion_type"]
        osec = SECTIONS[1 - SECTIONS.index(sec)]
        own = split_criteria(meta_by_id[nct].get(f"{sec}_criteria", ""))
        oth = split_criteria(meta_by_id[nct].get(f"{osec}_criteria", ""))
        tier, which, idx, score = match_criterion(r["criterion_text"], own, oth)
        tiers[tier] += 1
        rec = {"annotation_id": int(r["annotation_id"]), "trial": nct, "type": sec,
               "label": r["expert_eligibility"], "text": r["criterion_text"]}
        if tier == "other_section":      # annotation error: ignored entirely (see docstring)
            other.append(rec)
            continue
        elems = [where[nct][sec][i] for i in idx]
        if tier == "exact_duplicate":
            all_occ = [where[nct][sec][i] for i, c in enumerate(own) if c == r["criterion_text"]]
            duplicates[(r["patient_id"], nct)].append(
                {"label": r["expert_eligibility"], "element": elems[0], "all_occurrences": all_occ})
        if tier == "near":
            near.append({**rec, "element": own[idx[0]], "ratio": score})
        elif tier == "span":
            spans.append({**rec, "elements": len(idx), "cover": score})
        elif tier == "unmatched":
            unmatched.append(rec)
        elif tier == "no_criterion":
            no_crit.append(rec)
        by_pair[(r["patient_id"], nct)].append((r, elems))

    n_rows = len(rows)
    with_text = n_rows - tiers["no_criterion"]
    matched = with_text - tiers["unmatched"] - tiers["other_section"]
    questions = []
    outcome: Counter = Counter()
    kept_labels: Counter = Counter()
    coverage_all, both_roles, dropped_examples = [], 0, defaultdict(list)
    for (p, nct), items in sorted(by_pair.items()):
        labels = [r["expert_eligibility"] for r, _ in items]
        kind = pair_rule(labels)
        crit_elems = set(where[nct]["inclusion"]) | set(where[nct]["exclusion"])
        covered = {e for _, es in items for e in es}
        cov = len(covered & crit_elems) / len(crit_elems) if crit_elems else 1.0
        coverage_all.append(cov)
        if kind == "unconditional" and cov < 1.0:
            kind = "unconditional_incomplete"
        outcome[kind] += 1
        if kind not in ("conditional", "unconditional"):
            dropped_examples[kind].append(f"{p}/{nct}")
            continue
        d = doc_of[nct]
        ans = sorted({e for r, es in items if r["expert_eligibility"] == INCLUDED for e in es})
        cond = sorted({e for r, es in items if r["expert_eligibility"] == NEI for e in es})
        both_roles += len(set(ans) & set(cond))
        if not ans:          # every "included" criterion failed to match an element
            outcome["no_answer_element"] += 1
            outcome[kind] -= 1
            dropped_examples["no_answer_element"].append(f"{p}/{nct}")
            continue
        kept_labels.update(labels)
        unmatched_nei = sum(1 for r, es in items if r["expert_eligibility"] == NEI and not es)
        questions.append(DQuestion(
            id=f"{p}__{nct}",
            query=note_of[p],
            scenario=note_of[p],
            answer=tuple((d, e) for e in ans),
            conditions=tuple((d, e) for e in cond),
            scope=(),
            meta={"patient": p, "trial": nct, "qrel": qrels.get(p, {}).get(nct),
                  "labels": dict(Counter(labels)), "coverage": round(cov, 3),
                  "n_criteria": len(crit_elems), "n_annotated": len(items),
                  "unmatched_nei": unmatched_nei,
                  # elements of criteria that are neither answer nor condition, by the physicians' label
                  # (read by ``study.domains.agreement``; not used by any measurement)
                  "neither": {lab: sorted({e for r, es in items if r["expert_eligibility"] == lab for e in es})
                              for lab in (NOT_EXCLUDED, NOT_APPLICABLE)},
                  "duplicate_occurrences": tuple(duplicates.get((p, nct), ())),
                  "judged_docs": tuple(sorted(doc_of[c] for c in qrels.get(p, {}) if c in doc_of))},
        ))

    full = sum(c == 1.0 for c in coverage_all)
    judged_absent = sorted(judged - set(meta_by_id))
    notes = {
        "source": "TrialGPT criterion annotations (HF ncbi/TrialGPT-Criterion-Annotations) on SIGIR 2016 "
                  "patients; trial records and qrels from TrialGPT dataset/sigir",
        "annotation_rows": n_rows,
        "annotated_pairs": len(by_pair),
        "annotated_patients": len(patients),
        "annotated_trials": len(annotated_trials),
        "label_distribution_all_rows": dict(Counter(r["expert_eligibility"] for r in rows)),
        "match_tiers": dict(tiers),
        "rows_with_criterion_text": with_text,
        "match_rate_exact": round((tiers["exact"] + tiers["exact_duplicate"]) / with_text, 4),
        "match_rate_exact_or_whitespace": round(
            (tiers["exact"] + tiers["exact_duplicate"] + tiers["whitespace"]) / with_text, 4),
        "match_rate_mapped_to_element": round(matched / with_text, 4),
        "annotated_pairs_not_in_qrels": sorted(f"{p}/{t}" for p, t in by_pair if t not in qrels.get(p, {})),
        "near_matches": near,
        "span_matches": spans,
        "other_section_matches": other,
        "unmatched": unmatched,
        "no_criterion_rows": no_crit,
        "pair_outcomes": dict(outcome),
        "dropped_ineligible": outcome["ineligible"],
        "dropped_no_included": outcome["no_included"],
        "dropped_unconditional_incomplete": outcome["unconditional_incomplete"],
        "dropped_no_answer_element": outcome["no_answer_element"],
        "dropped_pairs": {k: v for k, v in dropped_examples.items()},
        "label_distribution_kept_pairs": dict(kept_labels),
        "coverage": {"pairs_fully_annotated": full, "pairs": len(coverage_all),
                     "mean_fraction_annotated": round(sum(coverage_all) / len(coverage_all), 3)},
        "answer_and_condition_elements": both_roles,
        "note_source": dict(note_source),
        "patients_absent_from_sigir_queries": sorted(set(patients) - set(topics)),
        "corpus": {"trials": len(docs), "judged_trials_for_annotated_patients": len(judged),
                   "judged_trials_absent_from_corpus": judged_absent},
        "scope": "whole collection (open retrieval); patient's judged trials in meta['judged_docs']",
        "header_rule": f"blocks with 'inclusion/exclusion criteria' dropped only if <= {HEADER_MAX_WORDS} words",
    }
    return Collection(name="trialgpt-sigir", domain="clinical-trial eligibility",
                      docs=tuple(docs), questions=tuple(questions), notes=notes)


def check() -> dict:
    c = load()
    out = c.check()
    out["notes"] = {k: v for k, v in c.notes.items()
                    if k not in ("near_matches", "span_matches", "other_section_matches", "unmatched",
                                 "no_criterion_rows", "dropped_pairs")}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download missing files and print SHA-256")
    args = ap.parse_args(argv)
    if args.fetch:
        for name, digest in fetch().items():
            print(f"{digest}  {name}")
    print(json.dumps(check(), indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
