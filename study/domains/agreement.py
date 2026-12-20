"""Agreement on every collection's labels, measured one way (second journal revision, TCSST-26-797; exploratory).

The stage measurements and the scorer transfer rest on labels made by each collection's own annotators,
not for this study: ConditionalQA's crowd, HousingQA's legal researchers, TrialGPT's physicians,
doc2dial's labelling tool checked by crowd workers, and the annotators of Defeasible NLI, ShARC, the
argumentative microtexts and CONFLICTS. Where agreement was published at all, it was measured in
different ways (``PUBLISHED``; ``transfer.AGREEMENT_STAT``). This module has the same three annotators
who validated exact condition matching (``study.human_eval``; none of them an author or otherwise involved
in the study) label a small blind sample of every collection under one guide, so that agreement is
measured the same way everywhere, and compares their majority with each collection's own label.

Task 1, lines (ConditionalQA, HousingQA, TrialGPT, doc2dial)
    An item is a situation, a question, the answer when the collection gives one, and one line of the
    answer's source document (with the line before it for context). The annotator labels the line
    ``answer`` (it states or supports the answer), ``condition`` (a requirement the answer also depends
    on that the situation leaves open) or ``neither``. The collection's own label of the line, by the
    mapping its module already uses (``DQuestion.answer`` / ``condition_only``), is hidden. Per
    collection ``N_LINES`` items: 12 lines the collection labels a condition, 9 answer lines and 9 other
    lines of the same gold chunks, each from a different question where the pool allows. Lines that are
    both answer and condition, headings, and TrialGPT criteria labelled "not excluded" (an exclusion the
    note rules out, which the study counts as neither but a reader could call support) are not drawn;
    TrialGPT's other lines are criteria labelled "not applicable", then the trial's description lines.
    Questions: ConditionalQA's conditional evaluation questions; for the others, the conditional
    questions of the gold-context generation sample (``generate.sample``).
Task 2, pairs (Defeasible NLI, ShARC, Microtexts, CONFLICTS)
    An item is a statement (with its question, if any) and a candidate passage, as the scorer transfer
    builds them (``transfer.pairs``). The annotator labels whether the candidate ``qualifies`` the
    statement (states a condition, exception or circumstance under which it would not hold, or would
    hold only in part) or ``does not``. Per collection ``N_PAIRS`` pairs, half of each label, no anchor
    twice, drawn from pairs short enough to read (``MAX_WORDS``).

Every draw uses ``SEED``; each annotator gets the same items in a different seeded order. The key (items
with the collections' labels) is written to ``KEY``, which stays out of the public repository until the
three sheets are back.

    python -m study.domains.agreement build      # writes the key, three sheets and the guide
    python -m study.domains.agreement analyse    # agreement per collection, once the sheets are back
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from study import cqa
from study.human_eval import ANNOTATORS, SHEETS, cohen_kappa, fleiss_kappa
from study.retrieve import ARTIFACTS

KEY = ARTIFACTS / "human_eval" / "domain_key.json"
SEED = 20261219
STAGE = ("conditionalqa", "housingqa", "trials", "doc2dial")
TRANSFER = ("dnli", "sharc", "microtext", "conflicts")
N_LINES = {"condition": 12, "answer": 9, "neither": 9}
N_PAIRS = 20
#: Task 2 pairs are drawn among those whose question and statement together, and whose candidate, are
#: at most this long (CONFLICTS passages are cut at 150 words by the transfer rule).
MAX_WORDS = 200
LINE_LABELS = ("answer", "condition", "neither")
PAIR_LABELS = ("qualifies", "does not")
BOOT = 2000

SOURCE = {"conditionalqa": "UK government guidance", "housingqa": "US state housing law",
          "trials": "Clinical trial eligibility", "doc2dial": "US government services"}

#: Agreement each collection's own sources report for the labels used here (``None``: none published),
#: read from the papers on 2026-12-20. None reports a chance-corrected statistic. Stage collections; the
#: transfer collections' are ``transfer.AGREEMENT_STAT``.
PUBLISHED: dict[str, dict] = {
    "conditionalqa": {
        "labelled_by": "trained crowd workers; a further group merged answers and removed unrelated evidence",
        "statistic": None, "value": None,
        "other": "people answering 80 sampled questions: 56.6 F1 with conditions on conditional questions",
        "source": "Sun et al. 2022, Sections 4.3 and 5.1, Table 2"},
    "housingqa": {
        "labelled_by": "legally trained researchers of the LSC Eviction Laws Database, each jurisdiction coded twice",
        "statistic": "coder divergence, not chance-corrected", "value": "9.3 to 17.7% per batch; 2.9% on blind recoding",
        "source": "Zheng et al. 2025, Section 3.2; LSC State/Territory Eviction Laws research protocol (2021), Section V"},
    "trials": {
        "labelled_by": "three physicians per criterion, majority consensus",
        "statistic": None, "value": None,
        "other": "each physician's eligibility accuracy against the consensus: 0.887 to 0.900",
        "source": "Jin et al. 2024, Results and Methods (criterion-level expert evaluation)"},
    "doc2dial": {
        "labelled_by": "automatic tool from document structure; crowd workers reviewed dialogue flows",
        "statistic": None, "value": None,
        "other": "about 4% of sampled dialogue-flow turns rejected by crowd workers",
        "source": "Feng et al. 2020, Sections 2.1.1 and 2.3, Table 3"},
}

#: Table 12's short cells, (labelled by, published agreement), from PUBLISHED and transfer.AGREEMENT_STAT.
TABLE_SOURCE: dict[str, tuple[str, str]] = {
    "conditionalqa": ("trained crowd, merged", "none (human F1c 56.6)"),
    "housingqa": ("legal researchers, two each", "raw divergence 2.9--17.7\\%"),
    "trials": ("three physicians, majority", "none (accuracy 0.887--0.900)"),
    "doc2dial": ("automatic, crowd-checked", "none (4\\% of turns rejected)"),
    "dnli": ("crowd, three validators", ""),
    "sharc": ("crowd, three per rule", ""),
    "microtext": ("experts", ", sample"),
    "conflicts": ("experts, reconciled", "none"),
}
STAT_TEX = {"Krippendorff's alpha": "Krippendorff's $\\alpha$", "Fleiss' kappa": "Fleiss' $\\kappa$"}


def table_source(name: str) -> tuple[str, str]:
    """(labelled by, published agreement) as Table 12 prints them."""
    by, pub = TABLE_SOURCE[name]
    if name in TRANSFER:
        from study.domains.transfer import AGREEMENT_STAT

        st = AGREEMENT_STAT[name]
        if st["statistic"]:
            val = f"{st['low']:.2f}" if st["low"] == st["high"] else f"{st['low']:.2f}--{st['high']:.2f}"
            pub = f"{STAT_TEX[st['statistic']]} {val}{pub}"
    return by, pub


def _words(s: str) -> int:
    return len(s.split())


def _text(element: str) -> str:
    return cqa.split_element(element)[1]


def line_before(doc: cqa.Doc, k: int) -> str:
    """The line shown before the judged one: for a list item, the sentence or heading that opens the list."""
    if k == 0:
        return ""
    j = k - 1
    if cqa.split_element(doc.elements[k])[0] in ("li", "tr"):
        while j > 0 and cqa.split_element(doc.elements[j])[0] in ("li", "tr"):
            j -= 1
    return _text(doc.elements[j]) + (" ..." if j < k - 1 else "")


def _judgeable(element: str) -> bool:
    tag, text = cqa.split_element(element)
    return tag not in cqa._HEADINGS and sum(ch.isalpha() for ch in text) >= 3


# --------------------------------------------------------------------------- #
# Task 1 pools
# --------------------------------------------------------------------------- #


def _cqa_pool() -> list[dict]:
    from study import systems

    env, docs = systems.Env(), cqa.documents()
    out = []
    for q in sorted(cqa.eval_questions(["conditional"]), key=lambda q: q.id):
        cond, ans, ev = set(q.conditions), set(q.answer_evidence), set(q.evidences)
        shown = {"source": SOURCE["conditionalqa"], "document": docs[q.doc].title, "situation": q.scenario,
                 "question": q.question, "answer": "; ".join(a for a, _ in q.answers)}
        seen = set()
        for cid in sorted(env.gold(q).all_chunks):
            for d, i in env.chunk(cid).element_ids:
                el = docs[d].elements[i]
                if el in seen or not _judgeable(el):
                    continue
                seen.add(el)
                lab = "condition" if el in cond else "answer" if el in ans else "neither" if el not in ev else None
                if lab:
                    out.append({"collection": "conditionalqa", "qid": q.id, "doc": d, "element": i, "benchmark": lab,
                                "pool": lab, **shown, "before": line_before(docs[d], i), "line": _text(el)})
    return out


def _doc2dial_turns() -> dict[str, list[dict]]:
    from study.domains import doc2dial

    out = {}
    for split in doc2dial.SPLITS:
        dial = doc2dial._read(f"doc2dial_dial_{split}.json")["dial_data"]
        for dom in dial:
            for did in dial[dom]:
                for dl in dial[dom][did]:
                    out[dl["dial_id"]] = dl["turns"]
    return out


def _situation(name: str, q, ask, turns_of) -> tuple[str, str, str]:
    """(situation, question, answer) as the annotator sees them."""
    from study.domains import generate

    if name == "doc2dial":
        turns = turns_of[q.meta["dial_id"]]
        tid = str(q.meta["turn_id"])
        window = [str(t) for t in q.meta["window"]]
        lines = [f"{t['role'].capitalize()}: {' '.join(t['utterance'].split())}" for t in turns
                 if str(t["turn_id"]) in window and int(t["turn_id"]) < int(tid)]
        reply = next(' '.join(t["utterance"].split()) for t in turns if str(t["turn_id"]) == tid)
        return "\n".join(lines[:-1]) if len(lines) > 1 else "", lines[-1] if lines else ask.question, reply
    if name == "trials":
        return ask.scenario, ask.question, "Yes, unless a requirement rules the patient out."
    return ask.scenario, ask.question, (generate.gold_answer(name, q) or "").capitalize()


def _domain_pool(name: str, turns_of=None) -> list[dict]:
    from study.domains import generate, measure

    col = measure.load(name)
    where = measure.chunk_of(name, generate.STRATEGY)
    byid = {q.id: q for q in col.questions}
    out = []
    for qid in generate.sample(name)["conditional"]:
        q = byid[qid]
        ask = generate.ask_for(name, q, col)
        situation, question, answer = _situation(name, q, ask, turns_of)
        cond, ans = set(q.condition_only), set(q.answer) - set(q.conditions)
        neither = {}
        if name == "trials":
            nb = q.meta.get("neither", {})
            skip = {(measure.doc_of(q), e) for e in nb.get("not excluded", [])}
            neither = {(measure.doc_of(q), e): "neither" for e in nb.get("not applicable", [])}
        for ch in generate.context(name, q, where):
            for d, i in ch.element_ids:
                el = col.docs[d].elements[i]
                if not _judgeable(el):
                    continue
                e = (d, i)
                if e in cond:
                    lab = pool = "condition"
                elif e in ans:
                    lab = pool = "answer"
                elif e in q.conditions or e in q.answer:
                    continue
                elif name == "trials":
                    if e in skip:
                        continue
                    if e in neither:
                        lab = pool = "neither"
                    elif cqa.split_element(el)[0] == "p" and not _text(el).startswith("Title:"):
                        lab, pool = "neither", "neither_description"
                    else:
                        continue                   # a criterion with another or no physician label
                else:
                    lab = pool = "neither"
                out.append({"collection": name, "qid": q.id, "doc": d, "element": i, "benchmark": lab, "pool": pool,
                            "source": SOURCE[name], "document": col.docs[d].title, "situation": situation,
                            "question": question, "answer": answer, "before": line_before(col.docs[d], i),
                            "line": _text(el)})
    return out


def pick_lines(pool: list[dict], seed: str) -> list[dict]:
    """``N_LINES`` per label; each pick takes, in a seeded order, a line from the question used least so far,
    so the items spread over questions. TrialGPT's description lines only top up a short ``neither`` pool."""
    rng = random.Random(seed)
    cands = sorted(pool, key=lambda c: (c["qid"], c["doc"], c["element"]))
    rng.shuffle(cands)
    used_q: Counter = Counter()
    taken: set = set()
    out = []
    for lab, n in N_LINES.items():
        for want in (lab, f"{lab}_description"):
            group = [c for c in cands if c["pool"] == want]
            while sum(o["benchmark"] == lab for o in out) < n:
                free = [c for c in group if (c["doc"], c["element"]) not in taken and c["line"] not in taken]
                if not free:
                    break
                c = min(free, key=lambda c: used_q[c["qid"]])      # first in seeded order among the least used
                out.append(c)
                taken |= {(c["doc"], c["element"]), c["line"]}
                used_q[c["qid"]] += 1
    return out


# --------------------------------------------------------------------------- #
# Task 2 pairs
# --------------------------------------------------------------------------- #


def pick_pairs(ds: str, seed: str) -> list[dict]:
    from study.domains import transfer

    ps = [p for p in transfer.pairs(ds) if _words(p.query) + _words(p.anchor) <= MAX_WORDS
          and _words(p.candidate) <= MAX_WORDS]
    both = defaultdict(set)
    for p in ps:
        both[(p.anchor, p.candidate)].add(p.label)
    ps = sorted((p for p in ps if len(both[(p.anchor, p.candidate)]) == 1), key=lambda p: p.id)
    rng = random.Random(seed)
    rng.shuffle(ps)
    out, anchors = [], set()
    for label in (1, 0):
        k = 0
        for p in ps:
            if k == N_PAIRS // 2:
                break
            if p.label != label or p.anchor in anchors:
                continue
            anchors.add(p.anchor)
            k += 1
            out.append({"collection": ds, "pair": p.id, "benchmark": PAIR_LABELS[0] if label else PAIR_LABELS[1],
                        "category": p.category, "query": p.query, "statement": p.anchor, "candidate": p.candidate})
    return out


# --------------------------------------------------------------------------- #
# Sheets
# --------------------------------------------------------------------------- #


def build_items() -> dict:
    turns = _doc2dial_turns()
    lines = []
    for name in STAGE:
        pool = _cqa_pool() if name == "conditionalqa" else _domain_pool(name, turns)
        got = pick_lines(pool, f"{SEED}:{name}")
        if len(got) < sum(N_LINES.values()):
            raise RuntimeError(f"{name}: only {len(got)} lines drawn")
        lines += got
    pairs = []
    for ds in TRANSFER:
        got = pick_pairs(ds, f"{SEED}:{ds}")
        if len(got) < N_PAIRS:
            raise RuntimeError(f"{ds}: only {len(got)} pairs drawn")
        pairs += got
    rng = random.Random(SEED)
    rng.shuffle(lines)
    rng.shuffle(pairs)
    lines = [{"item": f"L{i + 1:03d}", **x} for i, x in enumerate(lines)]
    pairs = [{"item": f"P{i + 1:03d}", **x} for i, x in enumerate(pairs)]
    return {"seed": SEED, "n_lines": N_LINES, "n_pairs": N_PAIRS, "lines": lines, "pairs": pairs}


def order_for(items: list[dict], annotator: str) -> list[dict]:
    out = list(items)
    random.Random(f"{SEED}:{annotator}").shuffle(out)
    return out


def _style(ws, widths: list[int], labels: tuple[str, ...], col: str) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    for k, w in enumerate(widths):
        ws.column_dimensions[chr(ord("A") + k)].width = w
    for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDDDDD")
    ws.freeze_panes = "B2"
    dv = DataValidation(type="list", formula1='"' + ",".join(labels) + '"', allow_blank=True)
    dv.error, dv.prompt = "Choose one of: " + ", ".join(labels), " / ".join(labels)
    ws.add_data_validation(dv)
    dv.add(f"{col}2:{col}{ws.max_row}")


def write_sheet(key: dict, annotator: str, path: Path) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "lines"
    ws.append(["item", "source", "document", "situation", "question", "answer",
               "line before (context only)", "LINE TO JUDGE", "label", "note (optional)"])
    for it in order_for(key["lines"], annotator):
        ws.append([it["item"], it["source"], it["document"], it["situation"], it["question"], it["answer"],
                   it["before"], it["line"], "", ""])
    _style(ws, [7, 16, 26, 48, 30, 22, 34, 48, 12, 20], LINE_LABELS, "I")
    ws2 = wb.create_sheet("pairs")
    ws2.append(["item", "question (if any)", "STATEMENT", "CANDIDATE", "label", "note (optional)"])
    for it in order_for(key["pairs"], annotator):
        ws2.append([it["item"], it["query"], it["statement"], it["candidate"], "", ""])
    _style(ws2, [7, 30, 55, 55, 12, 20], PAIR_LABELS, "E")
    g = wb.create_sheet("labels")
    for row in (["sheet", "label", "use it when"],
                ["lines", "answer", "The line states the answer, or is the evidence the answer rests on."],
                ["lines", "condition", "The line states something that must also be true for the answer to hold, and the "
                                       "situation does not say whether it is true."],
                ["lines", "neither", "Anything else: background, other cases, something the situation already settles."],
                ["pairs", "qualifies", "The candidate states a condition, exception or circumstance under which the "
                                       "statement would not hold, or would hold only in part."],
                ["pairs", "does not", "Anything else: it supports, repeats, adds unrelated detail, or disagrees outright."]):
        g.append(row)
    g.column_dimensions["A"].width, g.column_dimensions["B"].width, g.column_dimensions["C"].width = 8, 12, 100
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


GUIDE = """\
Labelling guide: lines and pairs from eight collections

The workbook has two sheets to label, "lines" (120 rows) and "pairs" (80 rows). Expect 3 to 4 hours in all.
Work alone, do not discuss items with the other annotators until all sheets are finished, and save the file
under the same name. The rows come from public datasets; no row is about a real, identifiable person.

Sheet "lines"
Each row gives a situation, a question, the answer (when the dataset gives one) and one line from the document
the answer comes from. The line before it is shown for context only (for a list item, the sentence that opens
the list). Judge the line in the column LINE TO JUDGE, as it bears on this answer to this question:

  answer     the line states the answer, or is the evidence the answer rests on;
  condition  the line states something that must also be true for the answer to hold, and the situation does not
             say whether it is true (a requirement, an exception, a time limit, an eligibility rule);
  neither    anything else: background, a different case, something the situation already settles, or
             something the answer does not depend on.

Four kinds of document:
  - UK government guidance and US government services: the person's situation and question, and a page of
    official guidance. For US government services the situation is a conversation; the answer is the agent's reply.
  - US state housing law: a yes/no question about one state's law, answered from its statutes.
  - Clinical trial eligibility: a patient's note, the question "Is this patient eligible for the trial?", and one
    eligibility criterion of the trial. Label "answer" if the note shows the criterion is satisfied (an inclusion
    criterion met), "condition" if the note does not say whether it is satisfied (so eligibility also depends on
    it), "neither" if it does not apply to this patient or is a description of the trial. No medical judgement
    beyond reading the note is needed: judge only whether the note settles the criterion.

Sheet "pairs"
Each row gives a statement (with the question it answers, if any) and a candidate passage. Label

  qualifies  the candidate states a condition, exception or circumstance under which the statement would not hold,
             or would hold only in part;
  does not   anything else: the candidate supports or repeats the statement, adds unrelated detail, or simply
             disagrees with it without naming such a circumstance.

Rules for both sheets
  - Use only what is written in the row; do not look anything up.
  - If unsure between two labels, choose the one that fits better and add a short note.
  - Leave no label blank.
"""


def build() -> dict:
    if KEY.exists():
        raise FileExistsError(f"{KEY} exists; the sheets may already be out. Not overwritten.")
    key = build_items()
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")
    for a in ANNOTATORS:
        write_sheet(key, a, SHEETS / f"domain_items_annotator_{a}.xlsx")
    (SHEETS / "domain_labelling_guide.txt").write_text(GUIDE, encoding="utf-8")
    return describe(key)


def describe(key: dict) -> dict:
    """Counts of a key, for the record (no labels needed)."""
    return {"lines": dict(sorted(Counter(f"{x['collection']}/{x['benchmark']}" for x in key["lines"]).items())),
            "pairs": dict(sorted(Counter(f"{x['collection']}/{x['benchmark']}" for x in key["pairs"]).items())),
            "line_questions": {n: len({x["qid"] for x in key["lines"] if x["collection"] == n}) for n in STAGE},
            "trials_neither_description": sum(x["pool"] == "neither_description" for x in key["lines"])}


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #


def krippendorff_alpha(rows: list[list[str]]) -> float:
    """Krippendorff's alpha for nominal labels (every unit coded by at least two raters)."""
    cats = sorted({x for r in rows for x in r})
    o: dict = defaultdict(float)
    for r in rows:
        m = len(r)
        if m < 2:
            continue
        cnt = Counter(r)
        for c in cnt:
            for k in cnt:
                o[(c, k)] += cnt[c] * (cnt[k] - (c == k)) / (m - 1)
    n_c = {c: sum(o[(c, k)] for k in cats) for c in cats}
    n = sum(n_c.values())
    d_o = sum(o[(c, k)] for c in cats for k in cats if c != k)
    d_e = sum(n_c[c] * n_c[k] for c in cats for k in cats if c != k) / (n - 1)
    return 1 - d_o / d_e if d_e else 1.0


def majority(row: list[str]) -> str | None:
    lab, n = Counter(row).most_common(1)[0]
    return lab if n > len(row) / 2 else None


def fleiss_ci(rows: list[list[str]], *, b: int = BOOT, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of Fleiss' kappa, resampling items."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n = len(rows)
    ks = sorted(fleiss_kappa([rows[i] for i in rng.integers(0, n, n)]) for _ in range(b))
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


def agreement_stats(rows: list[list[str]], bench: list[str], raters: tuple[str, ...], *, binary: str | None = None) -> dict:
    lo, hi = fleiss_ci(rows)
    pair = [cohen_kappa([r[a] for r in rows], [r[b] for r in rows])
            for a in range(len(raters)) for b in range(a + 1, len(raters))]
    maj = [majority(r) for r in rows]
    have = [(m, g) for m, g in zip(maj, bench) if m is not None]
    out = {"n": len(rows), "fleiss": fleiss_kappa(rows), "fleiss_lo": lo, "fleiss_hi": hi,
           "alpha": krippendorff_alpha(rows), "agree_all": sum(len(set(r)) == 1 for r in rows) / len(rows),
           "kappa_pair_min": min(pair), "kappa_pair_max": max(pair),
           "majority_n": len(have),
           "vs_benchmark_kappa": cohen_kappa([m for m, _ in have], [g for _, g in have]) if have else None,
           "vs_benchmark_agree": sum(m == g for m, g in have) / len(have) if have else None}
    if binary:                   # the decision the study depends on: is it a condition or not
        rb = [[str(x == binary) for x in r] for r in rows]
        out["binary_fleiss"] = fleiss_kappa(rb)
        out["binary_fleiss_lo"], out["binary_fleiss_hi"] = fleiss_ci(rb)
        mb = [majority(r) for r in rb]
        gb = [str(g == binary) for g in bench]
        out["binary_vs_benchmark_kappa"] = cohen_kappa(mb, gb)
        cond = [m for m, g in zip(mb, gb) if g == "True"]
        out["benchmark_conditions_confirmed"] = sum(m == "True" for m in cond) / len(cond) if cond else None
    return out


def read_sheet(path: Path) -> dict[str, str]:
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True)
    out = {}
    for name, col, labels in (("lines", 8, LINE_LABELS), ("pairs", 4, PAIR_LABELS)):
        for row in wb[name].iter_rows(min_row=2, values_only=True):
            item, label = row[0], " ".join(str(row[col] or "").strip().lower().split())
            if item and label:
                if label not in labels:
                    raise ValueError(f"{path.name}: {item} has label {label!r}")
                out[item] = label
    return out


def analyse_labels(key: dict, labs: dict[str, dict[str, str]]) -> dict:
    raters = tuple(sorted(labs))
    if len(raters) < 3:
        raise ValueError(f"three annotators expected, got {', '.join(raters)}")
    out: dict = {"raters": len(raters), "collections": {}}
    for task, items, binary in (("lines", key["lines"], "condition"), ("pairs", key["pairs"], None)):
        missing = [i["item"] for i in items if any(i["item"] not in labs[a] for a in raters)]
        if missing:
            raise ValueError(f"{len(missing)} {task} items not labelled by every annotator (first: {missing[0]})")
        groups = defaultdict(list)
        for it in items:
            groups[it["collection"]].append(it)
        groups["all_" + task] = list(items)
        for name, its in groups.items():
            rows = [[labs[a][it["item"]] for a in raters] for it in its]
            out["collections"][name] = agreement_stats(rows, [it["benchmark"] for it in its], raters, binary=binary)
    for stat in ("fleiss", "vs_benchmark_kappa"):
        vals = [out["collections"][c][stat] for c in (*STAGE, *TRANSFER)]
        out[f"{stat}_min"], out[f"{stat}_max"] = min(vals), max(vals)
    return out


def analyse() -> dict:
    key = json.loads(KEY.read_text(encoding="utf-8"))
    paths = {a: SHEETS / f"domain_items_annotator_{a}.xlsx" for a in ANNOTATORS}
    labs = {a: read_sheet(p) for a, p in paths.items()}
    n = len(key["lines"]) + len(key["pairs"])
    if any(len(v) < n for v in labs.values()):
        raise FileNotFoundError("domain agreement sheets not complete: "
                                + ", ".join(f"{a} {len(v)}/{n}" for a, v in labs.items()))
    return analyse_labels(key, labs)


def summary() -> dict:
    """Report section: the agreement per collection with the published agreement beside it."""
    from study.domains.transfer import AGREEMENT_STAT

    if not KEY.exists():
        raise FileNotFoundError(f"{KEY} missing; run `python -m study.domains.agreement build`")
    out = analyse()
    out["published"] = {**PUBLISHED, **AGREEMENT_STAT}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("build", "analyse", "show", "describe"))
    args = ap.parse_args(argv)
    if args.action == "describe":
        print(json.dumps(describe(json.loads(KEY.read_text(encoding="utf-8"))), indent=1))
        return 0
    if args.action == "show":
        key = build_items()
        for it in key["lines"][:6] + key["pairs"][:4]:
            print(json.dumps(it, ensure_ascii=False)[:700])
        return 0
    print(json.dumps(build() if args.action == "build" else analyse(), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
