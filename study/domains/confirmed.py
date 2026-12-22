"""Conditions confirmed by four annotators (second journal round, TCSST-26-797; analysis plan deviation 10).

Round 1 (``agreement``) found that independent annotators confirm only part of the collections' condition
labels. This round re-tests the headline stage measures on the conditions four annotators confirm: A, B and
C of round 1 and a fourth, D, none of them an author or otherwise involved in the study. Items are lines,
labelled ``answer``, ``condition`` or ``neither`` under round 1's guide, with no collection label shown.

    (a) ConditionalQA: ``N_CQA_QUESTIONS`` of the hosted subsample's conditional questions, drawn at random;
        every condition line of each (one item per question and line), and as many other lines of the same
        questions' gold chunks, half answer lines, half lines that are neither.
    (b) TrialGPT, HousingQA, doc2dial: ``N_OTHER`` condition and other lines from each generation sample,
        spread over questions, none drawn in round 1.
    (c) ``N_REPEAT`` items shown twice in each sheet, at least ``MIN_GAP`` rows apart.

A labelled condition is confirmed when at least ``CONFIRM`` of the four label it ``condition``; an
unconfirmed one becomes answer evidence, or leaves the gold when at least ``CONFIRM`` label it ``neither``.

    python -m study.domains.confirmed build      # writes the key, four sheets and the guide
    python -m study.domains.confirmed describe   # counts of the key
    python -m study.domains.confirmed analyse    # once the four sheets are back
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from study import cqa
from study.domains import agreement as ag
from study.human_eval import SHEETS
from study.retrieve import ARTIFACTS

KEY = ARTIFACTS / "human_eval" / "confirm_key.json"
SEED = 20261223
ANNOTATORS = ("A", "B", "C", "D")
N_CQA_QUESTIONS = 80
OTHER = ("trials", "housingqa", "doc2dial")
N_OTHER = {"condition": 20, "answer": 10, "neither": 10}
N_REPEAT = 20
MIN_GAP = 100
CONFIRM = 3                 # of four; the sensitivity analysis uses 2
#: SHA-256 of the key as written when the sheets were built (commit 3aba6c8), before any was sent
FINGERPRINT = "211ca780ae7b8cd77aa30a81ae0f3b30101be05960ce87ad53fd8ec6b337ab48"
LINE_LABELS = ag.LINE_LABELS


def sheet_path(annotator: str) -> Path:
    return SHEETS / f"confirm_items_annotator_{annotator}.xlsx"


# --------------------------------------------------------------------------- #
# Items
# --------------------------------------------------------------------------- #


def cqa_questions() -> list[str]:
    """The ConditionalQA questions of this round: a seeded draw from the hosted subsample's conditional ones."""
    ids = sorted(q.id for q in cqa.hosted_questions() if q.kind == "conditional")
    random.Random(f"{SEED}:conditionalqa").shuffle(ids)
    return sorted(ids[:N_CQA_QUESTIONS])


def spread(cands: list[dict], n: int, seed: str, used: Counter | None = None) -> list[dict]:
    """``n`` candidates in a seeded order, each from the question used least so far, never the same line
    of the same question twice."""
    rng = random.Random(seed)
    cands = sorted(cands, key=lambda c: (c["qid"], c["doc"], c["element"]))
    rng.shuffle(cands)
    used = used if used is not None else Counter()
    out, taken = [], set()
    for _ in range(n):
        free = [c for c in cands if (c["qid"], c["doc"], c["element"]) not in taken]
        if not free:
            break
        c = min(free, key=lambda c: used[c["qid"]])
        out.append(c)
        taken.add((c["qid"], c["doc"], c["element"]))
        used[c["qid"]] += 1
    return out


def cqa_items() -> list[dict]:
    chosen = set(cqa_questions())
    pool = [p for p in ag._cqa_pool() if p["qid"] in chosen]
    conds = sorted((p for p in pool if p["pool"] == "condition"), key=lambda c: (c["qid"], c["doc"], c["element"]))
    n_ans = len(conds) // 2
    used: Counter = Counter()
    ans = spread([p for p in pool if p["pool"] == "answer"], n_ans, f"{SEED}:cqa:answer", used)
    nei = spread([p for p in pool if p["pool"] == "neither"], len(conds) - len(ans), f"{SEED}:cqa:neither", used)
    return conds + ans + nei


def other_items(name: str, turns=None, round1: set | None = None) -> list[dict]:
    """``N_OTHER`` lines of one collection, none of round 1's, spread over the generation sample's questions.
    TrialGPT's trial-description lines only top up a short ``neither`` pool, as in round 1."""
    pool = [p for p in ag._domain_pool(name, turns) if (p["qid"], p["doc"], p["element"]) not in (round1 or set())]
    used: Counter = Counter()
    out = []
    for lab, n in N_OTHER.items():
        got = spread([p for p in pool if p["pool"] == lab], n, f"{SEED}:{name}:{lab}", used)
        if len(got) < n:
            got += spread([p for p in pool if p["pool"] == f"{lab}_description"], n - len(got),
                          f"{SEED}:{name}:{lab}_description", used)
        if len(got) < n:
            raise RuntimeError(f"{name}: only {len(got)} {lab} lines")
        out += got
    return out


def build_items() -> dict:
    """The key: a fresh copy of the seeded draw (the same every time)."""
    return json.loads(_items())


def fingerprint(key: dict) -> str:
    """SHA-256 of the key file as ``build`` writes it (Windows line ends)."""
    text = json.dumps(key, indent=1, ensure_ascii=False).replace("\n", "\r\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=None)
def _items() -> str:
    r1 = json.loads(ag.KEY.read_text(encoding="utf-8"))
    round1 = {(x["qid"], x["doc"], x["element"]) for x in r1["lines"]}
    turns = ag._doc2dial_turns()
    items = cqa_items()
    for name in OTHER:
        items += other_items(name, turns, round1)
    rng = random.Random(SEED)
    repeats = rng.sample(range(len(items)), N_REPEAT)
    rows = [dict(x) for x in items] + [{**items[i], "repeat_of": i} for i in repeats]
    order = list(range(len(rows)))
    rng.shuffle(order)
    ids = {k: f"L{n + 1:04d}" for n, k in enumerate(order)}
    lines = []
    for k, x in enumerate(rows):
        x = {"item": ids[k], **x}
        if "repeat_of" in x:
            x["repeat_of"] = ids[x["repeat_of"]]
        lines.append(x)
    lines.sort(key=lambda x: x["item"])
    return json.dumps({"seed": SEED, "annotators": ANNOTATORS, "cqa_questions": cqa_questions(), "n_other": N_OTHER,
                       "n_repeat": N_REPEAT, "lines": lines}, ensure_ascii=False)


def order_for(lines: list[dict], annotator: str) -> list[dict]:
    """A seeded order of the annotator's own in which every repeated item is at least ``MIN_GAP`` rows from
    its first showing."""
    rng = random.Random(f"{SEED}:{annotator}")
    out = [x for x in lines if "repeat_of" not in x]
    rng.shuffle(out)
    copies = [x for x in lines if "repeat_of" in x]
    rng.shuffle(copies)
    for c in copies:            # an insertion never brings an earlier pair closer together
        at = next(i for i, x in enumerate(out) if x["item"] == c["repeat_of"])
        slots = [i for i in range(len(out) + 1) if abs(i - at) >= MIN_GAP + (i > at)]
        if not slots:
            raise RuntimeError("no position keeps the repeat apart")
        out.insert(rng.choice(slots), c)
    return out


# --------------------------------------------------------------------------- #
# Sheets
# --------------------------------------------------------------------------- #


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
    ag._style(ws, [7, 16, 26, 48, 30, 22, 34, 48, 12, 20], LINE_LABELS, "I")
    g = wb.create_sheet("labels")
    for row in (["label", "use it when"],
                ["answer", "The line states the answer, or is the evidence the answer rests on."],
                ["condition", "The line states something that must also be true for the answer to hold, and the "
                              "situation does not say whether it is true."],
                ["neither", "Anything else: background, other cases, something the situation already settles."]):
        g.append(row)
    g.column_dimensions["A"].width, g.column_dimensions["B"].width = 12, 100
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


GUIDE = """\
Labelling guide: lines from four collections (second round)

The workbook has one sheet to label, "lines" ({n} rows). Expect about {hours} hours in all; you can split the
work over several sittings, saving as you go. Please return the file, under the same name, by 29 December.
Work alone, and do not discuss items with the other annotators until all sheets are finished. The rows come
from public datasets; no row is about a real, identifiable person.

Each row gives a situation, a question, the answer and one line from the document the answer comes from. The
line before it is shown for context only (for a list item, the sentence that opens the list). Judge the line
in the column LINE TO JUDGE, as it bears on this answer to this question:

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

Rules
  - Judge each row on its own. The same line can appear in several rows, with different questions.
  - Use only what is written in the row; do not look anything up.
  - If unsure between two labels, choose the one that fits better and add a short note.
  - Leave no label blank.
"""


def build() -> dict:
    if KEY.exists():
        raise FileExistsError(f"{KEY} exists; the sheets may already be out. Not overwritten.")
    key = build_items()
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8", newline="\r\n")
    for a in ANNOTATORS:
        write_sheet(key, a, sheet_path(a))
    n = len(key["lines"])
    (SHEETS / "confirm_labelling_guide.txt").write_text(
        GUIDE.format(n=n, hours=f"{round(n / 60)} to {round(n / 50)}"), encoding="utf-8")
    return describe(key)


def describe(key: dict) -> dict:
    """Counts of a key, for the record (no annotator labels needed)."""
    first = [x for x in key["lines"] if "repeat_of" not in x]
    return {"items": len(key["lines"]), "repeats": len(key["lines"]) - len(first),
            "lines": dict(sorted(Counter(f"{x['collection']}/{x['benchmark']}" for x in first).items())),
            "questions": {n: len({x["qid"] for x in first if x["collection"] == n})
                          for n in ("conditionalqa", *OTHER)}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("build", "describe", "show", "analyse"))
    args = ap.parse_args(argv)
    if args.action == "show":
        print(json.dumps(describe(build_items()), indent=1))
        return 0
    if args.action == "describe":
        print(json.dumps(describe(json.loads(KEY.read_text(encoding="utf-8"))), indent=1))
        return 0
    if args.action == "build":
        print(json.dumps(build(), indent=1))
        return 0
    from study.domains import confirmed_analysis

    print(json.dumps(confirmed_analysis.analyse(), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
