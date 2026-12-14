"""Human validation of exact condition matching (journal revision, TCSST-26-797; exploratory).

The official metric credits a gold condition only when the generator cites that exact element.
``study.report.metric_audit`` (token overlap) and ``study.semantic`` (NLI) bound how much that costs
with automatic proxies; the reviewers asked for a human check. This module

1. ``build``   pairs every gold condition a generator missed (gold context, conditional questions)
               with the stated non-gold condition closest to it, samples about 150 pairs stratified
               by the proxies' verdicts, and writes one blind spreadsheet per annotator plus a guide;
2. ``analyse`` reads the three completed sheets (three annotators, none of them an author, labelling
               the same items independently) and reports agreement (Fleiss' kappa, pairwise Cohen's
               kappa), how often a missed condition was in fact stated in other words, the condition
               recall that implies, and how well each proxy agrees with the human judgement.

    python -m study.human_eval build
    python -m study.human_eval analyse

Labels (column ``label`` in the sheets):

``same``       B states the same requirement as A
``scope``      B states the same requirement, but narrower or broader than A
``different``  B states a different requirement
``none``       B is not a requirement at all (it states the answer, or background)
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from study import cqa, systems
from study.retrieve import ARTIFACTS
from study.semantic import CELLS, PAIRS, THRESHOLD, missed_and_stated

ROOT = Path(__file__).resolve().parent.parent
SHEETS = ROOT / "paper" / "annotation"
KEY = ARTIFACTS / "human_eval" / "key.json"
LABELS = ("same", "scope", "different", "none")
#: Three annotators, none of them an author of the study, each labelling every item independently.
ANNOTATORS = ("A", "B", "C")
#: Sheet C was written after A and B, from the same key, so the three sheets hold identical items.
INDEPENDENT = "C"
N_TARGET = 150
#: Stratum -> share of the sample. Strata come from the automatic proxies, so the human labels can
#: be compared with each proxy and re-weighted to the whole population of missed conditions.
STRATA = {"nli_mutual": 0.2, "nli_either": 0.25, "token": 0.25, "low": 0.3}
SEED = 20261209


def _text(element: str) -> str:
    return cqa.split_element(element)[1]


def token_f1(a: str, b: str) -> float:
    from study.report import _token_f1

    return _token_f1(_text(a), _text(b))


def stratum(nli: tuple[float, float], tok: float) -> str:
    a, b = nli
    if min(a, b) >= THRESHOLD:
        return "nli_mutual"
    if max(a, b) >= THRESHOLD:
        return "nli_either"
    if tok >= 1 / 3:
        return "token"
    return "low"


def population() -> tuple[list[dict], dict]:
    """Every missed gold condition, with its closest stated non-gold condition (if any).

    Returns the candidate pairs and, per generator, the counts needed to re-weight a sample:
    gold conditions, missed ones, and missed ones with no stated non-gold condition to compare."""
    from study.run import cell_path, read_cell

    scores = json.loads(PAIRS.read_text(encoding="utf-8"))
    idx = cqa.by_id()
    pairs: list[dict] = []
    counts: dict = {}
    for qset, m in CELLS:
        c = Counter()
        for qid, rec in sorted(read_cell(cell_path("gold", m, qset, systems.Env())).items()):
            q = idx[qid]
            if q.kind != "conditional":
                continue
            gold = {g for _, cs in q.reference() for g in cs}
            missed, stated = missed_and_stated(rec, q)
            c["gold"] += len(gold)
            c["missed"] += len(missed)
            for g in sorted(missed):
                if not stated:
                    c["no_candidate"] += 1
                    continue
                best = max(sorted(stated), key=lambda p: (sum(scores[f"{p}\t{g}"]), token_f1(p, g)))
                nli = tuple(scores[f"{best}\t{g}"])
                tok = token_f1(best, g)
                pairs.append({"model": m, "qid": qid, "gold": g, "stated": best, "nli": list(nli),
                              "token_f1": round(tok, 4), "stratum": stratum(nli, tok)})
        counts[m] = dict(c)
    return pairs, counts


def sample(pairs: list[dict], n: int = N_TARGET, seed: int = SEED) -> list[dict]:
    """Stratified sample of distinct (gold, stated) pairs; a stratum short of its quota passes the
    rest on to the others."""
    rng = random.Random(seed)
    by: dict[str, dict] = defaultdict(dict)
    for p in pairs:                                     # one row per distinct pair of elements
        by[p["stratum"]].setdefault((p["gold"], p["stated"]), p)
    pools = {s: sorted(by[s].values(), key=lambda p: (p["qid"], p["gold"], p["stated"])) for s in STRATA}
    for pool in pools.values():
        rng.shuffle(pool)
    quota = {s: round(n * w) for s, w in STRATA.items()}
    short = sum(max(0, quota[s] - len(pools[s])) for s in STRATA)
    for s in STRATA:
        quota[s] = min(quota[s], len(pools[s]))
    for s in sorted(STRATA, key=lambda s: len(pools[s]) - quota[s], reverse=True):
        extra = min(short, len(pools[s]) - quota[s])
        quota[s] += extra
        short -= extra
    out = [p for s in STRATA for p in pools[s][: quota[s]]]
    rng.shuffle(out)
    return [{"item": f"P{i + 1:03d}", **p} for i, p in enumerate(out)]


def in_context(element: str, doc: cqa.Doc) -> str:
    """The element with the line before it, so a list item keeps its lead-in sentence."""
    try:
        k = doc.elements.index(element)
    except ValueError:
        return _text(element)
    if k == 0:
        return _text(element)
    j = k - 1
    if cqa.split_element(element)[0] == "li":       # a list item: show the sentence that opens the list
        while j > 0 and cqa.split_element(doc.elements[j])[0] in ("li", "tr"):
            j -= 1
    lead = _text(doc.elements[j])
    gap = " ... " if j < k - 1 else ""
    return f"[{lead}{gap}]  {_text(element)}"


def _write_sheet(items: list[dict], path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    idx, docs = cqa.by_id(), cqa.documents()
    wb = Workbook()
    ws = wb.active
    ws.title = "pairs"
    head = ["item", "guidance page", "situation", "question",
            "A: condition in the guidance", "B: condition the system stated", "label", "note (optional)"]
    ws.append(head)
    for it in items:
        q = idx[it["qid"]]
        d = docs[q.doc]
        ws.append([it["item"], d.title, q.scenario, q.question, in_context(it["gold"], d), in_context(it["stated"], d), "", ""])
    widths = [7, 28, 50, 32, 50, 50, 12, 24]
    for col, w in zip("ABCDEFGH", widths):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDDDDD")
    ws.freeze_panes = "B2"
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    dv.error, dv.prompt = "Choose one of: " + ", ".join(LABELS), "same / scope / different / none"
    ws.add_data_validation(dv)
    dv.add(f"G2:G{ws.max_row}")
    g = wb.create_sheet("labels")
    for row in (["label", "use it when"],
                ["same", "B states the same requirement as A, in other words. A person who meets one meets the other."],
                ["scope", "B is about the same requirement as A but narrower or broader: it covers only part of A, or A is one part of B."],
                ["different", "B is a requirement, but a different one from A."],
                ["none", "B is not a requirement: it states the answer itself, or background information."]):
        g.append(row)
    g.column_dimensions["A"].width, g.column_dimensions["B"].width = 12, 100
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


GUIDE = """\
Labelling guide: is a missed condition stated in other words?

Each row shows a question about UK government guidance, the person's situation, and two lines from the guidance page:
  A  a condition the benchmark's annotators marked as necessary for the answer;
  B  the line a system cited as a condition instead.
The line just before each one on the page is shown first in [square brackets], for context only (for example the
sentence that introduces a list); judge the line after the brackets.
The scoring script counts A as missed because B is a different line. Your label says whether B in fact states the same requirement.

Labels (column G, choose from the list):
  same       B states the same requirement as A, in other words. Anyone who meets one meets the other.
  scope      B is about the same requirement but narrower or broader (covers only part of A, or A is part of B).
  different  B is a requirement, but a different one.
  none       B is not a requirement at all: it states the answer, or background.

Rules:
  - Judge only whether A and B state the same requirement; do not judge whether the system's answer was right.
  - Use the situation and question only to understand what the requirement is about.
  - Work alone; do not discuss items with the other annotator until both sheets are finished.
  - If unsure between two labels, choose the one that gives the system less credit (same > scope > different > none) and add a note.
  - About 150 rows; expect 2 to 3 hours. Save the file under the same name and send it back.
"""


def build_independent() -> Path:
    """The third annotator's sheet: the same items in the same order as A and B."""
    key = json.loads(KEY.read_text(encoding="utf-8"))
    path = SHEETS / f"condition_pairs_annotator_{INDEPENDENT}.xlsx"
    if path.exists():
        raise FileExistsError(f"{path} exists; not overwritten")
    _write_sheet(key["items"], path)
    return path


def fleiss_kappa(rows: list[list[str]]) -> float:
    """Fleiss' kappa for items each labelled by the same number of raters."""
    n, k = len(rows), len(rows[0])
    cats = sorted({x for r in rows for x in r})
    p_j = {c: sum(r.count(c) for r in rows) / (n * k) for c in cats}
    p_i = [(sum(r.count(c) ** 2 for c in cats) - k) / (k * (k - 1)) for r in rows]
    pbar, pe = sum(p_i) / n, sum(v * v for v in p_j.values())
    return (pbar - pe) / (1 - pe) if pe < 1 else 1.0


def build(n: int = N_TARGET) -> dict:
    pairs, counts = population()
    items = sample(pairs, n)
    pop_strata = Counter(p["stratum"] for p in pairs)
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(json.dumps({"seed": SEED, "counts": counts, "population_strata": dict(pop_strata),
                               "population_by_model": {m: dict(Counter(p["stratum"] for p in pairs if p["model"] == m))
                                                       for _, m in CELLS},
                               "items": items}, indent=1, ensure_ascii=False), encoding="utf-8")
    for a in ANNOTATORS[:2]:                            # sheet C: ``build_independent``
        _write_sheet(items, SHEETS / f"condition_pairs_annotator_{a}.xlsx")
    (SHEETS / "labelling_guide.txt").write_text(GUIDE, encoding="utf-8")
    return {"items": len(items), "by_stratum": dict(Counter(i["stratum"] for i in items)),
            "population": dict(pop_strata), "counts": counts}


# --------------------------------------------------------------------------- #
# Analysis of the completed sheets
# --------------------------------------------------------------------------- #


def read_labels(path: Path) -> dict[str, str]:
    from openpyxl import load_workbook

    ws = load_workbook(path, read_only=True)["pairs"]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        item, label = row[0], (row[6] or "").strip().lower()
        if item and label:
            if label not in LABELS:
                raise ValueError(f"{path.name}: {item} has label {label!r}")
            out[item] = label
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def analyse() -> dict:
    key = json.loads(KEY.read_text(encoding="utf-8"))
    labs = {a: read_labels(SHEETS / f"condition_pairs_annotator_{a}.xlsx") for a in ANNOTATORS}
    return analyse_labels(key, labs)


def analyse_labels(key: dict, labs: dict[str, dict[str, str]]) -> dict:
    """Agreement and the human-credited condition recall, from every annotator's labels.

    The annotators are treated alike. A pair is credited when a majority (two of three) says "same";
    the lenient bound credits it when any annotator does."""
    items = {i["item"]: i for i in key["items"]}
    raters = tuple(sorted(labs))
    if len(raters) < 3:
        raise ValueError(f"three annotators expected, got {', '.join(raters)}")
    every = sorted(set(items).intersection(*(set(v) for v in labs.values())))
    if len(every) < len(items):
        raise ValueError(f"only {len(every)} of {len(items)} items labelled by every annotator ({', '.join(raters)})")
    rows = [[labs[a][i] for a in raters] for i in every]
    pairwise = {f"{a}-{b}": cohen_kappa([labs[a][i] for i in every], [labs[b][i] for i in every])
                for k, a in enumerate(raters) for b in raters[k + 1:]}
    out: dict = {"n": len(every), "raters": len(raters),
                 "agreement_all": sum(len(set(r)) == 1 for r in rows) / len(rows),
                 "fleiss": fleiss_kappa(rows),
                 "fleiss_same": fleiss_kappa([[str(x == "same") for x in r] for r in rows]),
                 "kappa_pairwise": pairwise,
                 "kappa_pair_min": min(pairwise.values()), "kappa_pair_max": max(pairwise.values()),
                 **{f"labels_{a}": dict(Counter(labs[a][i] for i in every)) for a in raters}}
    half = len(raters) // 2 + 1
    verdict = {i: {"majority": sum(labs[a][i] == "same" for a in raters) >= half,
                   "any": any(labs[a][i] == "same" for a in raters)} for i in every}
    crits = ("majority", "any")
    rate: dict = {}
    for s in STRATA:
        ids = [i for i in every if items[i]["stratum"] == s]
        rate[s] = {"n": len(ids), **{c: sum(verdict[i][c] for i in ids) / len(ids) if ids else 0.0 for c in crits}}
    out["by_stratum"] = rate
    # Re-weight to every missed gold condition of each generator: a missed condition with no stated
    # non-gold condition cannot have been stated in other words.
    per_model: dict = {}
    for m, c in key["counts"].items():
        pop = key["population_by_model"].get(m, {})
        exact = (c["gold"] - c["missed"]) / c["gold"]
        row = {"exact_recall": exact}
        for crit in crits:
            credited = sum(pop.get(s, 0) * rate[s][crit] for s in STRATA)
            row[f"{crit}_added"] = credited / c["gold"]
            row[f"{crit}_recall"] = exact + credited / c["gold"]
            row[f"{crit}_fn_share"] = credited / c["missed"] if c["missed"] else 0.0
        per_model[m] = row
    # A 95% upper bound on the credited recall: each stratum's exact (Clopper-Pearson) one-sided limit at
    # 1 - 0.05/len(STRATA), plugged in together, so all strata hold at once with probability at least 0.95
    # (Bonferroni) and with them the bound. Valid with zero credited pairs in a stratum, unlike a bootstrap.
    from scipy.stats import beta

    level = 1 - 0.05 / len(STRATA)
    for crit in crits:
        hi = {}
        for s in STRATA:
            ids = [i for i in every if items[i]["stratum"] == s]
            k, n = sum(verdict[i][crit] for i in ids), len(ids)
            hi[s] = 1.0 if not n or k == n else float(beta.ppf(level, k + 1, n - k))
        for m, c in key["counts"].items():
            pop = key["population_by_model"].get(m, {})
            per_model[m][f"{crit}_added_hi"] = sum(pop.get(s, 0) * hi[s] for s in STRATA) / c["gold"]
    out["per_model"] = per_model
    for crit in crits:
        out[f"{crit}_added_hi_max"] = max(r[f"{crit}_added_hi"] for r in per_model.values())
        out[f"{crit}_added_max"] = max(r[f"{crit}_added"] for r in per_model.values())
        out[f"{crit}_recall_max"] = max(r[f"{crit}_recall"] for r in per_model.values())
        out[f"{crit}_fn_share_max"] = max(r[f"{crit}_fn_share"] for r in per_model.values())
    # How well each proxy agrees with the majority verdict on the sample.
    proxies = {"token_restate": lambda it: it["token_f1"] >= 0.5,
               "nli_mutual": lambda it: min(it["nli"]) >= THRESHOLD,
               "nli_either": lambda it: max(it["nli"]) >= THRESHOLD}
    out["proxies"] = {}
    for name, f in proxies.items():
        tp = sum(f(items[i]) and verdict[i]["majority"] for i in every)
        fp = sum(f(items[i]) and not verdict[i]["majority"] for i in every)
        fn = sum(not f(items[i]) and verdict[i]["majority"] for i in every)
        out["proxies"][name] = {"precision": tp / (tp + fp) if tp + fp else 0.0,
                                "recall": tp / (tp + fn) if tp + fn else 0.0}
    agreed = [r[0] for r in rows if len(set(r)) == 1]
    out["agreed_labels"] = {k: Counter(agreed)[k] / len(agreed) for k in LABELS} if agreed else {}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("build", "independent", "analyse"))
    args = ap.parse_args(argv)
    if args.action == "independent":
        print(build_independent())
        return 0
    print(json.dumps(build() if args.action == "build" else analyse(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
