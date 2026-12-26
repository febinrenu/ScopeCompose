"""Analysis of the second annotation round (analysis plan deviation 10).

The four returned sheets give, per collection, the annotators' agreement and the share of labelled conditions
they confirm; on the ConditionalQA questions of the round they give the conditions that the headline stage
measures are re-computed on, beside the collection's labels:

    separation        gold over more than one chunk; a chunk that holds a condition and no other evidence
    retrieval         recall of condition chunks and of answer chunks in the hybrid ranker's top 8
    generation        condition recall and F1 with conditions, gold chunks, frozen prompt, five generators
    C2                the F1c lost when the condition-only chunks are removed, same five generators

A labelled condition is confirmed when at least ``confirmed.CONFIRM`` of the four label it ``condition``
(sensitivity: two); an unconfirmed one becomes answer evidence, or leaves the gold when at least
``confirmed.CONFIRM`` label it ``neither``. Condition lines that were not shown (headings, lines without
three letters) keep the collection's label. A question left with no condition leaves the conditional
population. Every interval resamples pages; every difference is paired (confirmed minus labels) on the
questions both versions measure.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from metrics.cluster import bca, bca_difference
from metrics.stats import wilson
from study import cqa, scoring, stats
from study.domains import agreement as ag
from study.domains import confirmed as cf
from study.human_eval import cohen_kappa

RESULTS = cf.KEY.with_name("confirm_results.json")
GENERATORS = (("qwen7b", "eval"), ("llama8b", "eval"), ("oss20b", "hosted"), ("gemma31b", "hosted"),
              ("nemotron", "hosted"))
TOP_K = 8
THRESHOLDS = (cf.CONFIRM, 2)
WITHOUT = "B"                # the sensitivity that counts A and B once


# --------------------------------------------------------------------------- #
# Sheets
# --------------------------------------------------------------------------- #


def _norm(s) -> str:
    return " ".join(str(s or "").split())


def read_sheet(path: Path, key: dict) -> dict[str, str]:
    """One returned sheet's labels by item. Every row must show the key's line for its item, once."""
    from openpyxl import load_workbook

    by = {x["item"]: x for x in key["lines"]}
    out: dict[str, str] = {}
    seen: set[str] = set()
    for row in load_workbook(path, read_only=True)["lines"].iter_rows(min_row=2, values_only=True):
        if not row or not row[0]:
            continue
        item = str(row[0]).strip()
        if item not in by:
            raise ValueError(f"{path.name}: item {item} is not in the key")
        if item in seen:
            raise ValueError(f"{path.name}: item {item} appears twice")
        seen.add(item)
        if _norm(row[7]) != _norm(by[item]["line"]):
            raise ValueError(f"{path.name}: item {item} does not show the key's line")
        label = _norm(row[8]).lower()
        if label:
            if label not in cf.LINE_LABELS:
                raise ValueError(f"{path.name}: item {item} has label {label!r}")
            out[item] = label
    return out


def read_all(key: dict, paths: dict[str, Path] | None = None) -> dict[str, dict[str, str]]:
    paths = paths or {a: cf.sheet_path(a) for a in cf.ANNOTATORS}
    labs = {a: read_sheet(p, key) for a, p in paths.items()}
    n = len(key["lines"])
    short = {a: n - len(v) for a, v in labs.items() if len(v) < n}
    if short:
        raise FileNotFoundError("sheets not complete: " + ", ".join(f"{a} has {k} rows unlabelled"
                                                                   for a, k in short.items()))
    return labs


def first_showings(key: dict) -> list[dict]:
    return [x for x in key["lines"] if "repeat_of" not in x]


def votes(x: dict, labs: dict[str, dict[str, str]]) -> list[str]:
    return [labs[a][x["item"]] for a in sorted(labs)]


# --------------------------------------------------------------------------- #
# Confirmation and the adjusted gold
# --------------------------------------------------------------------------- #


def status(vs: list[str], k: int = cf.CONFIRM, drop: int = cf.CONFIRM) -> str:
    """``confirmed`` (at least ``k`` say condition), ``dropped`` (at least ``drop`` say neither) or ``answer``."""
    n = Counter(vs)
    if n["condition"] >= k:
        return "confirmed"
    return "dropped" if n["neither"] >= drop else "answer"


def condition_status(key: dict, labs: dict[str, dict[str, str]], k: int = cf.CONFIRM,
                     drop: int = cf.CONFIRM) -> dict[str, dict[str, str]]:
    """question -> {condition string: status}, for every ConditionalQA condition line the annotators saw."""
    docs = cqa.documents()
    out: dict[str, dict[str, str]] = defaultdict(dict)
    for x in first_showings(key):
        if x["collection"] == "conditionalqa" and x["benchmark"] == "condition":
            out[x["qid"]][docs[x["doc"]].elements[x["element"]]] = status(votes(x, labs), k, drop)
    return dict(out)


def adjust(q: cqa.Question, st: dict[str, str]) -> cqa.Question:
    """The question with only confirmed conditions: an unconfirmed one is answer evidence, a dropped one
    leaves the gold; conditions the annotators did not see are kept."""
    off = {s for s, v in st.items() if v != "confirmed"}
    gone = {s for s, v in st.items() if v == "dropped"}
    answers = tuple((a, tuple(c for c in conds if c not in off)) for a, conds in q.answers)
    ev = [e for e in q.evidences if e not in gone]
    ev += sorted(s for s in off - gone if s not in ev)
    return dataclasses.replace(q, answers=answers, evidences=tuple(ev))


# --------------------------------------------------------------------------- #
# Intervals
# --------------------------------------------------------------------------- #


def _iv(iv) -> dict:
    return {"value": iv.point, "low": iv.low, "high": iv.high}


def _mean(values: dict[str, float], pages: dict[str, int]) -> dict:
    return {"n": len(values), **_iv(stats.mean_ci(values, pages))}


def _paired(conf: dict[str, float], lab: dict[str, float], pages: dict[str, int]) -> dict:
    """Both versions and their difference, confirmed minus labels, on the questions both measure."""
    keys = sorted(set(conf) & set(lab))
    c, l = {k: conf[k] for k in keys}, {k: lab[k] for k in keys}
    d = stats.paired(c, l, pages)
    return {"n": len(keys), "labels": _mean(l, pages), "confirmed": _mean(c, pages),
            "diff": {"value": d["diff"], "low": d["low"], "high": d["high"], "p": d["p"]}}


def _units(rows: dict[str, tuple], pages: dict[str, int]) -> list[list[tuple]]:
    g: dict[int, list[tuple]] = defaultdict(list)
    for q, r in rows.items():
        g[pages[q]].append(r)
    return [g[k] for k in sorted(g)]


def _ratio(units, at: int = 0) -> float:
    gold = sum(r[at + 1] for u in units for r in u)
    if not gold:
        raise ZeroDivisionError
    return sum(r[at] for u in units for r in u) / gold


def _recall(rows: dict[str, tuple[int, int]], pages: dict[str, int]) -> dict:
    """Pooled recall (stated gold conditions over gold conditions), with a page-bootstrap interval."""
    out = {"n": len(rows), "gold": sum(g for _, g in rows.values())}
    return {**out, **_iv(bca(_units(rows, pages), _ratio, n_resamples=stats.N_RESAMPLES))} if out["gold"] else out


def _recall_paired(conf: dict, lab: dict, pages: dict[str, int]) -> dict:
    keys = sorted(set(conf) & set(lab))
    c, l = {k: conf[k] for k in keys}, {k: lab[k] for k in keys}
    out = {"n": len(keys), "labels": _recall(l, pages), "confirmed": _recall(c, pages)}
    if out["labels"]["gold"] and out["confirmed"]["gold"]:
        both = _units({k: (*c[k], *l[k]) for k in keys}, pages)
        out["diff"] = _iv(bca_difference(both, _ratio, lambda u: _ratio(u, 2), n_resamples=stats.N_RESAMPLES))
    return out


# --------------------------------------------------------------------------- #
# Measures
# --------------------------------------------------------------------------- #


def separation(qs, adj, pop, pages) -> dict:
    lab = {q.id: cqa.locate_gold(q) for q in qs}
    conf = {q: cqa.locate_gold(adj[q]) for q in pop}
    out = {}
    for name, f in (("separated", lambda g: g.separated), ("condition_only", lambda g: bool(g.condition_only_chunks))):
        a = {q: float(f(g)) for q, g in lab.items() if g.all_chunks}
        b = {q: float(f(g)) for q, g in conf.items() if g.all_chunks}
        out[name] = {"labels_all": _mean(a, pages), **_paired(b, a, pages)}
    return out


def _coverage(g: cqa.GoldLocation, top: set[str]) -> tuple[float | None, float | None]:
    c = len(g.condition_chunks & top) / len(g.condition_chunks) if g.condition_chunks else None
    a = len(g.answer_chunks & top) / len(g.answer_chunks) if g.answer_chunks else None
    return c, a


def retrieval(qs, adj, pop, pages) -> dict:
    from study.retrieve import load_rankings

    R = load_rankings("hybrid")
    lab = {q.id: _coverage(cqa.locate_gold(q), set(R[q.id][:TOP_K])) for q in qs}
    conf = {q: _coverage(cqa.locate_gold(adj[q]), set(R[q][:TOP_K])) for q in pop}

    def part(rows, i):
        return {q: r[i] for q, r in rows.items() if r[i] is not None}

    def gap(rows):
        return {q: c - a for q, (c, a) in rows.items() if c is not None and a is not None}

    return {"labels_all": {"condition": _mean(part(lab, 0), pages), "answer": _mean(part(lab, 1), pages),
                           "gap": _mean(gap(lab), pages)},
            "condition": _paired(part(conf, 0), part(lab, 0), pages),
            "answer": _paired(part(conf, 1), part(lab, 1), pages),
            "gap": _paired(gap(conf), gap(lab), pages)}


def _score(rec: dict, q: cqa.Question) -> tuple[float, int, int]:
    """(F1 with conditions, gold conditions stated, gold conditions), as ``analysis.score_cell`` scores."""
    pred = [(a, tuple(c)) for a, c in rec["answers"]]
    s = scoring.score(pred, q.reference())
    correct, _, gold = scoring.condition_counts(pred, q.reference())
    return s.f1_cond, correct, gold


def _cell(system: str, model: str, qset: str, qs) -> dict[str, dict]:
    from study import systems
    from study.run import cell_path, read_cell

    path = cell_path(system, model, qset, systems.Env())
    cell = read_cell(path)
    missing = [q.id for q in qs if q.id not in cell]
    if missing:
        raise FileNotFoundError(f"{path} lacks {len(missing)} of the round's questions")
    return cell


def generation(qs, adj, pop, pages) -> dict:
    out = {}
    for m, qset in GENERATORS:
        cell = _cell("gold", m, qset, qs)
        lab = {q.id: _score(cell[q.id], q) for q in qs}
        conf = {q: _score(cell[q], adj[q]) for q in pop}
        out[m] = {"recall_labels_all": _recall({q: r[1:] for q, r in lab.items()}, pages),
                  "recall": _recall_paired({q: r[1:] for q, r in conf.items()}, {q: r[1:] for q, r in lab.items()},
                                           pages),
                  "f1c": _paired({q: r[0] for q, r in conf.items()}, {q: r[0] for q, r in lab.items()}, pages)}
    return out


def c2(qs, adj, pop, pages) -> dict:
    """gold minus gold_nocondchk, F1c. Labels: the round's questions with a condition-only chunk. Confirmed:
    those of them whose removed chunks hold a confirmed condition, both cells scored on the adjusted gold."""
    gold0 = {q.id: cqa.locate_gold(q) for q in qs}
    lab_pop = [q for q in qs if gold0[q.id].condition_only_chunks]
    conf_pop = [q.id for q in lab_pop if q.id in pop
                and any(gold0[q.id].string_chunk.get(s) in gold0[q.id].condition_only_chunks for s in adj[q.id].conditions)]
    out = {"population_labels": len(lab_pop), "population_confirmed": len(conf_pop)}
    labs, confs = {}, {}
    for m, qset in GENERATORS:
        a, b = _cell("gold", m, qset, qs), _cell("gold_nocondchk", m, qset, qs)
        labs[m] = lab = {q.id: _score(a[q.id], q)[0] - _score(b[q.id], q)[0] for q in lab_pop}
        confs[m] = conf = {q: _score(a[q], adj[q])[0] - _score(b[q], adj[q])[0] for q in conf_pop}
        out[m] = {"labels_all": _mean(lab, pages), **_paired(conf, lab, pages)}
    # added before any sheet came back: each question's loss averaged over the five generators
    lab = {q.id: sum(labs[m][q.id] for m in labs) / len(labs) for q in lab_pop}
    conf = {q: sum(confs[m][q] for m in confs) / len(confs) for q in conf_pop}
    out["pooled"] = {"labels_all": _mean(lab, pages), **_paired(conf, lab, pages)}
    return out


def measures(key: dict, labs: dict[str, dict[str, str]], k: int = cf.CONFIRM, drop: int = cf.CONFIRM) -> dict:
    idx = cqa.by_id()
    qs = [idx[q] for q in key["cqa_questions"]]
    pages = {q.id: q.doc for q in qs}
    st = condition_status(key, labs, k, drop)
    adj = {q.id: adjust(q, st.get(q.id, {})) for q in qs}
    pop = sorted(q for q, a in adj.items() if a.kind == "conditional")
    flat = [v for s in st.values() for v in s.values()]
    return {"threshold": k, "drop": drop, "raters": sorted(labs), "questions": len(qs), "conditional_confirmed": len(pop),
            "left_conditional": len(qs) - len(pop),
            "conditions": {"labelled": sum(len(q.conditions) for q in qs), "shown": len(flat),
                           **{s: flat.count(s) for s in ("confirmed", "answer", "dropped")}},
            "separation": separation(qs, adj, pop, pages), "retrieval": retrieval(qs, adj, pop, pages),
            "generation": generation(qs, adj, pop, pages), "c2": c2(qs, adj, pop, pages)}


# --------------------------------------------------------------------------- #
# Agreement
# --------------------------------------------------------------------------- #


def agreement(key: dict, labs: dict[str, dict[str, str]]) -> dict:
    raters = tuple(sorted(labs))
    if raters != tuple(sorted(cf.ANNOTATORS)):
        raise ValueError(f"annotators {', '.join(cf.ANNOTATORS)} expected, got {', '.join(raters)}")
    groups: dict[str, list[dict]] = defaultdict(list)
    for x in first_showings(key):
        groups[x["collection"]].append(x)
        groups["all"].append(x)
    out = {}
    for name, its in groups.items():
        rows = [votes(x, labs) for x in its]
        s = ag.agreement_stats(rows, [x["benchmark"] for x in its], raters, binary="condition")
        s["pairs"] = {f"{raters[i]}{raters[j]}": cohen_kappa([r[i] for r in rows], [r[j] for r in rows])
                      for i in range(len(raters)) for j in range(i + 1, len(raters))}
        s["by_annotator"] = {a: dict(Counter(r[i] for r in rows)) for i, a in enumerate(raters)}
        conds = [r.count("condition") for r, x in zip(rows, its) if x["benchmark"] == "condition"]
        for k in THRESHOLDS:
            n = sum(c >= k for c in conds)
            w = wilson(n, len(conds))
            s[f"confirmed_{k}"] = {"n": len(conds), "confirmed": n, "share": n / len(conds), "low": w.low,
                                   "high": w.high}
        s["majority_confirmed"] = s[f"confirmed_{cf.CONFIRM}"]["share"] > 0.5
        out[name] = s
    return out


def self_agreement(key: dict, labs: dict[str, dict[str, str]]) -> dict:
    """Each annotator against themselves on the repeated items."""
    reps = [x for x in key["lines"] if "repeat_of" in x]
    out = {}
    for a in sorted(labs):
        first = [labs[a][x["repeat_of"]] for x in reps]
        second = [labs[a][x["item"]] for x in reps]
        out[a] = {"n": len(reps), "same": sum(f == s for f, s in zip(first, second)) / len(reps),
                  "kappa": cohen_kappa(first, second) if len(set(first + second)) > 1 else 1.0}
    return out


# --------------------------------------------------------------------------- #
# The plan's rule for each headline claim
# --------------------------------------------------------------------------- #


def _excludes_zero(r: dict) -> int:
    return 1 if r["low"] > 0 else -1 if r["high"] < 0 else 0


def effect_stands(lab: dict, conf: dict) -> bool:
    """Direction holds on confirmed conditions and, where the labels' interval excluded zero, the confirmed
    interval excludes zero on the same side."""
    if not conf.get("n") or any(math.isnan(conf[x]) for x in ("value", "low", "high")):
        return False
    side = _excludes_zero(lab)
    if side:
        return _excludes_zero(conf) == side
    return conf["value"] != 0 and math.copysign(1, conf["value"]) == math.copysign(1, lab["value"])


def claims(m: dict) -> dict:
    """Each headline claim, its value on the collection's labels and on confirmed conditions, and whether it
    stands as worded. Levels (shares, recalls) are restated, not judged."""
    gen, sep, ret = m["generation"], m["separation"], m["retrieval"]
    out = {"levels": {
        "separated": (sep["separated"]["labels_all"]["value"], sep["separated"]["confirmed"]["value"]),
        "condition_only": (sep["condition_only"]["labels_all"]["value"], sep["condition_only"]["confirmed"]["value"]),
        "max_recall": (max(g["recall_labels_all"]["value"] for g in gen.values()),
                       max(g["recall"]["confirmed"]["value"] for g in gen.values())),
        "retrieval_condition": (ret["labels_all"]["condition"]["value"], ret["condition"]["confirmed"]["value"]),
        "retrieval_answer": (ret["labels_all"]["answer"]["value"], ret["answer"]["confirmed"]["value"])}}
    # condition chunks are not retrieved less often than answer chunks: the confirmed gap is not wholly below 0
    g = ret["gap"]["confirmed"]
    out["retrieval_not_biased"] = {"labels": ret["labels_all"]["gap"], "confirmed": g,
                                   "stands": bool(g.get("n")) and g["high"] >= 0}
    # each confirmed value beside the labels' value on the same questions: a claim that fails there too fails
    # for want of questions, not on the labels
    out["c2"] = {gm: {"labels": r["labels_all"], "labels_same_questions": r["labels"], "confirmed": r["confirmed"],
                      "stands": effect_stands(r["labels_all"], r["confirmed"]),
                      "labels_stand_on_same_questions": effect_stands(r["labels_all"], r["labels"])}
                 for gm, r in m["c2"].items() if gm in dict(GENERATORS) or gm == "pooled"}
    out["c2_stands_for"] = sorted(gm for gm, r in out["c2"].items() if r["stands"] and gm != "pooled")
    return out


def analyse_labels(key: dict, labs: dict[str, dict[str, str]]) -> dict:
    out = {"key_sha256": cf.FINGERPRINT, "design": cf.describe(key), "annotators": sorted(labs),
           "agreement": agreement(key, labs),
           "self": self_agreement(key, labs)}
    for k in THRESHOLDS:
        out[f"k{k}"] = m = measures(key, labs, k)
        out[f"k{k}"]["claims"] = claims(m)
    # added 2026-12-26, after the annotators' agreement with each other was seen and before any measure: A and B
    # agree on far more lines than any other pair, so they are also counted once (B left out, two of three)
    rest = {a: v for a, v in labs.items() if a != WITHOUT}
    out[f"without_{WITHOUT}"] = m = measures(key, rest, 2, 2)
    m["claims"] = claims(m)
    out["recurrence_claimed_for"] = sorted(c for c, s in out["agreement"].items()
                                           if c in cf.OTHER and s["majority_confirmed"])
    return out


def analyse() -> dict:
    """Run once the four sheets are back; writes ``RESULTS``."""
    if not cf.KEY.exists():
        raise FileNotFoundError(f"{cf.KEY} is missing; rebuild it with `confirmed.build_items()`")
    key = json.loads(cf.KEY.read_text(encoding="utf-8"))
    if key != cf.build_items():
        raise ValueError("the key on disk is not the one the code draws")
    out = analyse_labels(key, read_all(key))
    RESULTS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# The response letter's tables (written by the report once the sheets are back; Section 4.10 of the manuscript
# gives the same values in its text)
# --------------------------------------------------------------------------- #

NAMES = {"qwen7b": "Qwen2.5-7B", "llama8b": "Llama-3.1-8B", "oss20b": "gpt-oss-20b", "gemma31b": "Gemma-4-31B",
         "nemotron": "Nemotron-3-Ultra", "pooled": "mean of the five"}
DASH = "–"
MINUS = "\u2212"
RULES = (("k3", "three of four (primary)"), ("k2", "two of four"), ("without_B", "two of A, C and D"))


def _num(x: float, scale: float) -> str:
    return DASH if x is None or math.isnan(x) else f"{scale * x:.1f}".replace("-", MINUS)


def _cellv(d: dict | None, scale: float = 100) -> str:
    """A value with its interval, or a dash."""
    if not d or "value" not in d:
        return DASH
    return f"{_num(d['value'], scale)} [{_num(d['low'], scale)}, {_num(d['high'], scale)}]"


def _md(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def table_rows(m: dict) -> list[list[str]]:
    """Rows of the stage table for one rule: the labels on all the round's questions, the labels and the
    confirmed conditions on the questions that keep one, and their paired difference."""
    sep, ret, gen, c2 = m["separation"], m["retrieval"], m["generation"], m["c2"]
    rows: list[list[str]] = []

    def row(label, *vals):
        rows.append([label] + [_cellv(v) for v in vals])

    def group(title):
        rows.append([f"*{title}*", "", "", "", ""])

    group("Chunking (fixed 150 words)")
    for part, label in (("separated", "gold in more than one chunk"), ("condition_only", "a condition-only chunk")):
        d = sep[part]
        row(label, d["labels_all"], d["labels"], d["confirmed"], d["diff"])
    group(f"Retrieval (hybrid, top {TOP_K}): chunks found")
    for part, label in (("condition", "condition chunks"), ("answer", "answer chunks")):
        row(label, ret["labels_all"][part], ret[part]["labels"], ret[part]["confirmed"], ret[part]["diff"])
    group("Generation, gold chunks: condition recall")
    for g, _ in GENERATORS:
        r = gen[g]["recall"]
        row(NAMES[g], gen[g]["recall_labels_all"], r["labels"], r["confirmed"], r.get("diff"))
    group("Loss without condition-only chunks (C2), points of F1 with conditions")
    for g in [g for g, _ in GENERATORS] + ["pooled"]:
        r = c2[g]
        row(NAMES[g], r["labels_all"], r["labels"], r["confirmed"], r.get("diff"))
    return rows


def letter_tables(res: dict) -> dict[str, str]:
    """Markdown tables for the letter: the stage measures under the primary rule, and the C2 loss under every rule."""
    m = res["k3"]
    stage = _md(["Measure", f"Labels, all {m['questions']} questions", f"Labels, {m['conditional_confirmed']} kept",
                 "Confirmed", "Difference"], table_rows(m))
    rows = []
    for k, rule in RULES:
        for g in [g for g, _ in GENERATORS] + ["pooled"]:
            c, cl = res[k]["c2"][g], res[k]["claims"]["c2"][g]
            rows.append([rule if g == GENERATORS[0][0] else "", NAMES[g], str(c["confirmed"].get("n", DASH)),
                         _cellv(c["labels"]), _cellv(c["confirmed"]), "yes" if cl["stands"] else "no"])
    c2 = _md(["Rule", "Generator", "Questions", "Labels, same questions", "Confirmed", "Stands"], rows)
    return {"confirmed_stages": stage + "\n", "confirmed_c2": c2 + "\n"}


# The round's results in the manuscript (Table 13): agreement and confirmed shares per collection, and the
# ConditionalQA stage measures with the labels and with the confirmed conditions (primary rule; C2 also with two).
COLLECTIONS = (("conditionalqa", "ConditionalQA"), ("trials", "TrialGPT"), ("housingqa", "HousingQA"),
               ("doc2dial", "doc2dial"))


def _t(x: float, scale: float = 100, signed: bool = False, digits: int = 1) -> str:
    """A number for LaTeX: one decimal by default, a true minus sign, and a plus sign on differences."""
    v = round(scale * x, digits)
    s = f"{abs(v):.{digits}f}"
    if v < 0:
        return "$-$" + s
    return ("+" + s) if signed and v > 0 else s


def _tiv(d: dict, scale: float = 100, signed: bool = False, digits: int = 1) -> str:
    return (f"{_t(d['value'], scale, signed, digits)} "
            f"[{_t(d['low'], scale, signed, digits)}, {_t(d['high'], scale, signed, digits)}]")


def _span(values: list[float], signed: bool = False) -> str:
    lo, hi = min(values), max(values)
    return f"{_t(lo, signed=signed)} to {_t(hi, signed=signed)}" if signed else f"{_t(lo)}--{_t(hi)}"


def paper_table(res: dict) -> str:
    agr, m = res["agreement"], res["k3"]
    sep, ret, gen = m["separation"], m["retrieval"], m["generation"]
    gens = [g for g, _ in GENERATORS]
    ns = [str(agr[c]["confirmed_3"]["n"]) for c, _ in COLLECTIONS]
    ns[0] = r"\cfShown{}"                  # the same count as the text's macro (numbers.tex)
    n_cond = ", ".join(ns[:-1]) + " and " + ns[-1]
    rows = [r"\textit{Four further annotators} & " + " & ".join(rf"\textbf{{{n}}}" for _, n in COLLECTIONS) + r" \\",
            r"\midrule",
            r"Fleiss' $\kappa$ & " + " & ".join(_tiv({"value": agr[c]["fleiss"], "low": agr[c]["fleiss_lo"],
                                                       "high": agr[c]["fleiss_hi"]}, 1, digits=2)
                                                  for c, _ in COLLECTIONS) + r" \\",
            "Confirmed, three (two) of four & "
            + " & ".join(f"{_t(agr[c]['confirmed_3']['share'])} ({_t(agr[c]['confirmed_2']['share'])})"
                         for c, _ in COLLECTIONS) + r" \\",
            r"\midrule",
            rf"\textit{{ConditionalQA ({m['conditional_confirmed']} kept)}} & \textbf{{Labels, all {m['questions']}}}"
            r" & \textbf{Labels, kept} & \textbf{Confirmed} & \textbf{Difference} \\",
            r"\midrule"]
    for part, label in (("separated", "Gold in more than one chunk"), ("condition_only", "A condition-only chunk")):
        d = sep[part]
        rows.append(f"{label} & {_t(d['labels_all']['value'])} & {_t(d['labels']['value'])} & "
                    rf"{_t(d['confirmed']['value'])} & {_tiv(d['diff'], signed=True)} \\")
    g = ret["gap"]
    rows.append(f"Condition $-$ answer, top 8 & {_tiv(ret['labels_all']['gap'], signed=True)} & "
                rf"{_tiv(g['labels'], signed=True)} & {_tiv(g['confirmed'], signed=True)} & {_tiv(g['diff'], signed=True)} \\")
    rec = [gen[g]["recall"] for g in gens]
    rows.append("Condition recall, gold chunks & "
                + " & ".join([_span([gen[g]["recall_labels_all"]["value"] for g in gens]),
                              _span([r["labels"]["value"] for r in rec]), _span([r["confirmed"]["value"] for r in rec]),
                              _span([r["diff"]["value"] for r in rec], signed=True)]) + r" \\")
    for k, rule in (("k3", "three"), ("k2", "two")):
        c = res[k]["c2"]["pooled"]
        rows.append(f"C2, {rule} of four ({c['confirmed']['n']} questions) & {_tiv(c['labels_all'])} & "
                    rf"{_tiv(c['labels'])} & {_tiv(c['confirmed'])} & {_tiv(c['diff'], signed=True)} \\")
    return "\n".join([
        "% Generated by study/report.py. Do not edit by hand.",
        r"\begin{table}[!htbp]\centering",
        r"\textbf{Table 13.} Second round: Fleiss' $\kappa$ of four annotators, the share of "
        rf"{n_cond} labelled conditions three (two) of four confirm, and ConditionalQA measures on questions keeping a "
        r"confirmed one (\%; over five generators, recall: range, C2: mean, points; 95\% intervals).\\\vspace{5pt}",
        r"{\fontsize{9}{10.5}\selectfont",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{L{4.25cm}P{2.6cm}P{2.6cm}P{2.6cm}P{2.95cm}}",
        r"\toprule"] + rows + [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""])
