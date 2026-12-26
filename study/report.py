"""Every number the paper reports, computed from data and cell files.

    python -m study.report            # results/results.json and paper/numbers.tex

``results.json`` is the record; ``numbers.tex`` defines one LaTeX macro per
number the text uses, so no figure in the manuscript is typed by hand. A
section whose cells do not exist yet is skipped and its macros render as a
visible marker, so a draft can never silently show a stale number.
"""

from __future__ import annotations

import json
import math
import re
import statistics as st
from pathlib import Path
from typing import Callable

import settings
from study import cqa, systems
from study.retrieve import RANKERS, load_rankings, rankings_path

RESULTS = settings.REPO_ROOT / "results" / "results.json"
NUMBERS = settings.REPO_ROOT / "paper" / "numbers.tex"


# --------------------------------------------------------------------------- #
# Dataset and chunking
# --------------------------------------------------------------------------- #


def dataset() -> dict:
    s = cqa.splits()
    ev = cqa.eval_questions()
    qs = cqa.questions()
    ch = cqa.chunks()
    from study import ramdocs

    rq = ramdocs.questions()
    return {
        "pages": len(cqa.documents()),
        "chunks": len(ch),
        "chunk_words": st.fmean(c.n_words for c in ch),
        "chunk_words_section": st.fmean(c.n_words for c in cqa.chunks(cqa.DEFAULT_CHUNK_WORDS, "section")),
        "chunk_words_100": st.fmean(c.n_words for c in cqa.chunks(100, "fixed")),
        "chunk_words_300": st.fmean(c.n_words for c in cqa.chunks(300, "fixed")),
        "chunk_words_70": st.fmean(c.n_words for c in cqa.chunks(70, "fixed")),
        "labelled_questions": len(qs),
        "labelled_conditional": sum(q.kind == "conditional" for q in qs),
        "tuning_pages": s["n_tuning_docs"],
        "tuning": len(s["tuning"]),
        "eval": len(ev),
        "eval_pages": len({q.doc for q in ev}),
        "eval_conditional": len(s["eval"]["conditional"]),
        "eval_unconditional": len(s["eval"]["unconditional"]),
        "eval_unanswerable": len(s["eval"]["unanswerable"]),
        "eval_opposite": sum(q.opposite_outcomes for q in ev),
        "hosted_questions": len(cqa.hosted_questions()),
        **{f"hosted_{k}": sum(q.kind == k for q in cqa.hosted_questions())
           for k in ("conditional", "unconditional", "unanswerable")},
        "ramdocs_questions": len(rq),
        "ramdocs_multi": sum(q.regime == "multi" for q in rq),
        "ramdocs_misinfo": sum(q.has_misinfo for q in rq),
    }


def separation(words: int = cqa.DEFAULT_CHUNK_WORDS, strategy: str = "fixed") -> dict:
    """How often the gold of a question does not fit in one chunk, over all labelled questions."""
    out = {}
    for kind in ("conditional", "unconditional"):
        locs = [cqa.locate_gold(q, words=words, strategy=strategy) for q in cqa.questions() if q.kind == kind]
        locs = [l for l in locs if l.all_chunks]
        row = {"n": len(locs), "separated": st.fmean(l.separated for l in locs),
               "mean_gold_chunks": st.fmean(len(l.all_chunks) for l in locs)}
        if kind == "conditional":
            row["condition_only"] = st.fmean(bool(l.condition_only_chunks) for l in locs)
            row["all_conditions_apart"] = st.fmean(bool(l.answer_chunks) and not (l.condition_chunks & l.answer_chunks)
                                                   for l in locs)
        out[kind] = row
    return out


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #

KS = (3, 5, 8, 12, 20, 50)


def retrieval(ranker: str = "hybrid", words: int = cqa.DEFAULT_CHUNK_WORDS, strategy: str = "fixed") -> dict:
    """Per k: recall of answer chunks, condition chunks and condition-only chunks, on evaluation questions."""
    R = load_rankings(ranker, words, strategy)
    out: dict[str, dict] = {}
    cond = cqa.eval_questions(["conditional"])
    unc = cqa.eval_questions(["unconditional"])
    for k in KS:
        ans, cnd, only, all_c, full, lost_given_ans, u_ans = [], [], [], [], [], [], []
        for q in cond:
            g = cqa.locate_gold(q, words=words, strategy=strategy)
            top = set(R[q.id][:k])
            if g.answer_chunks:
                ans.append(len(g.answer_chunks & top) / len(g.answer_chunks))
                if g.answer_chunks <= top:
                    lost_given_ans.append(not g.condition_chunks <= top)
            cnd.append(len(g.condition_chunks & top) / len(g.condition_chunks))
            if g.condition_only_chunks:
                only.append(len(g.condition_only_chunks & top) / len(g.condition_only_chunks))
            all_c.append(g.condition_chunks <= top)
            full.append(g.all_chunks <= top)
        for q in unc:
            g = cqa.locate_gold(q, words=words, strategy=strategy)
            if g.answer_chunks:
                u_ans.append(len(g.answer_chunks & set(R[q.id][:k])) / len(g.answer_chunks))
        out[str(k)] = {"answer_recall": st.fmean(ans), "condition_recall": st.fmean(cnd),
                       "condition_only_recall": st.fmean(only), "all_conditions": st.fmean(all_c),
                       "all_gold": st.fmean(full), "condition_lost_given_answer": st.fmean(lost_given_ans),
                       "n_condition_lost_given_answer": len(lost_given_ans),
                       "unconditional_answer_recall": st.fmean(u_ans), "n_condition_only": len(only)}
    return out


def retrieval_all() -> dict:
    out = {}
    for ranker in RANKERS:
        for words, strategy in ((150, "fixed"), (100, "fixed"), (300, "fixed"), (150, "section")):
            if rankings_path(ranker, words, strategy).exists():
                out[f"{ranker}_{strategy}{words}"] = retrieval(ranker, words, strategy)
    return out


# --------------------------------------------------------------------------- #
# Operator survival (model-free operators; no generation involved)
# --------------------------------------------------------------------------- #

CQA_REDUCERS = ("rr8to3", "rr8to5", "nli", "crs")


def operator_survival() -> dict:
    """For each model-free reducer: how often it changes the top 8, and what share of the gold
    condition chunks and answer chunks that retrieval had found it removes (conditional questions)."""
    from study import operators  # noqa: F401  (registers the reducers)
    from study import ram

    env = systems.Env()
    qs = cqa.eval_questions(["conditional"])
    out: dict[str, dict] = {"cqa": {}, "ramdocs": {}}
    for name in CQA_REDUCERS:
        changed, kept_n, cond_drop, ans_drop, any_cond_lost = [], [], [], [], []
        for q in qs:
            g = env.gold(q)
            top8 = {c.id for c in env.ranked(q)[:8]}
            kept = set(systems.build(name, q, env).chunk_ids)
            changed.append(kept != top8)
            kept_n.append(len(kept))
            pc, pa = g.condition_chunks & top8, g.answer_chunks & top8
            if pc:
                cond_drop.append(len(pc - kept) / len(pc))
                any_cond_lost.append(bool(pc - kept))
            if pa:
                ans_drop.append(len(pa - kept) / len(pa))
        out["cqa"][name] = {"changed": st.fmean(changed), "kept": st.fmean(kept_n),
                            "condition_dropped": st.fmean(cond_drop), "answer_dropped": st.fmean(ans_drop),
                            "any_condition_lost": st.fmean(any_cond_lost), "n_condition": len(cond_drop),
                            "n_answer": len(ans_drop)}
    for name in ("rr3", "nli", "crs", "oracle"):
        out["ramdocs"][name] = ram.survival(name)
    return out


# --------------------------------------------------------------------------- #
# Prompt tuning (tuning set only; gold context)
# --------------------------------------------------------------------------- #

PROMPT_DIRS = {"v1": "tuning_prompt_v1", "v2": "tuning_prompt_v2", "v3": "tuning_prompt_v3", "v4": "tuning"}


def tuning() -> dict:
    """``gold`` on the tuning set under each prompt wording, per model; hosted models on the probe sample."""
    from study.analysis import score_cell, summarise
    from study.probe import probe_questions
    from study.run import RUNS

    probe = {q.id for q in probe_questions()}
    out: dict[str, dict] = {}
    for prompt, d in PROMPT_DIRS.items():
        for path in sorted((RUNS / d).glob("gold__*.jsonl")):
            model = path.stem.split("__")[1]
            sc = score_cell(path)
            if model in ("qwen27b", "oss20b", "oss120b"):
                sc = {k: v for k, v in sc.items() if k in probe}
            row = {}
            for kind in ("conditional", "unconditional"):
                s = summarise([v for v in sc.values() if v.kind == kind])
                row[kind] = {k: s.get(k) for k in ("n", "f1", "f1_cond", "cond_precision", "cond_recall",
                                                    "any_condition", "cond_in_context", "cond_noticed")}
            row["all"] = {k: summarise(list(sc.values())).get(k) for k in ("n", "f1", "f1_cond")}
            out.setdefault(prompt, {})[model] = row
    return out


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Generation: end-to-end cells, the confirmatory family, RAMDocs
# --------------------------------------------------------------------------- #

LOCAL_MODELS = ("qwen7b", "llama8b")
HOSTED_MODELS = ("oss20b", "gemma31b", "nemotron")


def end_to_end() -> dict:
    """Per question set, model and system: the official metrics by stratum, plus the rule-and-exception subset."""
    from study.analysis import by_stratum, score_cell, summarise
    from study.run import RUNS

    opposite = {q.id for q in cqa.questions() if q.kind == "conditional" and q.opposite_outcomes}
    out: dict = {}
    for qset, models in (("eval", LOCAL_MODELS), ("hosted", HOSTED_MODELS)):
        for m in models:
            for path in sorted((RUNS / qset).glob(f"*__{m}.jsonl")):
                scores = score_cell(path)
                if not scores:
                    continue
                row = by_stratum(scores)
                row["opposite"] = summarise([s for q, s in scores.items() if q in opposite])
                out.setdefault(qset, {}).setdefault(m, {})[path.stem.split("__")[0]] = row
    if not out:
        raise FileNotFoundError("no evaluation or hosted cells yet")
    return out


def confirmatory() -> dict:
    from study.confirm import confirmatory as run

    return run()


def ramdocs_results() -> dict:
    """RAMDocs per model and system: strict accuracy, gold recall, wrong-answer rate, overall and with misinformation,
    and each reducer's paired change in strict accuracy against full context (questions are independent here)."""
    from study import ram, ramdocs, stats

    misinfo = {q.id for q in ramdocs.questions() if q.has_misinfo}

    def summ(rs: list[dict]) -> dict:
        if not rs:
            return {"n": 0}
        return {"n": len(rs), "correct": st.fmean(r["correct"] for r in rs),
                "gold_recall": st.fmean(r["gold_recall"] for r in rs), "any_wrong": st.fmean(r["any_wrong"] for r in rs),
                "kept": st.fmean(len(r["kept"]) for r in rs),
                "tokens": st.fmean(r["prompt_tokens"] + r["completion_tokens"] for r in rs),
                "calls": st.fmean(r["calls"] for r in rs)}

    out: dict = {}
    for path in sorted(ram.RUNS.glob("*__*.jsonl")):
        system, m = path.stem.split("__")
        recs = ram.read_cell(path)
        if recs:
            out.setdefault(m, {})[system] = {"cells": recs}
    if not out:
        raise FileNotFoundError("no RAMDocs cells yet")
    for m, systems_ in out.items():
        full = systems_.get("full", {}).get("cells", {})
        for system, d in systems_.items():
            recs = d.pop("cells")
            d["all"] = summ(list(recs.values()))
            d["misinfo"] = summ([r for q, r in recs.items() if q in misinfo])
            d["no_misinfo"] = summ([r for q, r in recs.items() if q not in misinfo])
            if system != "full" and full:
                for name, keep in (("vs_full", None), ("vs_full_misinfo", misinfo)):
                    a = {q: float(r["correct"]) for q, r in recs.items() if keep is None or q in keep}
                    b = {q: float(r["correct"]) for q, r in full.items() if keep is None or q in keep}
                    if set(a) & set(b):
                        d[name] = stats.paired(a, b, {q: i for i, q in enumerate(sorted(set(a) | set(b)))})
    return out


def diagnostics() -> dict:
    """Model-free analyses added in revision: annotation statistics, a decomposition of the generation
    loss, the completion candidate pool's ceiling, and the scorer at every threshold on the evaluation set."""
    from study import qualifier
    from study.analysis import _conditions_in_context
    from study.run import RUNS, read_cell

    idx, env = cqa.by_id(), systems.Env()
    cond_eval = cqa.eval_questions(["conditional"])
    n_c = [len(q.conditions) for q in cond_eval]
    out: dict = {"annotation": {
        "n": len(n_c), "mean_conditions": st.fmean(n_c), "two_or_more": st.fmean(n >= 2 for n in n_c),
        "three_or_more": st.fmean(n >= 3 for n in n_c),
        "multi_answer": st.fmean(len(q.answers) > 1 for q in cond_eval)}}

    # -- where the gold conditions in context end up, and what the spurious conditions are -- #
    gen: dict = {}
    for qset, models in (("eval", LOCAL_MODELS), ("hosted", HOSTED_MODELS)):
        for m in models:
            for s in ("gold", "top8", "gold_verify", "top8_verify"):
                recs = read_cell(RUNS / qset / f"{s}__{m}.jsonl")
                if not recs:
                    continue
                shown = as_cond = as_ev = 0
                spur = spur_ev = n_pred = 0
                for qid, r in recs.items():
                    q = idx[qid]
                    if q.kind != "conditional":
                        continue
                    ctx = _conditions_in_context(r, q, r.get("words", 150), r.get("strategy", "fixed"))
                    cited_c = {c for _, cs in r["answers"] for c in cs}
                    cited_e = set(r.get("evidence", []))
                    shown += len(ctx)
                    as_cond += len(ctx & cited_c)
                    as_ev += len((ctx - cited_c) & cited_e)
                    n_pred += len(cited_c)
                    wrong = cited_c - set(q.conditions)
                    spur += len(wrong)
                    spur_ev += len(wrong & set(q.answer_evidence))
                if shown:
                    gen.setdefault(qset, {}).setdefault(m, {})[s] = {
                        "shown": shown, "as_condition": as_cond / shown, "evidence_only": as_ev / shown,
                        "not_cited": (shown - as_cond - as_ev) / shown,
                        "spurious_share": spur / n_pred if n_pred else float("nan"),
                        "spurious_answer_lines": spur_ev / spur if spur else float("nan")}
    out["generation"] = gen

    # -- the completion candidate pool: can any scorer recover what the top 5 missed? -- #
    missed = in_pool = q_missed = q_all_in = 0
    pool: dict[str, list] = {}
    for q in cond_eval:
        g = env.gold(q)
        top5 = {c.id for c in env.ranked(q)[:qualifier.ANCHOR_K]}
        miss = set(g.condition_chunks) - top5
        pairs = qualifier.candidate_pairs(q, env)
        pool[q.id] = pairs
        cand = {p.candidate for p in pairs}
        if miss:
            q_missed += 1
            missed += len(miss)
            in_pool += len(miss & cand)
            q_all_in += miss <= cand
    out["completion_ceiling"] = {"questions_with_missed": q_missed, "missed_condition_chunks": missed,
                                 "missed_in_pool": in_pool / missed if missed else float("nan"),
                                 "questions_all_missed_in_pool": q_all_in / q_missed if q_missed else float("nan")}
    # -- the scorer at every threshold on the evaluation questions themselves (the best case for it) -- #
    for q in cqa.eval_questions(["unconditional", "unanswerable"]):
        pool[q.id] = qualifier.candidate_pairs(q, env)
    scores = qualifier.load_scores()
    sweep: dict = {}
    for kind in ("trained", "zeroshot"):
        rows = []
        for t in [round(0.05 * i, 2) for i in range(1, 20)]:
            tp = fp = fn = 0
            for qid, pairs in pool.items():
                s = scores[kind].get(qid, {})
                picked = {cid for _, cid in sorted(((v, k) for k, v in s.items() if v >= t), reverse=True)
                          [: qualifier.BUDGET - qualifier.ANCHOR_K]}
                gold = {p.candidate for p in pairs if p.label}
                tp, fp, fn = tp + len(picked & gold), fp + len(picked - gold), fn + len(gold - picked)
            p_ = tp / (tp + fp) if tp + fp else 0.0
            r_ = tp / (tp + fn) if tp + fn else 0.0
            rows.append({"threshold": t, "precision": p_, "recall": r_, "f1": 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0})
        sweep[kind] = {"best": max(rows, key=lambda d: d["f1"]), "rows": rows}
    out["threshold_sweep"] = sweep
    return out


#: revision comparisons: name -> (system a, env a, system b, env b); each is a - b on the same questions
REVISION_PAIRS = {
    "verify_gold": ("gold_verify", "fixed", "gold", "fixed"),
    "verify_top": ("top8_verify", "fixed", "top8", "fixed"),
    "oracle": ("qcoracle", "fixed", "top8", "fixed"),
    "oracle_vs_qc": ("qcoracle", "fixed", "qc", "fixed"),
    "section_top": ("top8", "section", "top8", "fixed"),
    "section_gold": ("gold", "section", "gold", "fixed"),
}


def revision() -> dict:
    """Generation-side and chunking-side checks added in revision (deviation 4): a second-pass condition
    check, completion with a perfect scorer, and section-aware chunks end to end. Exploratory, unadjusted."""
    from study import confirm
    from study.analysis import score_cell, summarise
    from study.revision import SECTION_ENV
    from study.run import cell_path, read_cell

    idx = cqa.by_id()

    def _cited(recs: dict, keys) -> dict:
        """Conditions stated per question, and the share of them that are lines stating the answer."""
        tot = ans = 0
        for k in keys:
            c = {x for _, cs in recs[k]["answers"] for x in cs}
            tot, ans = tot + len(c), ans + len(c & set(idx[k].answer_evidence))
        return {"conditions_per_question": tot / len(keys), "answer_line_share": ans / tot if tot else float("nan")}

    envs = {"fixed": systems.Env(), "section": SECTION_ENV}
    out: dict = {}
    for qset, models in (("eval", LOCAL_MODELS), ("hosted", HOSTED_MODELS)):
        pops = {k: confirm.population(qset, k) for k in ("conditional", "unconditional")}
        for m in models:
            cache: dict = {}

            def cell(system, env):
                key = (system, env)
                if key not in cache:
                    cache[key] = score_cell(cell_path(system, m, qset, envs[env]))
                return cache[key]

            row: dict = {}
            for name, (sa, ea, sb, eb) in REVISION_PAIRS.items():
                a, b = cell(sa, ea), cell(sb, eb)
                if not a or not b:
                    continue
                res: dict = {}
                for pop_name, pop in pops.items():
                    keys = pop & set(a) & set(b)
                    if not keys or len(keys) != len(pop):
                        continue        # a cell still running reports nothing, not a partial result
                    r = confirm.compare({"a": a, "b": b}, "a", "b", frozenset(keys))
                    if r is None:
                        continue
                    r["complete"] = len(keys) == len(pop)
                    sa_sum, sb_sum = summarise([a[k] for k in keys]), summarise([b[k] for k in keys])
                    for tag, s, sys_, env_ in (("a_stats", sa_sum, sa, ea), ("b_stats", sb_sum, sb, eb)):
                        r[tag] = {x: s[x] for x in ("f1_cond", "cond_precision", "cond_recall", "any_condition", "em_cond",
                                                    "cond_in_context") if x in s}
                        r[tag].update(_cited(read_cell(cell_path(sys_, m, qset, envs[env_])), keys))
                    res[pop_name] = r
                if res:
                    row[name] = res
            if row:
                out.setdefault(qset, {})[m] = row
    if not out:
        raise FileNotFoundError("no revision cells yet")
    return out


def providers() -> dict:
    """Which provider served each hosted answer (deviations 1-3), and gpt-oss-20b's gold-context F1c by provider."""
    from collections import Counter

    from study.analysis import score_cell
    from study.run import RUNS, read_cell

    out: dict = {}
    for m in HOSTED_MODELS:
        counts: Counter = Counter()
        for path in sorted((RUNS / "hosted").glob(f"*__{m}.jsonl")):
            counts.update(r.get("served_by", "groq:" + str(r.get("model"))).split(":")[0] for r in read_cell(path).values())
        if counts:
            out[m] = {"counts": dict(counts), "total": sum(counts.values()),
                      "groq": counts.get("groq", 0), "nvidia": counts.get("nvidia", 0) + counts.get("nvidia2", 0)}
    gold = RUNS / "hosted" / "gold__oss20b.jsonl"
    if gold.exists():
        recs, scores = read_cell(gold), score_cell(gold)
        by: dict = {}
        for qid, s in scores.items():
            if s.kind == "conditional":
                prov = recs[qid].get("served_by", "groq").split(":")[0]
                by.setdefault(prov, []).append(s.f1_cond)
        out.setdefault("oss20b", {})["gold_f1c_conditional_by_provider"] = {k: {"n": len(v), "f1_cond": st.fmean(v)}
                                                                          for k, v in by.items()}
    check = RUNS / "provider_check" / "gold__oss20b_nvidia.jsonl"
    if check.exists() and gold.exists():
        a, b = score_cell(gold), score_cell(check)
        keys = sorted(set(a) & set(b))
        ga, gb = read_cell(gold), read_cell(check)
        norm = lambda r: tuple(sorted(x[0].strip().lower() for x in r["answers"]))
        cond = [k for k in keys if a[k].kind == "conditional"]
        from study import stats
        def tally(cell: dict) -> dict:
            rs = [cell[k] for k in keys]
            return {"parse_ok": sum(bool(r.get("ok")) for r in rs), "no_answer": sum(not r["answers"] for r in rs),
                    "conditions": sum(len(cs) for r in rs for _, cs in r["answers"])}

        out.setdefault("oss20b", {})["provider_check"] = {
            "groq_tally": tally(ga), "nvidia_tally": tally(gb),
            "n": len(keys), "same_answers": st.fmean(norm(ga[k]) == norm(gb[k]) for k in keys) if keys else float("nan"),
            "f1c_groq": st.fmean(a[k].f1_cond for k in cond) if cond else float("nan"),
            "f1c_nvidia": st.fmean(b[k].f1_cond for k in cond) if cond else float("nan"), "n_conditional": len(cond),
            "paired": stats.paired({k: b[k].f1_cond for k in cond}, {k: a[k].f1_cond for k in cond},
                                   {k: a[k].doc for k in cond}) if cond else None}
    if not out:
        raise FileNotFoundError("no hosted cells yet")
    return out


def qualifier_section() -> dict:
    """The completion scorer on its own: the tuned threshold, pair-level recovery of missed condition
    chunks on the evaluation questions, threshold-free AUC over every candidate pair, and the
    out-of-distribution check on the project's own corpus (``study.ood``)."""
    from study import qualifier

    th = json.loads(qualifier.THRESHOLD_FILE.read_text(encoding="utf-8"))
    ev = [q.id for q in cqa.eval_questions()]
    env, idx, scores = systems.Env(), cqa.by_id(), qualifier.load_scores()
    out: dict = {"threshold": th}
    for kind in ("trained", "zeroshot"):
        row = qualifier.intrinsic(kind, ev, th[kind])
        pos, neg = [], []
        for qid in ev:
            s = scores[kind].get(qid, {})
            for p in qualifier.candidate_pairs(idx[qid], env):
                if p.candidate in s:
                    (pos if p.label else neg).append(s[p.candidate])
        neg_sorted = sorted(neg)
        import bisect
        wins = sum(bisect.bisect_left(neg_sorted, x) + 0.5 * (bisect.bisect_right(neg_sorted, x) - bisect.bisect_left(neg_sorted, x))
                   for x in pos)
        row.update({"auc": wins / (len(pos) * len(neg)) if pos and neg else float("nan"),
                    "n_pos_pairs": len(pos), "n_neg_pairs": len(neg)})
        out[kind] = row
    ood = qualifier.MODELS / "ood.json"
    if ood.exists():
        out["ood"] = json.loads(ood.read_text(encoding="utf-8"))
        corpus = settings.REPO_ROOT / "benchmark" / "data" / "corpus.jsonl"
        out["ood"]["corpus_size"] = sum(1 for l in corpus.read_text(encoding="utf-8").splitlines() if l.strip())
        for g in ("natural", "probes"):
            d = out["ood"][g]
            d["ci_low"], d["ci_high"] = _hanley_mcneil(d["auc"], d["n_pos"], d["n_neg"])
        out["ood"]["natural_pages"] = _ood_pages()
    return out


def _hanley_mcneil(a: float, n_pos: int, n_neg: int) -> tuple[float, float]:
    """95% interval for an AUC (Hanley and McNeil, 1982)."""
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = math.sqrt((a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / (n_pos * n_neg))
    return a - 1.96 * se, a + 1.96 * se


def _ood_pages() -> int:
    """Distinct source pages behind the scored natural pairs of the transfer corpus."""
    from study.ood import Stratum, V7Label, load_corpus, relabel, stratum_of

    scored = {V7Label.CONDITIONAL_CONFLICT, V7Label.NO_CONFLICT, V7Label.TEMPORAL, V7Label.FACTUAL, V7Label.OPINION}
    pages = {(p.source_url or p.id).split("#")[0]
             for inst in load_corpus() if len(inst.passages) >= 2 and stratum_of(inst) is not Stratum.S5
             and relabel(inst).label in scored for p in inst.passages[:2]}
    return len(pages)


def protocol() -> dict:
    """How close the local generators' inputs came to their context window (8,192 tokens, 768 for output)."""
    from study.run import RUNS, read_cell

    window, budget = 8192, 768
    n = near = 0
    longest = 0
    for path in sorted((RUNS / "eval").glob("*.jsonl")):
        for r in read_cell(path).values():
            pt = int(r.get("prompt_tokens") or 0)
            n, longest = n + 1, max(longest, pt)
            near += pt >= window - budget
    out = {"local_answers": n, "near_window": near, "longest_prompt": longest}
    return out


def _token_f1(a: str, b: str) -> float:
    from collections import Counter

    ta, tb = Counter(re.findall(r"[a-z0-9]+", a.lower())), Counter(re.findall(r"[a-z0-9]+", b.lower()))
    common = sum((ta & tb).values())
    if not common:
        return 0.0
    p, r = common / sum(ta.values()), common / sum(tb.values())
    return 2 * p * r / (p + r)


#: Token-F1 thresholds at which a stated element counts as restating a missed gold condition:
#: 0.5 (a restatement) and 1/3 (a loose bound that also credits neighbouring list items).
AUDIT_THRESHOLDS = {"restate": 0.5, "loose": 1 / 3}


def metric_audit() -> dict:
    """How much of the gold-context condition loss exact element matching could explain.

    A gold condition not cited exactly is credited when the generator stated, as a condition,
    another element whose token F1 against it reaches the threshold (one-to-one, greedy by overlap).
    """
    from study.run import cell_path, read_cell

    idx = cqa.by_id()
    out: dict = {}
    for qset, models in (("eval", ("qwen7b", "llama8b")), ("hosted", ("oss20b", "gemma31b", "nemotron"))):
        for m in models:
            recs = read_cell(cell_path("gold", m, qset, systems.Env()))
            row: dict = {}
            for name, t in AUDIT_THRESHOLDS.items():
                n_gold = exact = extra = 0
                for qid, rec in recs.items():
                    q = idx[qid]
                    if q.kind != "conditional":
                        continue
                    gold = {c for _, cs in q.reference() for c in cs}
                    pred = {c for _, cs in rec["answers"] for c in cs}
                    hit = gold & pred
                    n_gold, exact = n_gold + len(gold), exact + len(hit)
                    pairs = sorted(((_token_f1(p, g), g, p) for g in gold - hit for p in pred - hit), reverse=True)
                    used_g, used_p = set(), set()
                    for s, g, p in pairs:
                        if s < t:
                            break
                        if g not in used_g and p not in used_p:
                            used_g.add(g), used_p.add(p)
                            extra += 1
                row[name] = {"exact_recall": exact / n_gold, "added": extra / n_gold, "recall": (exact + extra) / n_gold}
            out[m] = row
    for name in AUDIT_THRESHOLDS:
        out[f"{name}_added_min"] = min(out[m][name]["added"] for m in out if isinstance(out[m], dict) and name in out[m])
        out[f"{name}_added_max"] = max(out[m][name]["added"] for m in out if isinstance(out[m], dict) and name in out[m])
        out[f"{name}_recall_max"] = max(out[m][name]["recall"] for m in out if isinstance(out[m], dict) and name in out[m])
    return out


SECTIONS: dict[str, Callable[[], dict]] = {
    "dataset": dataset,
    "separation": lambda: {f"{s}{w}": separation(w, s) for w, s in ((150, "fixed"), (100, "fixed"), (70, "fixed"),
                                                                    (300, "fixed"), (150, "section"))},
    "retrieval": retrieval_all,
    "operator_survival": operator_survival,
    "tuning": tuning,
    "end_to_end": end_to_end,
    "confirmatory": confirmatory,
    "ramdocs": ramdocs_results,
    "qualifier": qualifier_section,
    "providers": providers,
    "diagnostics": diagnostics,
    "revision": revision,
    "protocol": protocol,
    "metric_audit": metric_audit,
}
from study import round6 as _round6  # noqa: E402  (sixth review round: deviation 5)

SECTIONS.update(_round6.SECTIONS)
from study import round7 as _round7  # noqa: E402  (journal revision, TCSST-26-797)

SECTIONS.update(_round7.SECTIONS)
from study import round8 as _round8  # noqa: E402  (second round of TCSST-26-797: adaptive chunking)

SECTIONS.update(_round8.SECTIONS)
from study.domains import agreement as _agreement  # noqa: E402  (second round: agreement on every collection)

SECTIONS["domain_agreement"] = _agreement.summary
from study.domains import confirmed_analysis as _confirmed  # noqa: E402  (conditions confirmed by four annotators)

SECTIONS["confirmed_conditions"] = _confirmed.analyse
SECTIONS["agreement_design"] = lambda: {"lines_per_collection": sum(_agreement.N_LINES.values()),
                                        "pairs_per_collection": _agreement.N_PAIRS,
                                        "stage": len(_agreement.STAGE), "transfer": len(_agreement.TRANSFER)}


def build(sections: dict[str, Callable[[], dict]] | None = None) -> dict:
    results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    for name, fn in (sections or SECTIONS).items():
        try:
            results[name] = fn()
        except FileNotFoundError as exc:          # cells not run yet: keep the section out, say so
            print(f"skip {name}: {exc}")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return results


# --------------------------------------------------------------------------- #
# numbers.tex
# --------------------------------------------------------------------------- #


def _get(results: dict, path: str):
    cur = results
    for part in path.split("."):
        cur = cur[part]
    return cur


def pct(x: float, places: int = 1) -> str:
    return f"{100 * x:.{places}f}"


def integer(x) -> str:
    return f"{int(x):,}".replace(",", "{,}")


def one(x: float) -> str:
    return f"{x:.1f}"


def _pts(x: float) -> str:
    """A signed difference in F1 points, with a typographic minus."""
    v = round(100 * x, 1)
    return "0.0" if v == 0 else f"{v:+.1f}".replace("-", "$-$")


def effect(d: dict) -> str:
    """A paired difference: points, 95% interval, and the Holm-adjusted p when the family was complete."""
    p = d.get("p_holm", d["p"])
    pv = "<0.001" if p < 0.001 else f"={p:.3f}"
    lab = r"p_{\mathrm{Holm}}" if "p_holm" in d else "p"
    return f"{_pts(d['diff'])} points (95\% CI {_pts(d['low'])} to {_pts(d['high'])}; ${lab}{pv}$)"


def lower_bound(d: dict) -> str:
    return _pts(d["low"])


#: macro name -> (path into results.json, formatter)
MACROS: dict[str, tuple[str, Callable]] = {
    "nPages": ("dataset.pages", integer),
    "nChunks": ("dataset.chunks", integer),
    "chunkWords": ("dataset.chunk_words", lambda x: f"{x:.0f}"),
    "chunkWordsSection": ("dataset.chunk_words_section", lambda x: f"{x:.0f}"),
    "chunkWordsHundred": ("dataset.chunk_words_100", lambda x: f"{x:.0f}"),
    "chunkWordsThreeHundred": ("dataset.chunk_words_300", lambda x: f"{x:.0f}"),
    "tunNoticedQwen": ("tuning.v4.qwen7b.conditional.cond_noticed", pct),
    "tunNoticedLlama": ("tuning.v4.llama8b.conditional.cond_noticed", pct),
    "tunNoticedBig": ("tuning.v4.qwen27b.conditional.cond_noticed", pct),
    "tunRecallQwen": ("tuning.v4.qwen7b.conditional.cond_recall", pct),
    "tunRecallLlama": ("tuning.v4.llama8b.conditional.cond_recall", pct),
    "tunRecallBig": ("tuning.v4.qwen27b.conditional.cond_recall", pct),
    "tunFcCondQwen": ("tuning.v4.qwen7b.conditional.f1_cond", pct),
    "tunFcCondLlama": ("tuning.v4.llama8b.conditional.f1_cond", pct),
    "tunFcCondBig": ("tuning.v4.qwen27b.conditional.f1_cond", pct),
    "tunAnyCondUncondVOne": ("tuning.v1.qwen7b.unconditional.any_condition", pct),
    "tunAnyCondUncondVOneLlama": ("tuning.v1.llama8b.unconditional.any_condition", pct),
    "nLabelled": ("dataset.labelled_questions", integer),
    "nLabelledCond": ("dataset.labelled_conditional", integer),
    "nTuningPages": ("dataset.tuning_pages", integer),
    "nTuning": ("dataset.tuning", integer),
    "nEval": ("dataset.eval", integer),
    "nEvalPages": ("dataset.eval_pages", integer),
    "nEvalCond": ("dataset.eval_conditional", integer),
    "nEvalUncond": ("dataset.eval_unconditional", integer),
    "nEvalUnans": ("dataset.eval_unanswerable", integer),
    "nEvalOpposite": ("dataset.eval_opposite", integer),
    "nHostedQ": ("dataset.hosted_questions", integer),
    "nHostedCond": ("dataset.hosted_conditional", integer),
    "nHostedUncond": ("dataset.hosted_unconditional", integer),
    "nHostedUnans": ("dataset.hosted_unanswerable", integer),
    "nRamQ": ("dataset.ramdocs_questions", integer),
    "nRamMulti": ("dataset.ramdocs_multi", integer),
    "nRamMisinfo": ("dataset.ramdocs_misinfo", integer),
    "sepCond": ("separation.fixed150.conditional.separated", pct),
    "sepUncond": ("separation.fixed150.unconditional.separated", pct),
    "condOnly": ("separation.fixed150.conditional.condition_only", pct),
    "condApart": ("separation.fixed150.conditional.all_conditions_apart", pct),
    "goldChunksCond": ("separation.fixed150.conditional.mean_gold_chunks", lambda x: f"{x:.2f}"),
    "goldChunksUncond": ("separation.fixed150.unconditional.mean_gold_chunks", lambda x: f"{x:.2f}"),
    "sepCondHundred": ("separation.fixed100.conditional.separated", pct),
    "sepCondThreeHundred": ("separation.fixed300.conditional.separated", pct),
    "sepCondSection": ("separation.section150.conditional.separated", pct),
    "recAnsEight": ("retrieval.hybrid_fixed150.8.answer_recall", pct),
    "recCondEight": ("retrieval.hybrid_fixed150.8.condition_recall", pct),
    "recCondOnlyEight": ("retrieval.hybrid_fixed150.8.condition_only_recall", pct),
    "recAllGoldEight": ("retrieval.hybrid_fixed150.8.all_gold", pct),
    "recLostGivenAnsEight": ("retrieval.hybrid_fixed150.8.condition_lost_given_answer", pct),
    "recUncondAnsEight": ("retrieval.hybrid_fixed150.8.unconditional_answer_recall", pct),
    "nliChanged": ("operator_survival.cqa.nli.changed", pct),
    "nliCondDrop": ("operator_survival.cqa.nli.condition_dropped", pct),
    "nliAnsDrop": ("operator_survival.cqa.nli.answer_dropped", pct),
    "crsChanged": ("operator_survival.cqa.crs.changed", pct),
    "crsCondDrop": ("operator_survival.cqa.crs.condition_dropped", pct),
    "crsAnsDrop": ("operator_survival.cqa.crs.answer_dropped", pct),
    "rrCondDrop": ("operator_survival.cqa.rr8to3.condition_dropped", pct),
    "rrAnsDrop": ("operator_survival.cqa.rr8to3.answer_dropped", pct),
    "nOpCond": ("operator_survival.cqa.nli.n_condition", integer),
    "ramRrCorrect": ("operator_survival.ramdocs.rr3.correct", pct),
    "ramRrMisinfo": ("operator_survival.ramdocs.rr3.misinfo", pct),
    "ramRrNoise": ("operator_survival.ramdocs.rr3.noise", pct),
    "ramNliCorrect": ("operator_survival.ramdocs.nli.correct", pct),
    "ramNliMisinfo": ("operator_survival.ramdocs.nli.misinfo", pct),
    "ramCrsCorrect": ("operator_survival.ramdocs.crs.correct", pct),
    "ramCrsMisinfo": ("operator_survival.ramdocs.crs.misinfo", pct),
    # -- generation results (study.confirm, end_to_end, qualifier) -- #
    "unansTopQwen": ("end_to_end.eval.qwen7b.top8.unanswerable.no_answer", pct),
    "unansClosedQwen": ("end_to_end.eval.qwen7b.closed.unanswerable.no_answer", pct),
    "unansPageQwen": ("end_to_end.eval.qwen7b.page.unanswerable.no_answer", pct),
    "emcGoldQwen": ("end_to_end.eval.qwen7b.gold.conditional.em_cond", pct),
    "emcTopQwen": ("end_to_end.eval.qwen7b.top8.conditional.em_cond", pct),
    "unansTopLlama": ("end_to_end.eval.llama8b.top8.unanswerable.no_answer", pct),
    "unansClosedLlama": ("end_to_end.eval.llama8b.closed.unanswerable.no_answer", pct),
    "unansPageLlama": ("end_to_end.eval.llama8b.page.unanswerable.no_answer", pct),
    "emcGoldLlama": ("end_to_end.eval.llama8b.gold.conditional.em_cond", pct),
    "emcTopLlama": ("end_to_end.eval.llama8b.top8.conditional.em_cond", pct),
    "condOnlySeventy": ("separation.fixed70.conditional.condition_only", pct),
    "condOnlySection": ("separation.section150.conditional.condition_only", pct),
    "recCondEightSection": ("retrieval.hybrid_section150.8.condition_recall", pct),
    "recCondOnlyEightSection": ("retrieval.hybrid_section150.8.condition_only_recall", pct),
    "recAllGoldEightSection": ("retrieval.hybrid_section150.8.all_gold", pct),
    "recAllCondEight": ("retrieval.hybrid_fixed150.8.all_conditions", pct),
    "recCondEightDense": ("retrieval.dense_fixed150.8.condition_recall", pct),
    "recCondEightBm": ("retrieval.bm25_fixed150.8.condition_recall", pct),
    "annMeanCond": ("diagnostics.annotation.mean_conditions", lambda x: f'{x:.2f}'),
    "annTwoPlus": ("diagnostics.annotation.two_or_more", pct),
    "annMultiAnswer": ("diagnostics.annotation.multi_answer", pct),
    "nOodCorpus": ("qualifier.ood.corpus_size", integer),
    "ceilMissedInPool": ("diagnostics.completion_ceiling.missed_in_pool", pct),
    "ceilQuestionsMissed": ("diagnostics.completion_ceiling.questions_with_missed", integer),
    "sweepBestTrained": ("diagnostics.threshold_sweep.trained.best.f1", lambda x: f'{x:.2f}'),
    "sweepBestZero": ("diagnostics.threshold_sweep.zeroshot.best.f1", lambda x: f'{x:.2f}'),
    "sepCondSeventy": ("separation.fixed70.conditional.separated", pct),
    "chunkWordsSeventy": ("dataset.chunk_words_70", lambda x: f'{x:.0f}'),
    "decGoldAsCondQwen": ("diagnostics.generation.eval.qwen7b.gold.as_condition", pct),
    "decGoldEvOnlyQwen": ("diagnostics.generation.eval.qwen7b.gold.evidence_only", pct),
    "decGoldNotCitedQwen": ("diagnostics.generation.eval.qwen7b.gold.not_cited", pct),
    "decGoldSpurQwen": ("diagnostics.generation.eval.qwen7b.gold.spurious_share", pct),
    "decGoldSpurAnsQwen": ("diagnostics.generation.eval.qwen7b.gold.spurious_answer_lines", pct),
    "decTopAsCondQwen": ("diagnostics.generation.eval.qwen7b.top8.as_condition", pct),
    "decTopEvOnlyQwen": ("diagnostics.generation.eval.qwen7b.top8.evidence_only", pct),
    "decTopNotCitedQwen": ("diagnostics.generation.eval.qwen7b.top8.not_cited", pct),
    "decTopSpurQwen": ("diagnostics.generation.eval.qwen7b.top8.spurious_share", pct),
    "decTopSpurAnsQwen": ("diagnostics.generation.eval.qwen7b.top8.spurious_answer_lines", pct),
    "decGoldAsCondLlama": ("diagnostics.generation.eval.llama8b.gold.as_condition", pct),
    "decGoldEvOnlyLlama": ("diagnostics.generation.eval.llama8b.gold.evidence_only", pct),
    "decGoldNotCitedLlama": ("diagnostics.generation.eval.llama8b.gold.not_cited", pct),
    "decGoldSpurLlama": ("diagnostics.generation.eval.llama8b.gold.spurious_share", pct),
    "decGoldSpurAnsLlama": ("diagnostics.generation.eval.llama8b.gold.spurious_answer_lines", pct),
    "decTopAsCondLlama": ("diagnostics.generation.eval.llama8b.top8.as_condition", pct),
    "decTopEvOnlyLlama": ("diagnostics.generation.eval.llama8b.top8.evidence_only", pct),
    "decTopNotCitedLlama": ("diagnostics.generation.eval.llama8b.top8.not_cited", pct),
    "decTopSpurLlama": ("diagnostics.generation.eval.llama8b.top8.spurious_share", pct),
    "decTopSpurAnsLlama": ("diagnostics.generation.eval.llama8b.top8.spurious_answer_lines", pct),
    "decGoldAsCondOss": ("diagnostics.generation.hosted.oss20b.gold.as_condition", pct),
    "decGoldEvOnlyOss": ("diagnostics.generation.hosted.oss20b.gold.evidence_only", pct),
    "decGoldNotCitedOss": ("diagnostics.generation.hosted.oss20b.gold.not_cited", pct),
    "decGoldSpurOss": ("diagnostics.generation.hosted.oss20b.gold.spurious_share", pct),
    "decGoldSpurAnsOss": ("diagnostics.generation.hosted.oss20b.gold.spurious_answer_lines", pct),
    "decTopAsCondOss": ("diagnostics.generation.hosted.oss20b.top8.as_condition", pct),
    "decTopEvOnlyOss": ("diagnostics.generation.hosted.oss20b.top8.evidence_only", pct),
    "decTopNotCitedOss": ("diagnostics.generation.hosted.oss20b.top8.not_cited", pct),
    "decTopSpurOss": ("diagnostics.generation.hosted.oss20b.top8.spurious_share", pct),
    "decTopSpurAnsOss": ("diagnostics.generation.hosted.oss20b.top8.spurious_answer_lines", pct),
    "decGoldAsCondGemma": ("diagnostics.generation.hosted.gemma31b.gold.as_condition", pct),
    "decGoldEvOnlyGemma": ("diagnostics.generation.hosted.gemma31b.gold.evidence_only", pct),
    "decGoldNotCitedGemma": ("diagnostics.generation.hosted.gemma31b.gold.not_cited", pct),
    "decGoldSpurGemma": ("diagnostics.generation.hosted.gemma31b.gold.spurious_share", pct),
    "decGoldSpurAnsGemma": ("diagnostics.generation.hosted.gemma31b.gold.spurious_answer_lines", pct),
    "decTopAsCondGemma": ("diagnostics.generation.hosted.gemma31b.top8.as_condition", pct),
    "decTopEvOnlyGemma": ("diagnostics.generation.hosted.gemma31b.top8.evidence_only", pct),
    "decTopNotCitedGemma": ("diagnostics.generation.hosted.gemma31b.top8.not_cited", pct),
    "decTopSpurGemma": ("diagnostics.generation.hosted.gemma31b.top8.spurious_share", pct),
    "decTopSpurAnsGemma": ("diagnostics.generation.hosted.gemma31b.top8.spurious_answer_lines", pct),
    "decGoldAsCondNemo": ("diagnostics.generation.hosted.nemotron.gold.as_condition", pct),
    "decGoldEvOnlyNemo": ("diagnostics.generation.hosted.nemotron.gold.evidence_only", pct),
    "decGoldNotCitedNemo": ("diagnostics.generation.hosted.nemotron.gold.not_cited", pct),
    "decGoldSpurNemo": ("diagnostics.generation.hosted.nemotron.gold.spurious_share", pct),
    "decGoldSpurAnsNemo": ("diagnostics.generation.hosted.nemotron.gold.spurious_answer_lines", pct),
    "decTopAsCondNemo": ("diagnostics.generation.hosted.nemotron.top8.as_condition", pct),
    "decTopEvOnlyNemo": ("diagnostics.generation.hosted.nemotron.top8.evidence_only", pct),
    "decTopNotCitedNemo": ("diagnostics.generation.hosted.nemotron.top8.not_cited", pct),
    "decTopSpurNemo": ("diagnostics.generation.hosted.nemotron.top8.spurious_share", pct),
    "decTopSpurAnsNemo": ("diagnostics.generation.hosted.nemotron.top8.spurious_answer_lines", pct),
    "ramOracleEffAllQwen": ("ramdocs.qwen7b.oracle.vs_full", effect),
    "ramRerankEffAllQwen": ("ramdocs.qwen7b.rr3.vs_full", effect),
    "ramNliEffAllQwen": ("ramdocs.qwen7b.nli.vs_full", effect),
    "ramCrsEffAllQwen": ("ramdocs.qwen7b.crs.vs_full", effect),
    "ramSelectEffAllQwen": ("ramdocs.qwen7b.select.vs_full", effect),
    "ramGradeEffAllQwen": ("ramdocs.qwen7b.grade.vs_full", effect),
    "ramOracleEffAllLlama": ("ramdocs.llama8b.oracle.vs_full", effect),
    "ramRerankEffAllLlama": ("ramdocs.llama8b.rr3.vs_full", effect),
    "ramNliEffAllLlama": ("ramdocs.llama8b.nli.vs_full", effect),
    "ramCrsEffAllLlama": ("ramdocs.llama8b.crs.vs_full", effect),
    "ramSelectEffAllLlama": ("ramdocs.llama8b.select.vs_full", effect),
    "ramGradeEffAllLlama": ("ramdocs.llama8b.grade.vs_full", effect),
    "nCondOnlyEval": ("confirmatory.qwen7b.family.C2.population", integer),
    "fcClosedUncondQwen": ("end_to_end.eval.qwen7b.closed.unconditional.f1_cond", pct),
    "anyCondTopUncondQwen": ("end_to_end.eval.qwen7b.top8.unconditional.any_condition", pct),
    "fcSelectQwen": ("end_to_end.eval.qwen7b.select.conditional.f1_cond", pct),
    "fcGoldUncondQwen": ("end_to_end.eval.qwen7b.gold.unconditional.f1_cond", pct),
    "eSevenQwen": ("confirmatory.qwen7b.exploratory.E7", effect),
    "eSixQwen": ("confirmatory.qwen7b.exploratory.E6", effect),
    "nOppositeQwen": ("confirmatory.qwen7b.exploratory.E6.population", integer),
    "fcClosedUncondLlama": ("end_to_end.eval.llama8b.closed.unconditional.f1_cond", pct),
    "anyCondTopUncondLlama": ("end_to_end.eval.llama8b.top8.unconditional.any_condition", pct),
    "fcSelectLlama": ("end_to_end.eval.llama8b.select.conditional.f1_cond", pct),
    "fcGoldUncondLlama": ("end_to_end.eval.llama8b.gold.unconditional.f1_cond", pct),
    "eSevenLlama": ("confirmatory.llama8b.exploratory.E7", effect),
    "eSixLlama": ("confirmatory.llama8b.exploratory.E6", effect),
    "nOppositeLlama": ("confirmatory.llama8b.exploratory.E6.population", integer),
    "hServedGroqOss": ("providers.oss20b.groq", integer),
    "hServedNvidiaOss": ("providers.oss20b.nvidia", integer),
    "hServedTotalOss": ("providers.oss20b.total", integer),
    "hCondOnlyN": ("confirmatory.gemma31b.family.C2.population", integer),
    "hCEightOss": ("confirmatory.oss20b.C8", effect),
    "hCEightGemma": ("confirmatory.gemma31b.C8", effect),
    "hCEightNemo": ("confirmatory.nemotron.C8", effect),
    "ramFullAccQwen": ("ramdocs.qwen7b.full.all.correct", pct),
    "ramFullMiQwen": ("ramdocs.qwen7b.full.misinfo.correct", pct),
    "ramFullWrongQwen": ("ramdocs.qwen7b.full.misinfo.any_wrong", pct),
    "ramOracleAccQwen": ("ramdocs.qwen7b.oracle.all.correct", pct),
    "ramOracleMiQwen": ("ramdocs.qwen7b.oracle.misinfo.correct", pct),
    "ramOracleWrongQwen": ("ramdocs.qwen7b.oracle.misinfo.any_wrong", pct),
    "ramOracleEffQwen": ("ramdocs.qwen7b.oracle.vs_full_misinfo", effect),
    "ramRerankAccQwen": ("ramdocs.qwen7b.rr3.all.correct", pct),
    "ramRerankMiQwen": ("ramdocs.qwen7b.rr3.misinfo.correct", pct),
    "ramRerankWrongQwen": ("ramdocs.qwen7b.rr3.misinfo.any_wrong", pct),
    "ramRerankEffQwen": ("ramdocs.qwen7b.rr3.vs_full_misinfo", effect),
    "ramNliAccQwen": ("ramdocs.qwen7b.nli.all.correct", pct),
    "ramNliMiQwen": ("ramdocs.qwen7b.nli.misinfo.correct", pct),
    "ramNliWrongQwen": ("ramdocs.qwen7b.nli.misinfo.any_wrong", pct),
    "ramNliEffQwen": ("ramdocs.qwen7b.nli.vs_full_misinfo", effect),
    "ramCrsAccQwen": ("ramdocs.qwen7b.crs.all.correct", pct),
    "ramCrsMiQwen": ("ramdocs.qwen7b.crs.misinfo.correct", pct),
    "ramCrsWrongQwen": ("ramdocs.qwen7b.crs.misinfo.any_wrong", pct),
    "ramCrsEffQwen": ("ramdocs.qwen7b.crs.vs_full_misinfo", effect),
    "ramSelectAccQwen": ("ramdocs.qwen7b.select.all.correct", pct),
    "ramSelectMiQwen": ("ramdocs.qwen7b.select.misinfo.correct", pct),
    "ramSelectWrongQwen": ("ramdocs.qwen7b.select.misinfo.any_wrong", pct),
    "ramSelectEffQwen": ("ramdocs.qwen7b.select.vs_full_misinfo", effect),
    "ramGradeAccQwen": ("ramdocs.qwen7b.grade.all.correct", pct),
    "ramGradeMiQwen": ("ramdocs.qwen7b.grade.misinfo.correct", pct),
    "ramGradeWrongQwen": ("ramdocs.qwen7b.grade.misinfo.any_wrong", pct),
    "ramGradeEffQwen": ("ramdocs.qwen7b.grade.vs_full_misinfo", effect),
    "ramFullAccLlama": ("ramdocs.llama8b.full.all.correct", pct),
    "ramFullMiLlama": ("ramdocs.llama8b.full.misinfo.correct", pct),
    "ramFullWrongLlama": ("ramdocs.llama8b.full.misinfo.any_wrong", pct),
    "ramOracleAccLlama": ("ramdocs.llama8b.oracle.all.correct", pct),
    "ramOracleMiLlama": ("ramdocs.llama8b.oracle.misinfo.correct", pct),
    "ramOracleWrongLlama": ("ramdocs.llama8b.oracle.misinfo.any_wrong", pct),
    "ramOracleEffLlama": ("ramdocs.llama8b.oracle.vs_full_misinfo", effect),
    "ramRerankAccLlama": ("ramdocs.llama8b.rr3.all.correct", pct),
    "ramRerankMiLlama": ("ramdocs.llama8b.rr3.misinfo.correct", pct),
    "ramRerankWrongLlama": ("ramdocs.llama8b.rr3.misinfo.any_wrong", pct),
    "ramRerankEffLlama": ("ramdocs.llama8b.rr3.vs_full_misinfo", effect),
    "ramNliAccLlama": ("ramdocs.llama8b.nli.all.correct", pct),
    "ramNliMiLlama": ("ramdocs.llama8b.nli.misinfo.correct", pct),
    "ramNliWrongLlama": ("ramdocs.llama8b.nli.misinfo.any_wrong", pct),
    "ramNliEffLlama": ("ramdocs.llama8b.nli.vs_full_misinfo", effect),
    "ramCrsAccLlama": ("ramdocs.llama8b.crs.all.correct", pct),
    "ramCrsMiLlama": ("ramdocs.llama8b.crs.misinfo.correct", pct),
    "ramCrsWrongLlama": ("ramdocs.llama8b.crs.misinfo.any_wrong", pct),
    "ramCrsEffLlama": ("ramdocs.llama8b.crs.vs_full_misinfo", effect),
    "ramSelectAccLlama": ("ramdocs.llama8b.select.all.correct", pct),
    "ramSelectMiLlama": ("ramdocs.llama8b.select.misinfo.correct", pct),
    "ramSelectWrongLlama": ("ramdocs.llama8b.select.misinfo.any_wrong", pct),
    "ramSelectEffLlama": ("ramdocs.llama8b.select.vs_full_misinfo", effect),
    "ramGradeAccLlama": ("ramdocs.llama8b.grade.all.correct", pct),
    "ramGradeMiLlama": ("ramdocs.llama8b.grade.misinfo.correct", pct),
    "ramGradeWrongLlama": ("ramdocs.llama8b.grade.misinfo.any_wrong", pct),
    "ramGradeEffLlama": ("ramdocs.llama8b.grade.vs_full_misinfo", effect),
    "fcGoldQwen": ("end_to_end.eval.qwen7b.gold.conditional.f1_cond", pct),
    "fcNoCondElQwen": ("end_to_end.eval.qwen7b.gold_nocondel.conditional.f1_cond", pct),
    "fcPadQwen": ("end_to_end.eval.qwen7b.goldpad8.conditional.f1_cond", pct),
    "fcTopQwen": ("end_to_end.eval.qwen7b.top8.conditional.f1_cond", pct),
    "fcClosedQwen": ("end_to_end.eval.qwen7b.closed.conditional.f1_cond", pct),
    "fcRerankQwen": ("end_to_end.eval.qwen7b.rr8to3.conditional.f1_cond", pct),
    "fcNliQwen": ("end_to_end.eval.qwen7b.nli.conditional.f1_cond", pct),
    "fcCrsQwen": ("end_to_end.eval.qwen7b.crs.conditional.f1_cond", pct),
    "fcQcQwen": ("end_to_end.eval.qwen7b.qc.conditional.f1_cond", pct),
    "fcAdjQwen": ("end_to_end.eval.qwen7b.adj.conditional.f1_cond", pct),
    "fcPageQwen": ("end_to_end.eval.qwen7b.page.conditional.f1_cond", pct),
    "noticedGoldQwen": ("end_to_end.eval.qwen7b.gold.conditional.cond_noticed", pct),
    "recallGoldQwen": ("end_to_end.eval.qwen7b.gold.conditional.cond_recall", pct),
    "noticedTopQwen": ("end_to_end.eval.qwen7b.top8.conditional.cond_noticed", pct),
    "fcTopUncondQwen": ("end_to_end.eval.qwen7b.top8.unconditional.f1_cond", pct),
    "fcQcUncondQwen": ("end_to_end.eval.qwen7b.qc.unconditional.f1_cond", pct),
    "cOneQwen": ("confirmatory.qwen7b.family.C1", effect),
    "cTwoQwen": ("confirmatory.qwen7b.family.C2", effect),
    "cThreeQwen": ("confirmatory.qwen7b.family.C3", effect),
    "cFourQwen": ("confirmatory.qwen7b.family.C4", effect),
    "cFiveQwen": ("confirmatory.qwen7b.family.C5", effect),
    "cSixQwen": ("confirmatory.qwen7b.family.C6", effect),
    "cSevenQwen": ("confirmatory.qwen7b.family.C7", effect),
    "cEightQwen": ("confirmatory.qwen7b.C8", effect),
    "cEightLowQwen": ("confirmatory.qwen7b.C8", lower_bound),
    "fcGoldLlama": ("end_to_end.eval.llama8b.gold.conditional.f1_cond", pct),
    "fcNoCondElLlama": ("end_to_end.eval.llama8b.gold_nocondel.conditional.f1_cond", pct),
    "fcPadLlama": ("end_to_end.eval.llama8b.goldpad8.conditional.f1_cond", pct),
    "fcTopLlama": ("end_to_end.eval.llama8b.top8.conditional.f1_cond", pct),
    "fcClosedLlama": ("end_to_end.eval.llama8b.closed.conditional.f1_cond", pct),
    "fcRerankLlama": ("end_to_end.eval.llama8b.rr8to3.conditional.f1_cond", pct),
    "fcNliLlama": ("end_to_end.eval.llama8b.nli.conditional.f1_cond", pct),
    "fcCrsLlama": ("end_to_end.eval.llama8b.crs.conditional.f1_cond", pct),
    "fcQcLlama": ("end_to_end.eval.llama8b.qc.conditional.f1_cond", pct),
    "fcAdjLlama": ("end_to_end.eval.llama8b.adj.conditional.f1_cond", pct),
    "fcPageLlama": ("end_to_end.eval.llama8b.page.conditional.f1_cond", pct),
    "noticedGoldLlama": ("end_to_end.eval.llama8b.gold.conditional.cond_noticed", pct),
    "recallGoldLlama": ("end_to_end.eval.llama8b.gold.conditional.cond_recall", pct),
    "noticedTopLlama": ("end_to_end.eval.llama8b.top8.conditional.cond_noticed", pct),
    "fcTopUncondLlama": ("end_to_end.eval.llama8b.top8.unconditional.f1_cond", pct),
    "fcQcUncondLlama": ("end_to_end.eval.llama8b.qc.unconditional.f1_cond", pct),
    "cOneLlama": ("confirmatory.llama8b.family.C1", effect),
    "cTwoLlama": ("confirmatory.llama8b.family.C2", effect),
    "cThreeLlama": ("confirmatory.llama8b.family.C3", effect),
    "cFourLlama": ("confirmatory.llama8b.family.C4", effect),
    "cFiveLlama": ("confirmatory.llama8b.family.C5", effect),
    "cSixLlama": ("confirmatory.llama8b.family.C6", effect),
    "cSevenLlama": ("confirmatory.llama8b.family.C7", effect),
    "cEightLlama": ("confirmatory.llama8b.C8", effect),
    "cEightLowLlama": ("confirmatory.llama8b.C8", lower_bound),
    "hGoldOss": ("end_to_end.hosted.oss20b.gold.conditional.f1_cond", pct),
    "hNoCondChkOss": ("end_to_end.hosted.oss20b.gold_nocondchk.conditional.f1_cond", pct),
    "hTopOss": ("end_to_end.hosted.oss20b.top8.conditional.f1_cond", pct),
    "hQcOss": ("end_to_end.hosted.oss20b.qc.conditional.f1_cond", pct),
    "hNoticedOss": ("end_to_end.hosted.oss20b.gold.conditional.cond_noticed", pct),
    "hRecallOss": ("end_to_end.hosted.oss20b.gold.conditional.cond_recall", pct),
    "hCTwoOss": ("confirmatory.oss20b.family.C2", effect),
    "hCSevenOss": ("confirmatory.oss20b.family.C7", effect),
    "hEOneOss": ("confirmatory.oss20b.exploratory.E1", effect),
    "hGoldGemma": ("end_to_end.hosted.gemma31b.gold.conditional.f1_cond", pct),
    "hNoCondChkGemma": ("end_to_end.hosted.gemma31b.gold_nocondchk.conditional.f1_cond", pct),
    "hTopGemma": ("end_to_end.hosted.gemma31b.top8.conditional.f1_cond", pct),
    "hQcGemma": ("end_to_end.hosted.gemma31b.qc.conditional.f1_cond", pct),
    "hNoticedGemma": ("end_to_end.hosted.gemma31b.gold.conditional.cond_noticed", pct),
    "hRecallGemma": ("end_to_end.hosted.gemma31b.gold.conditional.cond_recall", pct),
    "hCTwoGemma": ("confirmatory.gemma31b.family.C2", effect),
    "hCSevenGemma": ("confirmatory.gemma31b.family.C7", effect),
    "hEOneGemma": ("confirmatory.gemma31b.exploratory.E1", effect),
    "hGoldNemo": ("end_to_end.hosted.nemotron.gold.conditional.f1_cond", pct),
    "hNoCondChkNemo": ("end_to_end.hosted.nemotron.gold_nocondchk.conditional.f1_cond", pct),
    "hTopNemo": ("end_to_end.hosted.nemotron.top8.conditional.f1_cond", pct),
    "hQcNemo": ("end_to_end.hosted.nemotron.qc.conditional.f1_cond", pct),
    "hNoticedNemo": ("end_to_end.hosted.nemotron.gold.conditional.cond_noticed", pct),
    "hRecallNemo": ("end_to_end.hosted.nemotron.gold.conditional.cond_recall", pct),
    "hCTwoNemo": ("confirmatory.nemotron.family.C2", effect),
    "hCSevenNemo": ("confirmatory.nemotron.family.C7", effect),
    "hEOneNemo": ("confirmatory.nemotron.exploratory.E1", effect),
    "hCTwoQwenSame": ("confirmatory.qwen7b.on_hosted.C2", effect),
    "hCTwoLlamaSame": ("confirmatory.llama8b.on_hosted.C2", effect),
    "hEOneQwenSame": ("confirmatory.qwen7b.on_hosted.E1", effect),
    "hEOneLlamaSame": ("confirmatory.llama8b.on_hosted.E1", effect),
    "qAucTrained": ("qualifier.trained.auc", lambda x: f'{x:.2f}'),
    "qPrecTrained": ("qualifier.trained.precision", pct),
    "qRecTrained": ("qualifier.trained.recall", pct),
    "qAddedTrained": ("qualifier.trained.added_per_q", lambda x: f'{x:.2f}'),
    "qAucZero": ("qualifier.zeroshot.auc", lambda x: f'{x:.2f}'),
    "qPrecZero": ("qualifier.zeroshot.precision", pct),
    "qRecZero": ("qualifier.zeroshot.recall", pct),
    "qAddedZero": ("qualifier.zeroshot.added_per_q", lambda x: f'{x:.2f}'),
    "qPosPairs": ("qualifier.trained.n_pos_pairs", integer),
    "qNegPairs": ("qualifier.trained.n_neg_pairs", integer),
    "oodAucNatural": ("qualifier.ood.natural.auc", lambda x: f'{x:.2f}'),
    "oodAucProbes": ("qualifier.ood.probes.auc", lambda x: f'{x:.2f}'),
    "oodPosNatural": ("qualifier.ood.natural.n_pos", integer),
    "oodNegNatural": ("qualifier.ood.natural.n_neg", integer),
}


def short_effect(d: dict) -> str:
    """The point estimate alone, for prose next to a table that gives the interval."""
    return f"{_pts(d['diff'])} points"


#: provider check: gpt-oss-20b re-run on NVIDIA for the questions Groq answered with gold context
MACROS.update({
    "provN": ("providers.oss20b.provider_check.n", integer),
    "provNCond": ("providers.oss20b.provider_check.n_conditional", integer),
    "provSame": ("providers.oss20b.provider_check.same_answers", pct),
    "provGroq": ("providers.oss20b.provider_check.f1c_groq", pct),
    "provNvidia": ("providers.oss20b.provider_check.f1c_nvidia", pct),
    "provDiff": ("providers.oss20b.provider_check.paired", effect),
    "provParseGroq": ("providers.oss20b.provider_check.groq_tally.parse_ok", integer),
    "provParseNvidia": ("providers.oss20b.provider_check.nvidia_tally.parse_ok", integer),
    "provNoAnsGroq": ("providers.oss20b.provider_check.groq_tally.no_answer", integer),
    "provNoAnsNvidia": ("providers.oss20b.provider_check.nvidia_tally.no_answer", integer),
    "provCondGroq": ("providers.oss20b.provider_check.groq_tally.conditions", integer),
    "provCondNvidia": ("providers.oss20b.provider_check.nvidia_tally.conditions", integer),
    "oodAucNaturalLow": ("qualifier.ood.natural.ci_low", lambda x: f"{x:.2f}"),
    "oodAucNaturalHigh": ("qualifier.ood.natural.ci_high", lambda x: f"{x:.2f}"),
    "oodAucProbesLow": ("qualifier.ood.probes.ci_low", lambda x: f"{x:.2f}"),
    "oodAucProbesHigh": ("qualifier.ood.probes.ci_high", lambda x: f"{x:.2f}"),
    "oodNaturalPages": ("qualifier.ood.natural_pages", integer),
    "nLocalAnswers": ("protocol.local_answers", integer),
    "nNearWindow": ("protocol.near_window", integer),
    "auditRestateMin": ("metric_audit.restate_added_min", pct),
    "auditRestateMax": ("metric_audit.restate_added_max", pct),
    "auditLooseMax": ("metric_audit.loose_added_max", pct),
    "auditLooseRecallMax": ("metric_audit.loose_recall_max", pct),
})

#: revision comparisons, per model: rev<Pair><Population><Model>, plus the condition statistics behind them
_REV_MODELS = {"eval": {"qwen7b": "Qwen", "llama8b": "Llama"}, "hosted": {"gemma31b": "Gemma", "nemotron": "Nemo"}}
_REV_PAIRS = {"verify_gold": "VerGold", "verify_top": "VerTop", "oracle": "Oracle", "oracle_vs_qc": "OracleQc",
              "section_top": "SecTop", "section_gold": "SecGold"}
for _qs, _ms in _REV_MODELS.items():
    for _m, _mn in _ms.items():
        for _pair, _pn in _REV_PAIRS.items():
            for _pop, _popn in (("conditional", "Cond"), ("unconditional", "Uncond")):
                _base = f"revision.{_qs}.{_m}.{_pair}.{_pop}"
                MACROS[f"rev{_pn}{_popn}{_mn}"] = (_base, effect)
                MACROS[f"rev{_pn}{_popn}{_mn}Pt"] = (_base, short_effect)
                for _side, _sn in (("a_stats", ""), ("b_stats", "Base")):
                    for _stat, _st in (("f1_cond", "Fc"), ("cond_recall", "Recall"), ("cond_precision", "Prec"),
                                       ("any_condition", "Any"), ("cond_in_context", "Ctx")):
                        if _pop == "unconditional" and _stat in ("cond_recall", "cond_precision", "cond_in_context"):
                            continue
                        MACROS[f"rev{_pn}{_popn}{_mn}{_st}{_sn}"] = (f"{_base}.{_side}.{_stat}", pct)
                    MACROS[f"rev{_pn}{_popn}{_mn}AnsLine{_sn}"] = (f"{_base}.{_side}.answer_line_share", pct)
                    MACROS[f"rev{_pn}{_popn}{_mn}PerQ{_sn}"] = (f"{_base}.{_side}.conditions_per_question", one)


#: Sixth review round (deviation 5): prompts, retrieval designs, clean threshold, semantic matching.
_PR_MODELS = {"qwen7b": "Qwen", "llama8b": "Llama", "nemotron": "Nemo"}
_PR_PROMPTS = {"v4": "VFour", "extract": "Extract", "pairing": "Pairing", "coc": "Coc", "applicability": "Applic",
               "evidence": "Evidence"}
for _m, _mn in _PR_MODELS.items():
    for _p_, _pn in _PR_PROMPTS.items():
        _b = f"prompt_robustness.{_m}.{_p_}"
        MACROS[f"prRecall{_mn}{_pn}"] = (f"{_b}.conditional.cond_recall", pct)
        MACROS[f"prPrec{_mn}{_pn}"] = (f"{_b}.conditional.cond_precision", pct)
        MACROS[f"prAny{_mn}{_pn}"] = (f"{_b}.unconditional.any_condition", pct)
        MACROS[f"prFcCond{_mn}{_pn}"] = (f"{_b}.conditional.f1_cond", pct)
        MACROS[f"prFcUncond{_mn}{_pn}"] = (f"{_b}.unconditional.f1_cond", pct)
        MACROS[f"prFcAll{_mn}{_pn}"] = (f"{_b}.all.f1_cond", pct)
        MACROS[f"prCTwo{_mn}{_pn}"] = (f"{_b}.c2", short_effect)
        if _p_ != "v4":
            MACROS[f"prVsCond{_mn}{_pn}"] = (f"{_b}.vs_v4_conditional", short_effect)
            MACROS[f"prVsUncond{_mn}{_pn}"] = (f"{_b}.vs_v4_unconditional", short_effect)
MACROS.update({
    "prMaxRecall": ("prompt_robustness.max_recall", pct),
    "prMinRecall": ("prompt_robustness.min_recall", pct),
    "prMaxAny": ("prompt_robustness.max_any_uncond", pct),
    "prMinAny": ("prompt_robustness.min_any_uncond", pct),
    "prCTwoPos": ("prompt_robustness.c2_positive", integer),
    "prCTwoN": ("prompt_robustness.c2_n", integer),
    "blCondMin": ("baselines.conditional_min", lambda x: f"{100 * x:+.1f}".replace("-", "$-$")),
    "blCondMax": ("baselines.conditional_max", lambda x: f"{100 * x:+.1f}".replace("-", "$-$")),
    "blCondNSig": ("baselines.conditional_n_sig", integer),
    "blUncondNSig": ("baselines.unconditional_n_sig", integer),
    "blNRuns": ("baselines.conditional_n", integer),
    "tunFcUncondVTwo": ("tuning.v2.qwen7b.unconditional.f1_cond", pct),
    "tunFcCondVTwo": ("tuning.v2.qwen7b.conditional.f1_cond", pct),
    "tunAnyCondUncondVTwo": ("tuning.v2.qwen7b.unconditional.any_condition", pct),
    "tunFcUncondVFour": ("tuning.v4.qwen7b.unconditional.f1_cond", pct),
    "tunAnyCondUncondVFour": ("tuning.v4.qwen7b.unconditional.any_condition", pct),
    "prNRuns": ("prompt_robustness.n_variant_runs", integer),
    "prNSigGain": ("prompt_robustness.n_sig_gain_cond", integer),
    "prNSigLoss": ("prompt_robustness.n_sig_loss_cond", integer),
    "prMaxGain": ("prompt_robustness.max_gain_cond", lambda x: f"{100 * x:+.1f}".replace("-", "$-$")),
    "prNSigLossUncond": ("prompt_robustness.n_sig_loss_uncond", integer),
    "prMaxRecallLocal": ("prompt_robustness.max_recall_local", pct),
    "prMaxRecallFrozen": ("prompt_robustness.max_recall_frozen", pct),
    "clThMin": ("clean_threshold.threshold_min", lambda x: f"{x:.2f}"),
    "clThMax": ("clean_threshold.threshold_max", lambda x: f"{x:.2f}"),
    "clAuc": ("clean_threshold.auc", lambda x: f"{x:.2f}"),
    "clPrec": ("clean_threshold.precision", pct),
    "clRec": ("clean_threshold.recall", pct),
    "clAdded": ("clean_threshold.added_per_q", lambda x: f"{x:.2f}"),
    "semMutualMax": ("semantic.mutual_added_max", pct),
    "semEitherMax": ("semantic.either_added_max", pct),
    "semEitherRecallMax": ("semantic.either_recall_max", pct),
})
for _m, _mn in (("qwen7b", "Qwen"), ("llama8b", "Llama")):
    MACROS[f"clCSeven{_mn}"] = (f"clean_threshold.e2e.{_m}.vs_top8_conditional", effect)
    MACROS[f"clCSeven{_mn}Pt"] = (f"clean_threshold.e2e.{_m}.vs_top8_conditional", short_effect)
    MACROS[f"clCEightLow{_mn}"] = (f"clean_threshold.e2e.{_m}.vs_top8_unconditional", lower_bound)
    MACROS[f"clVsQc{_mn}Pt"] = (f"clean_threshold.e2e.{_m}.vs_qc_conditional", short_effect)
    MACROS[f"clCSevenHolm{_mn}"] = (f"clean_threshold.e2e.{_m}.vs_top8_conditional.p_holm",
                                    lambda x: "<0.001" if x < 0.001 else f"{x:.3f}")
    for _d, _dn in (("sentwin", "Sentwin"), ("parentchild", "Parent"), ("hier", "Hier"), ("qexp", "Qexp")):
        for _pop, _popn in (("conditional", "Cond"), ("unconditional", "Uncond")):
            MACROS[f"bl{_dn}{_popn}{_mn}"] = (f"baselines.e2e.{_m}.{_d}.{_pop}", effect)
            MACROS[f"bl{_dn}{_popn}{_mn}Pt"] = (f"baselines.e2e.{_m}.{_d}.{_pop}", short_effect)
        MACROS[f"bl{_dn}Ctx{_mn}"] = (f"baselines.e2e.{_m}.{_d}.conditional.a_stats.cond_in_context", pct)
    MACROS[f"blTopCtx{_mn}"] = (f"baselines.e2e.{_m}.sentwin.conditional.b_stats.cond_in_context", pct)
for _d, _dn in (("top8", "Top"), ("top8_section", "Section"), ("sentwin", "Sentwin"), ("parentchild", "Parent"),
                ("hier", "Hier"), ("qexp", "Qexp")):
    MACROS[f"blRecall{_dn}"] = (f"baselines.recall.{_d}.cond_recall", pct)
    MACROS[f"blAnsRecall{_dn}"] = (f"baselines.recall.{_d}.answer_recall", pct)
    MACROS[f"blComplete{_dn}"] = (f"baselines.recall.{_d}.complete", pct)
    MACROS[f"blWords{_dn}"] = (f"baselines.recall.{_d}.words", lambda x: f"{x:,.0f}".replace(",", "{,}"))


# --------------------------------------------------------------------------- #
# Journal revision (TCSST-26-797): study/round7.py and the generation controls
# --------------------------------------------------------------------------- #


def _signed_pts(x: float) -> str:
    """A signed value already in points."""
    v = round(x, 1)
    return "0.0" if v == 0 else f"{v:+.1f}".replace("-", "$-$")


_W0 = lambda x: f"{x:,.0f}".replace(",", "{,}")  # noqa: E731
_NUM = {3: "Three", 4: "Four", 5: "Five", 7: "Seven", 8: "Eight", 9: "Nine", 12: "Twelve", 16: "Sixteen",
        24: "TwentyFour", 1: "One", 2: "Two"}
_GEN = {"qwen7b": "Qwen", "llama8b": "Llama", "oss20b": "Oss", "gemma31b": "Gemma", "nemotron": "Nemo"}

MACROS["chBudgetWords"] = ("chunking_designs.budget_words", _W0)
for _s, _sn in (("fixed", "Fixed"), ("section", "Section"), ("rulex", "Rulex"), ("semantic", "Sem")):
    MACROS[f"chPass{_sn}"] = (f"chunking_designs.{_s}.pass_seconds", lambda x: f"{x:.2f}")
MACROS["nElements"] = ("chunking_designs.n_elements", integer)
for _s, _n in (("fixed", "Fixed"), ("section", "Section"), ("rulex", "Rulex"), ("semantic", "Sem")):
    _b = f"chunking_designs.{_s}"
    MACROS.update({f"ch{_n}Sep": (f"{_b}.separated", pct), f"ch{_n}Only": (f"{_b}.condition_only", pct),
                   f"ch{_n}Chunks": (f"{_b}.n_chunks", integer), f"ch{_n}Words": (f"{_b}.mean_words", _W0),
                   f"ch{_n}Cov": (f"{_b}.coverage_budget", pct), f"ch{_n}Complete": (f"{_b}.complete_budget", pct),
                   f"ch{_n}CovTop": (f"{_b}.coverage_top8", pct), f"ch{_n}Secs": (f"{_b}.index_seconds", _W0)})

MACROS.update({"nsMnliN": ("nli_sensitivity.mnli_n", integer),
               "nsMnliMin": ("nli_sensitivity.mnli_min", pct), "nsMnliMax": ("nli_sensitivity.mnli_max", pct),
               "nsMaxGap": ("nli_sensitivity.max_gap", pct)})
for _t in (3, 5, 7, 9):
    for _k, _kn in (("condition_dropped", "Cond"), ("answer_dropped", "Ans"), ("exception_contradiction", "Exc"),
                    ("changed", "Changed")):
        MACROS[f"ns{_kn}Min{_NUM[_t]}"] = (f"nli_sensitivity.t{_t}.{_k}_min", pct)
        MACROS[f"ns{_kn}Max{_NUM[_t]}"] = (f"nli_sensitivity.t{_t}.{_k}_max", pct)
for _bk, _bn in (("deberta-v3-base", "Base"), ("deberta-v3-large", "Large"), ("roberta-base", "Roberta"),
                 ("deberta-v3-large-mfal", "Mfal")):
    MACROS[f"nsMnli{_bn}"] = (f"nli_sensitivity.{_bk}.mnli", pct)
    MACROS[f"nsExc{_bn}"] = (f"nli_sensitivity.{_bk}.t5.exception_contradiction", pct)

MACROS.update({"rvCond": ("reranker_validation.conditional.rerank3", pct),
               "rvCondTop": ("reranker_validation.conditional.top3", pct),
               "rvUncond": ("reranker_validation.unconditional.rerank3", pct),
               "rvUncondTop": ("reranker_validation.unconditional.top3", pct),
               "csCondMin": ("crs_sensitivity.condition_min", pct), "csCondMax": ("crs_sensitivity.condition_max", pct),
               "csAnsMin": ("crs_sensitivity.answer_min", pct), "csAnsMax": ("crs_sensitivity.answer_max", pct),
               "csMaxGap": ("crs_sensitivity.max_gap", pct),
               "csNoSpecCond": ("crs_sensitivity.no_specificity.condition_dropped", pct),
               "csReproCond": ("crs_sensitivity.reproduces_study.condition_dropped", pct)})

for _k in (3, 5, 8, 12, 16, 24):
    MACROS[f"bsTopCov{_NUM[_k]}"] = (f"budget_sensitivity.topk.{_k}.coverage", pct)
    MACROS[f"bsTopWords{_NUM[_k]}"] = (f"budget_sensitivity.topk.{_k}.words", _W0)
for _d, _dn, _ns in (("sentwin", "Sent", (4, 8, 16, 24)), ("parentchild", "Parent", (1, 2, 4, 8))):
    for _k in _ns:
        MACROS[f"bs{_dn}Cov{_NUM[_k]}"] = (f"budget_sensitivity.{_d}.{_k}.coverage", pct)
        MACROS[f"bs{_dn}Words{_NUM[_k]}"] = (f"budget_sensitivity.{_d}.{_k}.words", _W0)
        MACROS[f"bs{_dn}Matched{_NUM[_k]}"] = (f"budget_sensitivity.{_d}.{_k}.topk_at_words", pct)
MACROS.update({"bsMaxGain": ("budget_sensitivity.max_gain_over_topk", lambda x: _pts(x)),
               "bsMinGain": ("budget_sensitivity.min_gain_over_topk", lambda x: _pts(x))})

for _w, _wn in (("hosted", "Hosted"), ("eval", "Local")):
    for _c, _cn in (("gold_vs_top8", "Gold"), ("c2", "CTwo"), ("completion_vs_top8", "Compl")):
        MACROS[f"pw{_wn}{_cn}Min"] = (f"power.{_w}_{_c}_min", one)
        MACROS[f"pw{_wn}{_cn}Max"] = (f"power.{_w}_{_c}_max", one)

for _g, _gn in (("single", "Single"), ("multi", "Multi")):
    _b = f"answer_strata.{_g}"
    MACROS.update({f"st{_gn}N": (f"{_b}.n", integer), f"st{_gn}Sep": (f"{_b}.separated", pct),
                   f"st{_gn}Only": (f"{_b}.condition_only", pct), f"st{_gn}Complete": (f"{_b}.complete_top8", pct)})
    for _m in ("qwen7b", "llama8b"):
        MACROS[f"st{_gn}Gold{_GEN[_m]}"] = (f"{_b}.{_m}.gold_f1c", one)
        MACROS[f"st{_gn}Top{_GEN[_m]}"] = (f"{_b}.{_m}.top8_f1c", one)
        MACROS[f"st{_gn}Recall{_GEN[_m]}"] = (f"{_b}.{_m}.gold_recall", pct)
        MACROS[f"st{_gn}CTwo{_GEN[_m]}"] = (f"{_b}.{_m}.c2", _signed_pts)

MACROS.update({"prcPrecMin": ("precision_recall.precision_min", pct),
               "prcPrecMax": ("precision_recall.precision_max", pct),
               "prcAnsLineCondMin": ("precision_recall.answer_line_conditional_min", pct),
               "prcAnsLineCondMax": ("precision_recall.answer_line_conditional_max", pct),
               "prcAnsLineUncondMin": ("precision_recall.answer_line_unconditional_min", pct),
               "prcAnsLineUncondMax": ("precision_recall.answer_line_unconditional_max", pct),
               "prcRuleCMin": ("precision_recall.rule_delta_c_min", _signed_pts),
               "prcRuleCMax": ("precision_recall.rule_delta_c_max", _signed_pts),
               "prcRuleUMin": ("precision_recall.rule_delta_u_min", _signed_pts),
               "prcRuleUMax": ("precision_recall.rule_delta_u_max", _signed_pts),
               "prcRuleRecallLossMax": ("precision_recall.rule_recall_loss_max", pct)})
for _m, _mn in _GEN.items():
    for _sys, _sn in (("gold", ""), ("gold_verify", "Ver")):
        _b = f"precision_recall.{_sys}_{_m}"
        MACROS[f"prc{_sn}Prec{_mn}"] = (f"{_b}.precision", pct)
        MACROS[f"prc{_sn}Rec{_mn}"] = (f"{_b}.recall", pct)
        MACROS[f"prc{_sn}AnsLineU{_mn}"] = (f"{_b}.spurious_unconditional.answer_line", pct)
        MACROS[f"prc{_sn}ReqU{_mn}"] = (f"{_b}.spurious_unconditional.requirement_like", pct)

for _m in ("qwen7b", "llama8b", "nemotron"):
    _b, _mn = f"controls.ejv.{_m}", _GEN[_m]
    MACROS.update({f"ejRecall{_mn}": (f"{_b}.ejv.conditional.cond_recall", pct),
                   f"ejPrec{_mn}": (f"{_b}.ejv.conditional.cond_precision", pct),
                   f"ejAnyU{_mn}": (f"{_b}.ejv.unconditional.any_condition", pct),
                   f"ejFcC{_mn}": (f"{_b}.ejv.conditional.f1_cond", pct),
                   f"ejFcU{_mn}": (f"{_b}.ejv.unconditional.f1_cond", pct),
                   f"ejExtRecall{_mn}": (f"{_b}.extract.conditional.cond_recall", pct),
                   f"ejExtAnyU{_mn}": (f"{_b}.extract.unconditional.any_condition", pct),
                   f"ejBaseRecall{_mn}": (f"{_b}.frozen.conditional.cond_recall", pct),
                   f"ejBaseAnyU{_mn}": (f"{_b}.frozen.unconditional.any_condition", pct),
                   f"ejVsFrozenC{_mn}": (f"{_b}.vs_frozen_conditional", short_effect),
                   f"ejVsFrozenU{_mn}": (f"{_b}.vs_frozen_unconditional", short_effect),
                   f"ejVsExtU{_mn}": (f"{_b}.vs_extract_unconditional", short_effect),
                   f"ejMet{_mn}": (f"{_b}.verdicts.met", pct), f"ejOpen{_mn}": (f"{_b}.verdicts.open", pct),
                   f"ejNotCond{_mn}": (f"{_b}.verdicts.not_a_condition", pct)})
for _g, _gn in (("demos", "dm"), ("demos_extract", "dx")):
    for _m in ("qwen7b", "llama8b", "nemotron"):
        _b, _mn = f"controls.{_g}.{_m}", _GEN[_m]
        MACROS.update({f"{_gn}RecallMin{_mn}": (f"{_b}.conditional_cond_recall_min", pct),
                       f"{_gn}RecallMax{_mn}": (f"{_b}.conditional_cond_recall_max", pct),
                       f"{_gn}RecallSd{_mn}": (f"{_b}.conditional_cond_recall_sd", pct),
                       f"{_gn}FcMin{_mn}": (f"{_b}.conditional_f1_cond_min", pct),
                       f"{_gn}FcMax{_mn}": (f"{_b}.conditional_f1_cond_max", pct),
                       f"{_gn}FcSd{_mn}": (f"{_b}.conditional_f1_cond_sd", pct),
                       f"{_gn}FcUMin{_mn}": (f"{_b}.unconditional_f1_cond_min", pct),
                       f"{_gn}FcUMax{_mn}": (f"{_b}.unconditional_f1_cond_max", pct),
                       f"{_gn}AnyUMin{_mn}": (f"{_b}.unconditional_any_condition_min", pct),
                       f"{_gn}AnyUMax{_mn}": (f"{_b}.unconditional_any_condition_max", pct)})
for _m in ("qwen7b", "llama8b", "nemotron"):
    _b, _mn = f"controls.ejv_top8.{_m}", _GEN[_m]
    MACROS.update({f"etRecall{_mn}": (f"{_b}.ejv.conditional.cond_recall", pct),
                   f"etAnyU{_mn}": (f"{_b}.ejv.unconditional.any_condition", pct),
                   f"etExtRecall{_mn}": (f"{_b}.extract.conditional.cond_recall", pct),
                   f"etExtAnyU{_mn}": (f"{_b}.extract.unconditional.any_condition", pct),
                   f"etBaseRecall{_mn}": (f"{_b}.frozen.conditional.cond_recall", pct),
                   f"etBaseAnyU{_mn}": (f"{_b}.frozen.unconditional.any_condition", pct),
                   f"etVsFrozenC{_mn}": (f"{_b}.vs_frozen_conditional", short_effect),
                   f"etVsFrozenU{_mn}": (f"{_b}.vs_frozen_unconditional", short_effect),
                   f"etExtVsFrozenC{_mn}": (f"{_b}.extract_vs_frozen_conditional", short_effect),
                   f"etExtVsFrozenU{_mn}": (f"{_b}.extract_vs_frozen_unconditional", short_effect)})
for _m in ("qwen7b", "llama8b"):
    _mn = _GEN[_m]
    _b = f"controls.quant.{_m}"
    for _s, _sn in (("gold", "Gold"), ("top8", "Top")):
        MACROS.update({f"qt{_sn}Eight{_mn}": (f"{_b}.{_s}.q8.conditional.f1_cond", pct),
                       f"qt{_sn}Four{_mn}": (f"{_b}.{_s}.q4.conditional.f1_cond", pct),
                       f"qt{_sn}VsC{_mn}": (f"{_b}.{_s}.q8_vs_q4_conditional", short_effect),
                       f"qt{_sn}VsU{_mn}": (f"{_b}.{_s}.q8_vs_q4_unconditional", short_effect)})
    MACROS[f"qtRecallEight{_mn}"] = (f"{_b}.gold.q8.conditional.cond_recall", pct)
    MACROS[f"qtRecallFour{_mn}"] = (f"{_b}.gold.q4.conditional.cond_recall", pct)
    MACROS[f"qtGapEight{_mn}"] = (f"{_b}.gold_vs_top8_q8", short_effect)
    MACROS[f"qtGapFour{_mn}"] = (f"{_b}.gold_vs_top8_q4", short_effect)
for _m in ("qwen7b", "llama8b"):
    for _s, _sn in (("top8", "Top"), ("gold", "Gold")):
        _b, _mn = f"rulex_end_to_end.{_m}.{_s}", _GEN[_m]
        MACROS[f"rxE{_sn}C{_mn}"] = (f"{_b}.conditional", short_effect)
        MACROS[f"rxE{_sn}U{_mn}"] = (f"{_b}.unconditional", short_effect)
        MACROS[f"rxE{_sn}Ctx{_mn}"] = (f"{_b}.rulex.conditional.cond_in_context", pct)
        MACROS[f"rxE{_sn}CtxBase{_mn}"] = (f"{_b}.fixed.conditional.cond_in_context", pct)
MACROS.update({"heN": ("human_validation.design.n", integer),
               "hePopulation": ("human_validation.design.population", integer),
               "heNoCandidate": ("human_validation.design.no_candidate_share", pct),
               "heAgreeAll": ("human_validation.labels.agreement_all", pct),
               "heFleiss": ("human_validation.labels.fleiss", lambda x: f"{x:.2f}"),
               "heFleissSame": ("human_validation.labels.fleiss_same", lambda x: f"{x:.2f}"),
               "heKappaPairMin": ("human_validation.labels.kappa_pair_min", lambda x: f"{x:.2f}"),
               "heKappaPairMax": ("human_validation.labels.kappa_pair_max", lambda x: f"{x:.2f}"),
               "heAddedMax": ("human_validation.labels.majority_added_max", pct),
               "heAddedEitherMax": ("human_validation.labels.any_added_max", pct),
               "heAddedHiMax": ("human_validation.labels.majority_added_hi_max", pct),
               "heAddedEitherHiMax": ("human_validation.labels.any_added_hi_max", pct),
               "heRecallMax": ("human_validation.labels.majority_recall_max", pct),
               "heRecallEitherMax": ("human_validation.labels.any_recall_max", pct),
               "heFnShareMax": ("human_validation.labels.majority_fn_share_max", pct),
               "heFnShareEitherMax": ("human_validation.labels.any_fn_share_max", pct)})
for _p, _pn in (("token_restate", "Token"), ("nli_mutual", "Mutual"), ("nli_either", "Either")):
    MACROS[f"heProxyPrec{_pn}"] = (f"human_validation.labels.proxies.{_p}.precision", pct)
    MACROS[f"heProxyRec{_pn}"] = (f"human_validation.labels.proxies.{_p}.recall", pct)
for _l, _ln in (("same", "Same"), ("scope", "Scope"), ("different", "Different"), ("none", "None")):
    MACROS[f"heLabel{_ln}"] = (f"human_validation.labels.agreed_labels.{_l}", pct)
for _m, _mn in (("qwen3b", "Three"), ("qwen7b", "Seven"), ("qwen14b", "Fourteen"), ("qwen3b_q8", "ThreeEight"),
                ("qwen3b_fp16", "ThreeSixteen"), ("qwen7b_q8", "SevenEight")):
    _b = f"controls.ladder.{_m}"
    MACROS.update({f"ldRecall{_mn}": (f"{_b}.gold.conditional.cond_recall", pct),
                   f"ldPrec{_mn}": (f"{_b}.gold.conditional.cond_precision", pct),
                   f"ldAnyU{_mn}": (f"{_b}.gold.unconditional.any_condition", pct),
                   f"ldFcC{_mn}": (f"{_b}.gold.conditional.f1_cond", pct),
                   f"ldFcU{_mn}": (f"{_b}.gold.unconditional.f1_cond", pct),
                   f"ldTopFcC{_mn}": (f"{_b}.top8.conditional.f1_cond", pct),
                   f"ldGap{_mn}": (f"{_b}.gap", short_effect)})
for _m in ("oss20b", "gemma31b", "nemotron"):
    MACROS[f"hcC{_GEN[_m]}"] = (f"controls.hosted_clean.{_m}.conditional", effect)
    MACROS[f"hcU{_GEN[_m]}"] = (f"controls.hosted_clean.{_m}.unconditional", effect)
for _m in ("gemma31b", "oss20b"):
    MACROS.update({f"pg{_GEN[_m]}N": (f"controls.provider_top8.{_m}.n", integer),
                   f"pg{_GEN[_m]}Same": (f"controls.provider_top8.{_m}.same_answers", pct),
                   f"pg{_GEN[_m]}C": (f"controls.provider_top8.{_m}.conditional", short_effect),
                   f"pg{_GEN[_m]}U": (f"controls.provider_top8.{_m}.unconditional", short_effect)})
MACROS.update({"rrRerunN": ("controls.rerun.nemotron.n", integer),
               "rrRerunSame": ("controls.rerun.nemotron.identical", pct),
               "rrRerunDiff": ("controls.rerun.nemotron.diff", short_effect)})


# Second set of journal-revision analyses: tokens, chunker curves, scorer inputs, caveat flag, budgets
MACROS.update({"bsMaxGainTok": ("budget_sensitivity.max_gain_over_topk_tokens", lambda x: _pts(x)),
               "bsMinGainTok": ("budget_sensitivity.min_gain_over_topk_tokens", lambda x: _pts(x)),
               "bsTokPerWord": ("budget_sensitivity.tokens_per_word", lambda x: f"{x:.2f}"),
               "bsTopTokens": ("budget_sensitivity.top8_tokens", lambda x: f"{x:,.0f}".replace(",", "{,}")),
               "bsChunkMinGain": ("budget_sensitivity.chunkers_min_gain", lambda x: _pts(x)),
               "bsChunkMaxGain": ("budget_sensitivity.chunkers_max_gain", lambda x: _pts(x))})
for _s, _n in (("section", "Section"), ("rulex", "Rulex"), ("semantic", "Sem")):
    for _k in (8, 24):
        MACROS[f"bs{_n}Cov{_NUM[_k]}"] = (f"budget_sensitivity.chunkers.{_s}.{_k}.coverage", pct)
        MACROS[f"bs{_n}Words{_NUM[_k]}"] = (f"budget_sensitivity.chunkers.{_s}.{_k}.words", _W0)
        MACROS[f"bs{_n}Fixed{_NUM[_k]}"] = (f"budget_sensitivity.chunkers.{_s}.{_k}.fixed_at_words", pct)

for _v, _vn in (("trained", "Trained"), ("scenario", "Scenario"), ("question", "Question"), ("anchor", "Anchor"),
                ("neighbours", "Neighbours"), ("joint", "Joint")):
    MACROS[f"sv{_vn}Auc"] = (f"scorer_variants.{_v}.auc", lambda x: f"{x:.2f}")
    MACROS[f"sv{_vn}Within"] = (f"scorer_variants.{_v}.within_auc", lambda x: f"{x:.2f}")
    MACROS[f"sv{_vn}Top"] = (f"scorer_variants.{_v}.recall_at_k", pct)
MACROS.update({"svN": ("scorer_variants.trained.n_questions", integer), "svK": ("scorer_variants.k", integer)})

for _r, _rn in (("next", "Next"), ("section", "Section"), ("page_any", "Page")):
    for _k, _kn in (("precision", "Prec"), ("recall", "Rec"), ("fires_unconditional", "FireU"),
                    ("fires_conditional", "FireC"), ("base_rate", "Base")):
        MACROS[f"cf{_rn}{_kn}"] = (f"caveat_flag.{_r}.{_k}", pct)

MACROS.update({"obAnswers": ("output_budgets.answers", integer), "obTrunc": ("output_budgets.truncated", integer),
               "obInvalid": ("output_budgets.invalid", integer), "obLongest": ("output_budgets.longest", integer),
               "obBudgetMin": ("output_budgets.budget_min", integer)})

# Other collections (R1.2) and the completion scorer's transfer (R1.7, R1.8).
_AUC2 = lambda x: f"{x:.2f}"  # noqa: E731
MACROS.update({"odSepMin": ("other_domains.separated_min", pct), "odSepMax": ("other_domains.separated_max", pct)})
MACROS.update({"dgRecallMin": ("domain_generation.recall_min", pct), "dgRecallMax": ("domain_generation.recall_max", pct)})
for _c, _cn in (("housingqa", "Hq"), ("trials", "Tr"), ("doc2dial", "Dd")):
    for _m, _mn in (("qwen7b", "Qwen"), ("llama8b", "Llama"), ("nemotron", "Nemo")):
        _b = f"domain_generation.{_c}.{_m}"
        MACROS.update({f"dg{_cn}Recall{_mn}": (f"{_b}.recall", pct),
                       f"dg{_cn}RecallUnm{_mn}": (f"{_b}.recall_unmentioned", pct),
                       f"dg{_cn}Prec{_mn}": (f"{_b}.precision", pct),
                       f"dg{_cn}AnyU{_mn}": (f"{_b}.any_condition_u", pct)})
    MACROS[f"dg{_cn}Mentioned"] = (f"domain_generation.{_c}.qwen7b.mentioned_share", pct)
for _c, _cn in (("housingqa", "Hq"), ("trials", "Tr"), ("doc2dial", "Dd")):
    _b = f"other_domains.{_c}"
    MACROS.update({f"odN{_cn}Cond": (f"{_b}.counts.conditional", integer),
                   f"odN{_cn}Uncond": (f"{_b}.counts.unconditional", integer),
                   f"odN{_cn}Docs": (f"{_b}.counts.docs", integer),
                   f"odN{_cn}Elements": (f"{_b}.counts.elements", integer),
                   f"odN{_cn}CondOnly": (f"{_b}.counts.with_condition_only", integer),
                   f"od{_cn}Words": (f"{_b}.chunking.mean_words", _W0),
                   f"od{_cn}RecCond": (f"{_b}.retrieval.conditional.condition_chunks", pct),
                   f"od{_cn}RecAns": (f"{_b}.retrieval.conditional.answer_chunks", pct),
                   f"od{_cn}RecOnly": (f"{_b}.retrieval.conditional.condition_only_chunks", pct),
                   f"od{_cn}CovCond": (f"{_b}.retrieval.conditional.condition_coverage", pct)})
    for _s, _sn in (("fixed", "Fixed"), ("section", "Section"), ("rulex", "Rulex")):
        MACROS[f"od{_cn}Sep{_sn}"] = (f"{_b}.chunking.{_s}.conditional.separated", pct)
        MACROS[f"od{_cn}Only{_sn}"] = (f"{_b}.chunking.{_s}.conditional.condition_only", pct)
        MACROS[f"od{_cn}SepU{_sn}"] = (f"{_b}.chunking.{_s}.unconditional.separated", pct)
    for _o, _on in (("rerank3", "Rr"), ("nli", "Nli"), ("crs", "Crs")):
        _opct = lambda x: "--" if x is None else pct(x)  # noqa: E731  (None: too few questions to estimate)
        MACROS[f"od{_cn}{_on}Cond"] = (f"{_b}.reduction.{_o}.condition_dropped", _opct)
        MACROS[f"od{_cn}{_on}Ans"] = (f"{_b}.reduction.{_o}.answer_dropped", _opct)
        MACROS[f"od{_cn}{_on}Changed"] = (f"{_b}.reduction.{_o}.changed", pct)
MACROS["odMinN"] = ("other_domains.min_operator_n", integer)
for _d, _dn in (("dnli", "Dnli"), ("sharc", "Sharc"), ("microtext", "Micro"), ("conflicts", "Conflicts")):
    _b = f"other_domains.transfer.{_d}"
    MACROS.update({f"tfAuc{_dn}": (f"{_b}.trained.auc", _AUC2), f"tfLow{_dn}": (f"{_b}.trained.low", _AUC2),
                   f"tfHigh{_dn}": (f"{_b}.trained.high", _AUC2), f"tfBase{_dn}": (f"{_b}.reranker.auc", _AUC2),
                   f"tfN{_dn}": (f"{_b}.n", integer), f"tfPos{_dn}": (f"{_b}.trained.n_pos", integer),
                   f"tfBaseLow{_dn}": (f"{_b}.reranker.low", _AUC2), f"tfBaseHigh{_dn}": (f"{_b}.reranker.high", _AUC2)})
    if _d != "conflicts":  # CONFLICTS reports no agreement statistic
        MACROS.update({f"tfAgrLow{_dn}": (f"{_b}.agreement_stat.low", _AUC2),
                       f"tfAgrHigh{_dn}": (f"{_b}.agreement_stat.high", _AUC2)})

# Operator validation on RAMDocs's document labels (R1.4).
for _p, _pn in (("correct_correct", "CC"), ("correct_misinfo", "CM"), ("correct_noise", "CN")):
    MACROS[f"ovFlag{_pn}"] = (f"operator_validation.nli_flag.{_p}.rate", pct)
MACROS.update({"ovRrAucNoise": ("operator_validation.rerank_auc.correct_noise.auc", pct),
               "ovRrAucMisinfo": ("operator_validation.rerank_auc.correct_misinfo.auc", pct)})
for _s, _sn in (("grade", "Grade"), ("select", "Select")):
    for _m, _mn in (("qwen7b", "Qwen"), ("llama8b", "Llama")):
        for _t, _tn in (("correct", "Correct"), ("misinfo", "Misinfo"), ("noise", "Noise")):
            MACROS[f"ov{_sn}{_tn}{_mn}"] = (f"operator_validation.{_s}.{_m}.{_t}", pct)

# Adaptive, dependency-aware chunking (second round, comment 2): study/round8.py
for _s, _n in (("dependency", "Dep"), ("llmseg", "Llm"), ("oracle", "Ora")):
    _b = f"adaptive_chunking.{_s}"
    MACROS.update({f"ch{_n}Sep": (f"{_b}.separated", pct), f"ch{_n}Only": (f"{_b}.condition_only", pct),
                   f"ch{_n}Chunks": (f"{_b}.n_chunks", integer), f"ch{_n}Words": (f"{_b}.mean_words", _W0),
                   f"ch{_n}Cov": (f"{_b}.coverage_budget", pct), f"ch{_n}Complete": (f"{_b}.complete_budget", pct),
                   f"ch{_n}CovTop": (f"{_b}.coverage_top8", pct),
                   f"ch{_n}Pass": (f"{_b}.pass_seconds", lambda x: f"{x:.2f}"),
                   f"ch{_n}MaxGain": (f"{_b}.max_gain_at_words", _pts),
                   f"ch{_n}MinGain": (f"{_b}.min_gain_at_words", _pts)})
    for _k, _kn in (("separated", "Sep"), ("condition_only", "Only"), ("coverage", "Cov"), ("complete", "Complete")):
        MACROS[f"ch{_n}{_kn}Diff"] = (f"{_b}.vs_fixed.{_k}", effect)
        MACROS[f"ch{_n}{_kn}DiffPt"] = (f"{_b}.vs_fixed.{_k}", short_effect)
_l = "adaptive_chunking.dependency.links"
MACROS.update({"chDepTau": (f"{_l}.tau", lambda x: f"{x:.3f}"), "chDepTuneWords": (f"{_l}.target_words", _W0),
               "chDepGlued": (f"{_l}.glued", pct), "chDepNli": (f"{_l}.nli", pct), "chDepCos": (f"{_l}.cosine", pct),
               "chDepNliContra": (f"{_l}.nli_contradiction", pct)})
_l = "adaptive_chunking.llmseg.segmenter"
MACROS.update({"chLlmParts": (f"{_l}.windows", integer), "chLlmUnusable": (f"{_l}.unusable", integer),
               "chLlmUnusableShare": (f"{_l}.unusable_share", pct), "chLlmCut": (f"{_l}.passages_cut", integer),
               "chOraSpans": ("adaptive_chunking.oracle.gold_spans", integer),
               "chAdaMaxGain": ("adaptive_chunking.adaptive_max_gain", _pts),
               "chAdaMinGain": ("adaptive_chunking.adaptive_min_gain", _pts)})
# Variability across five demonstration sets (second round, comment 3): study/round8.py, Table 5
MACROS.update({"dvSdMin": ("demo_variability.min_sd_f1c", pct), "dvSdMax": ("demo_variability.max_sd_f1c", pct),
               "dvRangeMax": ("demo_variability.max_range_f1c", pct),
               "dvLargestMax": ("demo_variability.max_largest_pair", pct),
               "dvSameMin": ("demo_variability.min_same_conditions", pct),
               "dvSameMax": ("demo_variability.max_same_conditions", pct),
               "dvPairsSig": ("demo_variability.pairs_excluding_zero", integer),
               "dvPairs": ("demo_variability.pairs", integer),
               "dvRecallMax": ("demo_variability.max_recall", pct),
               "dvAnyURangeMax": ("demo_variability.max_any_uncond_range", pct),
               "dvStratSdMin": ("demo_variability.min_sd_strategies", pct),
               "dvStratSdMax": ("demo_variability.max_sd_strategies", pct)})
for _m in ("qwen7b", "llama8b", "gemma31b", "nemotron"):
    MACROS[f"dvSets{_GEN[_m]}"] = (f"demo_variability.{_m}_frozen.n_sets", integer)
# Agreement on every collection (second round, comment 1): study/domains/agreement.py, Table 12
_K2 = lambda x: f"{x:.2f}".replace("-", "$-$")  # noqa: E731
MACROS.update({"agLinesPer": ("agreement_design.lines_per_collection", integer),
               "agPairsPer": ("agreement_design.pairs_per_collection", integer),
               "agFleissMin": ("domain_agreement.fleiss_min", _K2), "agFleissMax": ("domain_agreement.fleiss_max", _K2),
               "agVsBenchMin": ("domain_agreement.vs_benchmark_kappa_min", _K2),
               "agVsBenchMax": ("domain_agreement.vs_benchmark_kappa_max", _K2),
               "agCondFleiss": ("domain_agreement.collections.all_lines.binary_fleiss", _K2),
               "agCondFleissLo": ("domain_agreement.collections.all_lines.binary_fleiss_lo", _K2),
               "agCondFleissHi": ("domain_agreement.collections.all_lines.binary_fleiss_hi", _K2)})
for _c, _cn in (("conditionalqa", "Cqa"), ("housingqa", "Hq"), ("trials", "Tr"), ("doc2dial", "Dd"),
                ("dnli", "Dnli"), ("sharc", "Sharc"), ("microtext", "Micro"), ("conflicts", "Conf")):
    _b = f"domain_agreement.collections.{_c}"
    MACROS.update({f"ag{_cn}Fleiss": (f"{_b}.fleiss", _K2), f"ag{_cn}VsBench": (f"{_b}.vs_benchmark_kappa", _K2),
                   f"ag{_cn}AgreeAll": (f"{_b}.agree_all", pct),
                   f"ag{_cn}PairMax": (f"{_b}.kappa_pair_max", _K2)})   # the closest pair of annotators
    if _c in ("conditionalqa", "housingqa", "trials", "doc2dial"):
        MACROS[f"ag{_cn}Confirmed"] = (f"{_b}.benchmark_conditions_confirmed", pct)
# Conditions confirmed by four annotators (analysis plan deviation 10): study/domains/confirmed_analysis.py, Table 13
_CF = "confirmed_conditions"


def _pctci(d: dict) -> str:
    """A share with its interval, in percent."""
    return f"{pct(d['value'])}\\% (95\\% CI {pct(d['low'])} to {pct(d['high'])})"


def _ptsci(d: dict) -> str:
    """A difference with its interval, in points."""
    return f"{_pts(d['value'])} points (95\\% CI {_pts(d['low'])} to {_pts(d['high'])})"


def _cf_share(d: dict) -> str:
    return f"{pct(d['share'])}\\% (95\\% CI {pct(d['low'])} to {pct(d['high'])})"


def _recall_diffs(gen: dict) -> list[float]:
    return [g["recall"]["diff"]["value"] for g in gen.values()]


MACROS.update({
    "cfItems": (f"{_CF}.design.items", integer), "cfRepeats": (f"{_CF}.design.repeats", integer),
    "cfQuestions": (f"{_CF}.k3.questions", integer), "cfKept": (f"{_CF}.k3.conditional_confirmed", integer),
    "cfKeptTwo": (f"{_CF}.k2.conditional_confirmed", integer),
    "cfShown": (f"{_CF}.k3.conditions.shown", integer), "cfConfirmed": (f"{_CF}.k3.conditions.confirmed", integer),
    "cfDropped": (f"{_CF}.k3.conditions.dropped", integer),
    "cfCqaFleiss": (f"{_CF}.agreement.conditionalqa.fleiss", _K2),
    "cfCqaFleissLo": (f"{_CF}.agreement.conditionalqa.fleiss_lo", _K2),
    "cfCqaFleissHi": (f"{_CF}.agreement.conditionalqa.fleiss_hi", _K2),
    "cfTrFleiss": (f"{_CF}.agreement.trials.fleiss", _K2),
    "cfHqFleiss": (f"{_CF}.agreement.housingqa.fleiss", _K2),
    "cfDdFleiss": (f"{_CF}.agreement.doc2dial.fleiss", _K2),
    "cfCqaBinFleiss": (f"{_CF}.agreement.conditionalqa.binary_fleiss", _K2),
    "cfPairAB": (f"{_CF}.agreement.conditionalqa.pairs.AB", _K2),
    "cfPairMin": (f"{_CF}.agreement.conditionalqa.pairs", lambda d: _K2(min(v for k, v in d.items() if k != "AB"))),
    "cfPairMax": (f"{_CF}.agreement.conditionalqa.pairs", lambda d: _K2(max(v for k, v in d.items() if k != "AB"))),
    "cfSelfMin": (f"{_CF}.self", lambda d: pct(min(v["same"] for v in d.values()), 0)),
    "cfCqaConf": (f"{_CF}.agreement.conditionalqa.confirmed_3", _cf_share),
    "cfCqaConfPct": (f"{_CF}.agreement.conditionalqa.confirmed_3.share", lambda x: pct(x, 0)),
    "cfOtherLines": (f"{_CF}.design.lines", lambda d: integer(sum(v for k, v in d.items() if k.startswith("trials/")))),
    "cfCqaConfTwo": (f"{_CF}.agreement.conditionalqa.confirmed_2.share", pct),
    "cfCqaConfN": (f"{_CF}.agreement.conditionalqa.confirmed_3.confirmed", integer),
    "cfTrConf": (f"{_CF}.agreement.trials.confirmed_3.share", lambda x: pct(x, 0)),
    "cfDdConf": (f"{_CF}.agreement.doc2dial.confirmed_3.share", lambda x: pct(x, 0)),
    "cfHqConf": (f"{_CF}.agreement.housingqa.confirmed_3.share", lambda x: pct(x, 0)),
    "cfDdConfTwo": (f"{_CF}.agreement.doc2dial.confirmed_2.share", lambda x: pct(x, 0)),
    "cfHqConfTwo": (f"{_CF}.agreement.housingqa.confirmed_2.share", lambda x: pct(x, 0)),
    "cfSepKept": (f"{_CF}.k3.separation.separated.confirmed.value", pct),
    "cfCondOnlyLab": (f"{_CF}.k3.separation.condition_only.labels.value", pct),
    "cfCondOnlyConf": (f"{_CF}.k3.separation.condition_only.confirmed.value", pct),
    "cfRetGap": (f"{_CF}.k3.retrieval.gap.confirmed",
                 lambda d: f"{_pts(d['value'])} points, 95\\% CI {_pts(d['low'])} to {_pts(d['high'])}"),
    "cfMaxRecall": (f"{_CF}.k3.generation", lambda g: pct(max(x["recall"]["confirmed"]["value"] for x in g.values()))),
    "cfMaxRecallLab": (f"{_CF}.k3.generation", lambda g: pct(max(x["recall"]["labels"]["value"] for x in g.values()))),
    "cfRecallDiffMin": (f"{_CF}.k3.generation", lambda g: _pts(min(_recall_diffs(g)))),
    "cfRecallDiffMax": (f"{_CF}.k3.generation", lambda g: _pts(max(_recall_diffs(g)))),
    "cfRecallDiffMinTwo": (f"{_CF}.k2.generation", lambda g: _pts(min(_recall_diffs(g)))),
    "cfRecallDiffMaxTwo": (f"{_CF}.k2.generation", lambda g: _pts(max(_recall_diffs(g)))),
    "cfCtwoPopLab": (f"{_CF}.k3.c2.population_labels", integer), "cfCtwoPop": (f"{_CF}.k3.c2.population_confirmed", integer),
    "cfCtwoPopTwo": (f"{_CF}.k2.c2.population_confirmed", integer),
    "cfCtwoPopNoB": (f"{_CF}.without_B.c2.population_confirmed", integer),
    "cfCtwoLab": (f"{_CF}.k3.c2.pooled.labels_all", _ptsci), "cfCtwoSame": (f"{_CF}.k3.c2.pooled.labels", _ptsci),
    "cfCtwoConf": (f"{_CF}.k3.c2.pooled.confirmed", _ptsci), "cfCtwoConfTwo": (f"{_CF}.k2.c2.pooled.confirmed", _ptsci),
    "cfCtwoConfNoB": (f"{_CF}.without_B.c2.pooled.confirmed", _ptsci),
})
for _m in ("qwen7b", "llama8b"):
    for _s, _sn in (("top8", "Top"), ("gold", "Gold")):
        _b, _mn = f"adaptive_end_to_end.{_m}.{_s}", _GEN[_m]
        MACROS[f"adE{_sn}C{_mn}"] = (f"{_b}.conditional", short_effect)
        MACROS[f"adE{_sn}U{_mn}"] = (f"{_b}.unconditional", short_effect)
        MACROS[f"adE{_sn}CFull{_mn}"] = (f"{_b}.conditional", effect)
        MACROS[f"adE{_sn}Ctx{_mn}"] = (f"{_b}.adaptive.conditional.cond_in_context", pct)
        MACROS[f"adE{_sn}CtxBase{_mn}"] = (f"{_b}.fixed.conditional.cond_in_context", pct)


# A short form of every confirmatory effect, for prose beside Table 5 (which gives intervals and p-values).
MACROS.update({f"{n}Pt": (path, short_effect) for n, (path, fmt) in list(MACROS.items())
               if fmt is effect and ((path.startswith("confirmatory.")
                                      and (".family." in path or ".on_hosted." in path or path.endswith(".E1")))
                                     or path.startswith("ramdocs."))})


def _macro_name_ok(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z]+", name))


def write_numbers(results: dict, extra: dict[str, str] | None = None) -> int:
    lines = ["% Generated by study/report.py from results/results.json. Do not edit by hand."]
    missing = 0
    for name, (path, fmt) in MACROS.items():
        assert _macro_name_ok(name), name
        try:
            value = fmt(_get(results, path))
        except (KeyError, TypeError):
            value, missing = r"\textbf{??}", missing + 1
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
    for name, value in (extra or {}).items():
        assert _macro_name_ok(name), name
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
    NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return missing


TABLES = settings.REPO_ROOT / "paper" / "tables"

PROMPT_LABELS = {
    "v1": "lines stating unresolved requirements; no evidence field",
    "v2": "``usually []''; evidence field added",
    "v3": "``list every one of them''",
    "v4": "the benchmark's definition (frozen)",
}


def tuning_rows(results: dict) -> str:
    lines = []
    for p, label in PROMPT_LABELS.items():
        cells = []
        for m in ("qwen7b", "llama8b", "qwen27b"):
            row = results.get("tuning", {}).get(p, {}).get(m)
            if row is None:
                cells += ["--", "--"]
                continue
            c, u = row["conditional"]["f1_cond"], row["unconditional"]["f1_cond"]
            cells += [f"{100 * c:.1f} / {100 * u:.1f}", f"{100 * row['unconditional']['any_condition']:.0f}\\%"]
        lines.append(f"{p} & {label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


#: Table 3, written whole: \input cannot sit between rows of a tabular.
TUNING_TABLE = "\n".join([
    r"% Generated by study/report.py. Do not edit by hand.",
    r"\begin{table}[!htbp]\centering",
    r"\textbf{Table 3.} Generator wording on the tuning set with the gold chunks in context: F1 with conditions (\%) "
    r"on conditional (C) and unconditional (U) questions, and the share of unconditional answers that name any "
    r"condition. Qwen3.8-27B on a fixed 60-question sample of the tuning set.\\\vspace{5pt}",
    r"{\fontsize{9}{10.5}\selectfont",
    r"\begin{tabular}{L{1.15cm}L{4.05cm}P{1.45cm}P{1.0cm}P{1.45cm}P{1.0cm}P{1.45cm}P{1.0cm}}",
    r"\toprule",
    r" & & \multicolumn{2}{c}{\textbf{Qwen2.5-7B}} & \multicolumn{2}{c}{\textbf{Llama-3.1-8B}} "
    r"& \multicolumn{2}{c}{\textbf{Qwen3.8-27B}} \\",
    r"\textbf{Prompt} & \textbf{Instruction for conditions} & C / U & cond. on U & C / U & cond. on U "
    r"& C / U & cond. on U \\",
    r"\midrule",
    "%ROWS%" + r"\bottomrule",
    r"\end{tabular}",
    r"}",
    r"\end{table}",
    "",
])


#: Display names, as in Table 2.
LABEL = {
    "closed": r"\texttt{closed-book}", "gold": r"\texttt{gold}",
    "gold_nocondel": r"\texttt{gold\,$-$\,cond.\ elements}", "gold_nocondchk": r"\texttt{gold\,$-$\,cond.-only chunks}",
    "goldpad8": r"\texttt{gold\,+\,distractors}", "top3": r"\texttt{top-3}", "top8": r"\texttt{top-8}",
    "rr8to3": r"\texttt{rerank-3}", "nli": r"\texttt{NLI filter}", "crs": r"\texttt{ConflictRAG-style}",
    "grade": r"\texttt{relevance grading}", "select": r"\texttt{listwise selection}", "adj": r"\texttt{adjacent}",
    "page": r"\texttt{page}", "qc0": r"\texttt{completion (untrained)}", "qc": r"\texttt{completion (pre-reg.\ $\tau$)}",
    "full": r"\texttt{full context}", "oracle": r"\texttt{oracle discard}", "rr3": r"\texttt{rerank-3}",
    "qcclean": r"\texttt{completion}", "sentwin": r"\texttt{sentence window}",
    "parentchild": r"\texttt{parent-child}", "hier": r"\texttt{hierarchical}", "qexp": r"\texttt{query expansion}",
}
#: Marks in the end-to-end table: exploratory in the plan, and added in revision.
E2E_MARK = {"top3": r"$^\dagger$", "select": r"$^\dagger$", "adj": r"$^\dagger$", "page": r"$^\dagger$",
            "qc0": r"$^\dagger$", "qcclean": r"$^\ddagger$"}
DESIGN_ROWS = ("sentwin", "parentchild", "hier", "qexp")
E2E_GROUPS = (
    ("Oracle ladder", ("closed", "gold", "gold_nocondel", "gold_nocondchk", "goldpad8")),
    ("Retrieval", ("top3", "top8")),
    ("Evidence-reducing operators", ("rr8to3", "nli", "crs", "select")),
    ("Context completion", ("adj", "page", "qc0", "qcclean", "qc")),
)
DASH = "--"


def _p(x, places: int = 1) -> str:
    return DASH if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{places}f}"


def _signed(x: float) -> str:
    v = round(100 * x, 1)
    return "0.0" if v == 0 else f"{v:+.1f}".replace("-", "$-$")


def _pval(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def e2e_rows(results: dict) -> str:
    cells = results.get("end_to_end", {}).get("eval", {})
    lines = []
    for title, systems_ in E2E_GROUPS:
        lines.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{title}}}}}\\")
        for s in systems_:
            vals = []
            for m in LOCAL_MODELS:
                if s in DESIGN_ROWS:
                    d = results.get("baselines", {}).get("e2e", {}).get(m, {}).get(s, {})
                    c = d.get("conditional", {}).get("a_stats", {})
                    u = d.get("unconditional", {}).get("a_stats", {})
                else:
                    row = cells.get(m, {}).get(s)
                    c, u = (row or {}).get("conditional", {}), (row or {}).get("unconditional", {})
                vals += [_p(c.get("f1_cond")), _p(c.get("cond_noticed")), _p(u.get("f1_cond"))]
            lines.append(f"{LABEL[s]}{E2E_MARK.get(s, '')} & " + " & ".join(vals) + r" \\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


E2E_TABLE = "\n".join([
    r"% Generated by study/report.py. Do not edit by hand.",
    r"\begin{table}[!htbp]\centering",
    r"\textbf{Table 6.} End-to-end results on the evaluation set (\%). $^\dagger$\,Exploratory; "
    r"$^\ddagger$\,clean threshold protocol, primary for completion.\\\vspace{5pt}",
    r"{\fontsize{9}{10.5}\selectfont",
    r"\begin{tabular}{L{4.6cm}P{1.35cm}P{1.35cm}P{1.35cm}P{1.35cm}P{1.35cm}P{1.35cm}}",
    r"\toprule",
    r" & \multicolumn{3}{c}{\textbf{Qwen2.5-7B}} & \multicolumn{3}{c}{\textbf{Llama-3.1-8B}} \\",
    r"\textbf{System} & F1c (C) & cited & F1c (U) & F1c (C) & cited & F1c (U) \\",
    r"\midrule",
    "%ROWS%" + r"\bottomrule",
    r"\end{tabular}",
    r"}",
    r"\end{table}",
    "",
])

CONFIRM_LABEL = {
    "C1": ("gold vs.\\ cond.\\ elements deleted", "C"), "C2": ("gold vs.\\ cond.-only chunks removed", "C$_{\\mathrm{o}}$"),
    "C3": ("gold + distractors vs.\\ top-8", "C"), "C4": ("rerank-3 vs.\\ top-8", "C"),
    "C5": ("NLI filter vs.\\ top-8", "C"), "C6": ("ConflictRAG-style vs.\\ top-8", "C"),
    "C7": ("completion vs.\\ top-8", "C"), "C8": ("completion vs.\\ top-8 (non-inferiority)", "U"),
    "C7p": ("completion vs.\\ top-8, pre-registered $\\tau$", "C"),
    "C8p": ("the same, non-inferiority", "U"),
}
CONFIRM_ID = {"C7p": "C7$^{\\mathrm{p}}$", "C8p": "C8$^{\\mathrm{p}}$"}


def confirm_rows(results: dict) -> str:
    conf = results.get("confirmatory", {})
    lines = []
    for cid, (label, pop) in CONFIRM_LABEL.items():
        vals = []
        for m in LOCAL_MODELS:
            r = conf.get(m, {})
            clean = results.get("clean_threshold", {}).get("e2e", {}).get(m, {})
            # C7 and C8 report the clean threshold protocol (primary); C7p and C8p the pre-registered one.
            x = {"C7": clean.get("vs_top8_conditional"), "C8": clean.get("vs_top8_unconditional"),
                 "C8p": r.get("C8"), "C7p": r.get("family", {}).get("C7")}.get(cid) or r.get("family", {}).get(cid)
            if x is None or not x.get("complete"):
                vals += [DASH, DASH]
                continue
            vals.append(f"{_signed(x['diff'])} [{_signed(x['low'])}, {_signed(x['high'])}]")
            if cid in ("C8", "C8p"):
                vals.append("met" if x["non_inferior"] else "not met")
            else:
                vals.append(_pval(x["p_holm"]) if "p_holm" in x else DASH)
        if cid == "C7p":
            lines.append(r"\midrule")
        lines.append(f"{CONFIRM_ID.get(cid, cid)} & {label} & {pop} & " + " & ".join(vals) + r" \\")
    return "\n".join(lines) + "\n"


CONFIRM_TABLE = "\n".join([
    r"% Generated by study/report.py. Do not edit by hand.",
    r"\begin{table}[!htbp]\centering",
    r"\textbf{Table 7.} Confirmatory comparisons: difference in F1 with conditions (points) with 95\% interval, "
    r"and Holm-adjusted $p$ or, for the non-inferiority tests C8 and C8$^{\mathrm{p}}$, whether the margin of "
    r"$-2$ points is met. C$_{\mathrm{o}}$: conditional questions with a condition-only gold chunk.\\\vspace{5pt}",
    r"{\fontsize{9}{10.5}\selectfont",
    r"\begin{tabular}{L{0.6cm}L{3.95cm}P{0.85cm}P{2.65cm}P{1.05cm}P{2.65cm}P{1.05cm}}",
    r"\toprule",
    r" & & & \multicolumn{2}{c}{\textbf{Qwen2.5-7B}} & \multicolumn{2}{c}{\textbf{Llama-3.1-8B}} \\",
    r"\textbf{ID} & \textbf{Comparison} & \textbf{Pop.} & diff.\ [95\% CI] & $p_{\mathrm{Holm}}$ / NI "
    r"& diff.\ [95\% CI] & $p_{\mathrm{Holm}}$ / NI \\",
    r"\midrule",
    "%ROWS%" + r"\bottomrule",
    r"\end{tabular}",
    r"}",
    r"\end{table}",
    "",
])

HOSTED_SYSTEMS = ("gold", "gold_nocondchk", "top8", "qcclean", "qc")


def hosted_rows(results: dict) -> str:
    cells = results.get("end_to_end", {}).get("hosted", {})
    lines = []
    for s in HOSTED_SYSTEMS:
        vals = []
        for m in HOSTED_MODELS:
            row = cells.get(m, {}).get(s, {})
            c, u = row.get("conditional", {}), row.get("unconditional", {})
            full_c = c.get("n") == 150
            vals += [_p(c.get("f1_cond")) if full_c else DASH, _p(c.get("cond_noticed")) if full_c else DASH,
                     _p(u.get("f1_cond")) if u.get("n") == 100 else DASH]
        lines.append(f"{LABEL[s]} & " + " & ".join(vals) + r" \\")
    lines.append(r"\midrule")
    conf = results.get("confirmatory", {})
    for label, key in ((r"\texttt{gold}, C$_{\mathrm{o}}$ only", "a"),
                       (r"\texttt{gold\,$-$\,cond.-only chunks}, C$_{\mathrm{o}}$ only", "b")):
        vals = []
        for m in HOSTED_MODELS:
            c2 = conf.get(m, {}).get("family", {}).get("C2")
            vals += [_p(c2[key]) if c2 and c2.get("complete") else DASH, DASH, DASH]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    return "\n".join(lines) + "\n"


HOSTED_TABLE = "\n".join([
    r"% Generated by study/report.py. Do not edit by hand.",
    r"\begin{table}[!htbp]\centering",
    r"\textbf{Table 10.} Hosted generators on the stratified subsample (\%); the last two rows cover the "
    r"\hCondOnlyN{} conditional questions with a condition-only gold chunk (C$_{\mathrm{o}}$). Completion of gpt-oss-20b and "
    r"Gemma-4-31B ran on Groq and the Gemini API and is tested against their top 8 there."
    r"\\\vspace{5pt}",
    r"{\fontsize{9}{10.5}\selectfont",
    r"\begin{tabular}{L{5.05cm}P{0.69cm}P{0.69cm}P{0.69cm}P{0.69cm}P{0.69cm}P{0.69cm}P{0.69cm}P{0.69cm}P{0.69cm}}",
    r"\toprule",
    r" & \multicolumn{3}{c}{\textbf{gpt-oss-20b}} & \multicolumn{3}{c}{\textbf{Gemma-4-31B}} "
    r"& \multicolumn{3}{c}{\textbf{Nemotron-3-Ultra}} \\",
    r"\textbf{System} & C & cited & U & C & cited & U & C & cited & U \\",
    r"\midrule",
    "%ROWS%" + r"\bottomrule",
    r"\end{tabular}",
    r"}",
    r"\end{table}",
    "",
])

RAM_SYSTEMS = ("full", "oracle", "rr3", "nli", "crs", "grade", "select")


def ram_rows(results: dict) -> str:
    ram = results.get("ramdocs", {})
    lines = []
    for s in RAM_SYSTEMS:
        vals = []
        for m in LOCAL_MODELS:
            d = ram.get(m, {}).get(s, {})
            full = d.get("all", {}).get("n") == 500
            vals += [_p(d["all"]["correct"]) if full else DASH,
                     _p(d["misinfo"]["correct"]) if full else DASH,
                     _p(d["misinfo"]["any_wrong"]) if full else DASH]
        lines.append(f"{LABEL[s]} & " + " & ".join(vals) + r" \\")
    return "\n".join(lines) + "\n"


RAM_TABLE = "\n".join([
    r"% Generated by study/report.py. Do not edit by hand.",
    r"\begin{table}[!htbp]\centering",
    r"\textbf{Table 10.} The same operators on RAMDocs: strict accuracy (\%) on all questions and on those with "
    r"misinformation (MI), and MI answers that state a wrong answer (\%).\\\vspace{5pt}",
    r"{\fontsize{9}{10.5}\selectfont",
    r"\begin{tabular}{L{4.0cm}P{1.45cm}P{1.45cm}P{1.45cm}P{1.45cm}P{1.45cm}P{1.45cm}}",
    r"\toprule",
    r" & \multicolumn{3}{c}{\textbf{Qwen2.5-7B}} & \multicolumn{3}{c}{\textbf{Llama-3.1-8B}} \\",
    r"\textbf{System} & all & MI & wrong (MI) & all & MI & wrong (MI) \\",
    r"\midrule",
    "%ROWS%" + r"\bottomrule",
    r"\end{tabular}",
    r"}",
    r"\end{table}",
    "",
])


DEC_MODELS = (("eval", "qwen7b", "Qwen2.5-7B"), ("eval", "llama8b", "Llama-3.1-8B"), ("hosted", "oss20b", "gpt-oss-20b"),
              ("hosted", "gemma31b", "Gemma-4-31B"), ("hosted", "nemotron", "Nemotron-3-Ultra"))


def dec_rows(results: dict) -> str:
    gen = results.get("diagnostics", {}).get("generation", {})
    lines = []
    for qset, key, name in DEC_MODELS:
        vals = []
        for s in ("gold", "top8"):
            d = gen.get(qset, {}).get(key, {}).get(s)
            vals += [_p(d["as_condition"]) if d else DASH, _p(d["evidence_only"]) if d else DASH,
                     _p(d["not_cited"]) if d else DASH]
        d = gen.get(qset, {}).get(key, {}).get("gold")
        vals += [_p(d["spurious_share"]) if d else DASH, _p(d["spurious_answer_lines"]) if d else DASH]
        e2e = results.get("end_to_end", {}).get(qset, {}).get(key, {}).get("gold", {})
        c, u = e2e.get("conditional", {}), e2e.get("unconditional", {})
        vals += [_p(c["f1"]) if "f1" in c else DASH, _p(c["em_cond"]) if "em_cond" in c else DASH,
                 _p(u["any_condition"]) if "any_condition" in u else DASH]
        lines.append(f"{name} & " + " & ".join(vals) + r" \\")
    return "\n".join(lines) + "\n"


DEC_TABLE = "\n".join([
    r"% Generated by study/report.py. Do not edit by hand.",
    r"\begin{table}[!htbp]\centering",
    r"\textbf{Table 8.} How each generator cites the gold conditions in its context: as conditions (Cond.; with the "
    r"gold chunks, the condition recall), only as evidence (Ev.) or not at all (None); its spurious conditions (Spur.; "
    r"Ans.: stating the answer), answer F1, exact match with conditions (EM$_c$) and unconditional answers naming a "
    r"condition (FC) (\%; local generators on the evaluation set, hosted ones on the subsample).\\\vspace{5pt}",
    r"{\fontsize{9}{10.5}\selectfont\setlength{\tabcolsep}{3.8pt}",
    r"\begin{tabular}{L{2.7cm}" + r"P{0.84cm}" * 11 + "}",
    r"\toprule",
    r" & \multicolumn{3}{c}{\textbf{gold}} & \multicolumn{3}{c}{\textbf{top-8}} & \multicolumn{5}{c}{\textbf{gold}} \\",
    r"\textbf{Generator} & Cond. & Ev. & None & Cond. & Ev. & None & Spur. & Ans. & F1 & EM$_c$ & FC \\",
    r"\midrule",
    "%ROWS%" + r"\bottomrule",
    r"\end{tabular}",
    r"}",
    r"\end{table}",
    "",
])


PROMPT_ROWS = {
    "v4": "frozen: the benchmark's definition",
    "extract": "direct condition extraction",
    "pairing": "answer--condition pairing",
    "coc": "chain-of-condition reasoning",
    "applicability": "applicability check per line",
    "evidence": "evidence first, roles labelled",
}
PROMPT_MODELS = (("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"), ("nemotron", "Nemotron-3-Ultra"))


#: Generation controls added as rows of Table 4: (label, where the row lives in results.json, after which prompt).
#: The demonstration sets have their own table (Table 5).
CONTROL_ROWS = (("extract--judge--verify", ("ejv", "ejv"), "evidence"),)


def _prompt_cells(row) -> list[str]:
    if row is None:
        return [DASH, DASH, DASH]
    c, u = row["conditional"], row["unconditional"]
    return [_p(c["cond_recall"]), _p(u["any_condition"]), f"{_p(c['f1_cond'])} / {_p(u['f1_cond'])}"]


def prompt_rows(results: dict) -> str:
    pr, ctl = results.get("prompt_robustness", {}), results.get("controls", {})
    lines = []
    for p, label in PROMPT_ROWS.items():
        lines.append(f"{label} & " + " & ".join(c for m, _ in PROMPT_MODELS for c in _prompt_cells(pr.get(m, {}).get(p)))
                     + r" \\")
        for clabel, (group, name), after in CONTROL_ROWS:
            if after != p or not any(ctl.get(group, {}).get(m) for m, _ in PROMPT_MODELS):
                continue
            lines.append(f"{clabel} & " + " & ".join(
                c for m, _ in PROMPT_MODELS for c in _prompt_cells(ctl.get(group, {}).get(m, {}).get(name))) + r" \\")
    return "\n".join(lines) + "\n"


PROMPT_TABLE = "\n".join([
    r"% Generated by study/report.py. Do not edit by hand.",
    r"\begin{table}[!htbp]\centering",
    r"\textbf{Table 4.} Generation strategies with the gold chunks in context (hosted subsample, \%): condition "
    r"recall (Rec.), unconditional answers naming a condition (on U) and F1 with conditions (F1c).\\\vspace{5pt}",
    r"{\fontsize{9}{10.5}\selectfont",
    r"\setlength{\tabcolsep}{2.5pt}",
    r"\begin{tabular}{L{4.9cm}P{0.62cm}P{0.62cm}P{1.7cm}P{0.62cm}P{0.62cm}P{1.7cm}P{0.62cm}P{0.62cm}P{1.7cm}}",
    r"\toprule",
    r" & \multicolumn{3}{c}{\textbf{Qwen2.5-7B}} & \multicolumn{3}{c}{\textbf{Llama-3.1-8B}} "
    r"& \multicolumn{3}{c}{\textbf{Nemotron-3-Ultra}} \\",
    r"\textbf{Prompting strategy} & Rec. & on U & F1c C / U & Rec. & on U & F1c C / U & Rec. & on U & F1c C / U \\",
    r"\midrule",
    "%ROWS%" + r"\bottomrule",
    r"\end{tabular}",
    r"}",
    r"\end{table}",
    "",
])


DEMO_GENERATORS = {"qwen7b": "Qwen2.5-7B", "llama8b": "Llama-3.1-8B", "gemma31b": "Gemma-4-31B$^{\\ast}$",
                   "nemotron": "Nemotron-3-Ultra"}
DEMO_PROMPTS = {"frozen": "Frozen prompt", "extract": "Direct condition extraction"}


def _mean_sd(v: dict) -> str:
    return f"{_p(v['mean'])}\\,$\\pm$\\,{_p(v['sd'])}"


def demo_rows(results: dict) -> str:
    from study.round8 import DEMO_ROWS

    dv = results.get("demo_variability", {})
    lines, prompt = [], None
    for m, p in DEMO_ROWS:
        if p != prompt:
            lines.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{DEMO_PROMPTS[p]}}}}} \\\\")
            prompt = p
        row = dv.get(f"{m}_{p}")
        if row is None:
            lines.append(f"\\quad {DEMO_GENERATORS[m]} & " + " & ".join([DASH] * 8) + r" \\")
            continue
        c = (row["conditional_cond_precision"], row["conditional_cond_recall"], row["conditional_f1_cond"],
             row["unconditional_f1_cond"], row["unconditional_any_condition"])
        big = row["largest"]
        lines.append(f"\\quad {DEMO_GENERATORS[m]} & {row['n_sets']} & " + " & ".join(_mean_sd(v) for v in c)
                     + f" & {_p(row['same_conditions'])} & {_pts(big['diff'])} [{_pts(big['low'])}, {_pts(big['high'])}]"
                     + r" \\")
    return "\n".join(lines) + "\n"


DEMO_TABLE = "\n".join([
    r"% Generated by study/report.py. Do not edit by hand.",
    r"\begin{table}[!htbp]\centering",
    r"\textbf{Table 5.} Variability across demonstration sets, gold chunks (hosted subsample, \%): mean\,$\pm$\,SD of "
    r"condition precision and recall, F1c on conditional (C) and unconditional (U) questions and U answers naming a "
    r"condition; questions given identical conditions by every set (Same); the largest F1c C difference between two sets "
    r"[95\% CI]. Set 1 is published; sets 2 and 3 share two of four examples, 4 and 5 none. $^{\ast}$Gemini API."
    r"\\\vspace{5pt}",
    r"{\fontsize{9}{10.5}\selectfont",
    r"\setlength{\tabcolsep}{2.5pt}",
    r"\begin{tabular}{L{2.85cm}P{0.55cm}P{1.5cm}P{1.5cm}P{1.5cm}P{1.5cm}P{1.5cm}P{0.85cm}P{2.55cm}}",
    r"\toprule",
    r"\textbf{Generator} & Sets & Prec. & Rec. & F1c C & F1c U & on U & Same & Largest $\Delta$F1c C \\",
    r"\midrule",
    "%ROWS%" + r"\bottomrule",
    r"\end{tabular}",
    r"}",
    r"\end{table}",
    "",
])


AGREEMENT_NAMES = {"conditionalqa": "ConditionalQA", "housingqa": "HousingQA", "trials": "TrialGPT",
                   "doc2dial": "doc2dial", "dnli": "Defeasible NLI", "sharc": "ShARC", "microtext": "Microtexts",
                   "conflicts": "CONFLICTS"}


def agreement_rows(results: dict) -> str:
    """Table 12: who made each collection's labels, the agreement published for them, and the agreement of the
    study's three annotators with each other and with the collection's label (``--`` until the sheets are in)."""
    ag = _agreement
    da = results.get("domain_agreement", {}).get("collections", {})
    lines = []
    for title, names in ((r"Stage collections: line is answer, condition or neither", ag.STAGE),
                         (r"Transfer collections: candidate qualifies the anchor or not", ag.TRANSFER)):
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for c in names:
            by, pub = ag.table_source(c)
            s = da.get(c)
            here = f"{_K2(s['fleiss'])} [{_K2(s['fleiss_lo'])}, {_K2(s['fleiss_hi'])}]" if s else DASH
            vs = _K2(s["vs_benchmark_kappa"]) if s and s.get("vs_benchmark_kappa") is not None else DASH
            lines.append(f"\\quad {AGREEMENT_NAMES[c]} & {by} & {pub} & {here} & {vs} \\\\")
    return "\n".join(lines) + "\n"


AGREEMENT_TABLE = "\n".join([
    r"% Generated by study/report.py. Do not edit by hand.",
    r"\begin{table}[!htbp]\centering",
    r"\textbf{Table 12.} Who labelled each collection, the agreement reported, Fleiss' $\kappa$ of this study's "
    r"first three annotators (95\% interval over items) and Cohen's $\kappa$ of their majority with the label."
    r"\\\vspace{5pt}",
    r"{\fontsize{9}{10.5}\selectfont",
    r"\setlength{\tabcolsep}{2.5pt}",
    r"\begin{tabular}{L{2.35cm}L{4.0cm}L{4.3cm}P{2.6cm}P{1.75cm}}",
    r"\toprule",
    r"\textbf{Collection} & \textbf{Labelled by} & \textbf{Published agreement} & \textbf{This study} & "
    r"\textbf{Majority} \\",
    r"\midrule",
    "%ROWS%" + r"\bottomrule",
    r"\end{tabular}",
    r"}",
    r"\end{table}",
    "",
])


def write_tables(results: dict) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, template, rows in (("tuning", TUNING_TABLE, tuning_rows), ("prompts", PROMPT_TABLE, prompt_rows),
                                 ("demos", DEMO_TABLE, demo_rows),
                                 ("endtoend", E2E_TABLE, e2e_rows),
                                 ("confirm", CONFIRM_TABLE, confirm_rows), ("hosted", HOSTED_TABLE, hosted_rows),
                                 ("ramdocs", RAM_TABLE, ram_rows), ("decomposition", DEC_TABLE, dec_rows),
                                 ("agreement", AGREEMENT_TABLE, agreement_rows)):
        (TABLES / f"{name}.tex").write_text(template.replace("%ROWS%", rows(results)), encoding="utf-8")
    if _CF in results:                    # the round-2 annotation: Table 13, and the letter's tables
        (TABLES / "confirmed.tex").write_text(_confirmed.paper_table(results[_CF]), encoding="utf-8")
        for name, md in _confirmed.letter_tables(results[_CF]).items():
            (TABLES / f"{name}.md").write_text(md, encoding="utf-8")


def main() -> int:
    results = build()
    write_tables(results)
    missing = write_numbers(results)
    print(f"wrote {RESULTS.relative_to(settings.REPO_ROOT)} and {NUMBERS.relative_to(settings.REPO_ROOT)}"
          f" ({len(MACROS)} macros, {missing} not yet available)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
