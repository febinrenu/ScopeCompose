"""Model-free analyses added for the journal revision (TCSST-26-797; exploratory).

``chunking``      Chunking designs measured against the annotation (R1.3, R2.2): fixed 150-word packing
                  (the study's baseline), section-aware, rule-exception association and semantic
                  breakpoint chunking; separation, condition-only chunks, index size and condition
                  coverage at the top 8's word budget.

    python -m study.round7 breaks      # semantic breakpoints from the cached element embeddings
    python -m study.round7 rankings    # hybrid rankings for the new chunkings (Contriever + BM25)

Report sections are registered in ``study.report`` (``SECTIONS``).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from functools import lru_cache

import numpy as np

from study import cqa, systems
from study.retrieve import ARTIFACTS

CHUNKING = ARTIFACTS / "chunking"
INDEX_COST = CHUNKING / "index_cost.json"
#: A neighbouring pair of elements whose embedding similarity falls in the lowest 2% of all such
#: pairs in the corpus starts a new chunk (the percentile rule of common semantic chunkers), which
#: gives chunks of about the size of the fixed and rule-exception chunkings.
SEMANTIC_PERCENTILE = 2
DESIGNS = (("fixed", 150), ("section", 150), ("rulex", 150), ("semantic", 150))


# --------------------------------------------------------------------------- #
# Semantic breakpoints and rankings
# --------------------------------------------------------------------------- #


def semantic_breaks(percentile: float = SEMANTIC_PERCENTILE) -> dict:
    """Break before element ``i`` of a page when cos(e[i-1], e[i]) is below the corpus percentile.
    Uses the element embeddings cached by ``study.baselines`` (same Contriever model as retrieval)."""
    z = np.load(ARTIFACTS / "embeddings" / "cqa_elements.npz", allow_pickle=False)
    emb = z["emb"].astype(np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    docs = cqa.documents()
    if sum(len(d.elements) for d in docs) != len(emb):
        raise RuntimeError("element embeddings do not match the corpus")
    sims: list[tuple[int, int, float]] = []
    pos = 0
    for d in docs:
        for i in range(1, len(d.elements)):
            sims.append((d.index, i, float(emb[pos + i - 1] @ emb[pos + i])))
        pos += len(d.elements)
    cut = float(np.percentile([s for _, _, s in sims], percentile))
    out: dict[str, list[int]] = {}
    for doc, i, s in sims:
        if s < cut:
            out.setdefault(str(doc), []).append(i)
    CHUNKING.mkdir(parents=True, exist_ok=True)
    cqa.SEMANTIC_BREAKS.write_text(json.dumps(out, sort_keys=True), encoding="utf-8")
    cqa._semantic_breaks.cache_clear()
    return {"threshold": cut, "breaks": sum(len(v) for v in out.values()), "pairs": len(sims)}


def build_rankings(designs=DESIGNS) -> dict:
    """Hybrid rankings for the new chunkings, with the time to index each (BM25 + Contriever)."""
    from study import retrieve

    cost = json.loads(INDEX_COST.read_text(encoding="utf-8")) if INDEX_COST.exists() else {}
    qs = cqa.eval_questions() + cqa.tuning_questions()
    for strategy, words in designs:
        tag = retrieve.tag(words, strategy)
        if retrieve.rankings_path("hybrid", words, strategy).exists() and tag in cost:
            continue
        t0 = time.time()
        r = retrieve.retriever(words, strategy)
        _ = r.sparse, r.dense                      # build both indexes
        t_index = time.time() - t0
        cached = (ARTIFACTS / "embeddings" / f"cqa_{tag}.npz").exists()
        t1 = time.time()
        retrieve.build_rankings(qs, ranker="hybrid", words=words, strategy=strategy)
        cost.setdefault(tag, {"index_seconds": round(t_index, 1), "embeddings_cached_before": cached,
                              "rank_seconds": round(time.time() - t1, 1)})
    CHUNKING.mkdir(parents=True, exist_ok=True)
    INDEX_COST.write_text(json.dumps(cost, indent=1, sort_keys=True), encoding="utf-8")
    return cost


# --------------------------------------------------------------------------- #
# Report sections
# --------------------------------------------------------------------------- #


def _budget_context(q: cqa.Question, env: systems.Env, budget: int) -> set[str]:
    """Chunks in rank order while they fit the word budget (the first always does)."""
    shown: set[str] = set()
    used = 0
    for c in env.ranked(q):
        if used and used + c.n_words > budget:
            break
        shown |= set(c.elements)
        used += c.n_words
    return shown


def time_chunkers(repeats: int = 5, designs=DESIGNS) -> dict:
    """Wall-clock seconds of one chunking pass over the whole corpus, per strategy (median of ``repeats``;
    semantic breakpoints read from their cached element embeddings), stored with the index costs."""
    docs = cqa.documents()
    cost = json.loads(INDEX_COST.read_text(encoding="utf-8")) if INDEX_COST.exists() else {}
    for strategy, words in designs:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for d in docs:
                cqa.chunk_doc(d, words=words, strategy=strategy)
            times.append(time.perf_counter() - t0)
        cost.setdefault(f"{strategy}{words}", {})["pass_seconds"] = round(st.median(times), 3)
    INDEX_COST.write_text(json.dumps(cost, indent=1, sort_keys=True), encoding="utf-8")
    return cost


def chunking(designs=DESIGNS) -> dict:
    base = systems.Env()
    qs = cqa.eval_questions(["conditional"])
    budgets = {q.id: sum(c.n_words for c in base.ranked(q)[:systems.DEFAULT_K]) for q in qs}
    cost = json.loads(INDEX_COST.read_text(encoding="utf-8")) if INDEX_COST.exists() else {}
    out: dict = {}
    for strategy, words in designs:
        chunks = cqa.chunks(words, strategy)
        env = systems.Env(words, strategy, "hybrid")
        from study.report import separation

        sep_all = separation(words, strategy)["conditional"]       # as the paper: all labelled questions
        cov = cov_tot = complete = 0
        top8_cov = top8_tot = top8_words = 0
        for q in qs:
            shown = _budget_context(q, env, budgets[q.id])
            c, a = set(q.conditions), set(q.answer_evidence)
            cov, cov_tot = cov + len(c & shown), cov_tot + len(c)
            complete += (c | a) <= shown
            t8 = {el for ch in env.ranked(q)[:systems.DEFAULT_K] for el in ch.elements}
            top8_cov, top8_tot = top8_cov + len(c & t8), top8_tot + len(c)
            top8_words += sum(ch.n_words for ch in env.ranked(q)[:systems.DEFAULT_K])
        tag = f"{strategy}{words}"
        out[strategy] = {"separated": sep_all["separated"], "condition_only": sep_all["condition_only"],
                         "n_chunks": len(chunks),
                         "mean_words": st.fmean(c.n_words for c in chunks),
                         "coverage_budget": cov / cov_tot, "complete_budget": complete / len(qs),
                         "coverage_top8": top8_cov / top8_tot, "words_top8": top8_words / len(qs),
                         "index_seconds": cost.get(tag, {}).get("index_seconds"),
                         "pass_seconds": cost.get(tag, {}).get("pass_seconds")}
    out["budget_words"] = st.fmean(budgets.values())
    out["n_elements"] = sum(len(d.elements) for d in cqa.documents())
    return out


# --------------------------------------------------------------------------- #
# A3: the contradiction filter across thresholds and NLI backbones
# --------------------------------------------------------------------------- #

NLI_SENS = ARTIFACTS / "operators" / "nli_sensitivity.json"
NLI_BACKBONES = {
    "deberta-v3-base": "cross-encoder/nli-deberta-v3-base",          # the study's filter
    "deberta-v3-large": "cross-encoder/nli-deberta-v3-large",
    "roberta-base": "cross-encoder/nli-roberta-base",
    "deberta-v3-large-mfal": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
}
NLI_THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
MNLI_N = 2000


def _gold_pairs(q: cqa.Question, env: systems.Env) -> list[tuple[str, str]]:
    """(condition-only chunk, answer chunk) pairs of the question's gold: a rule and its condition apart."""
    g = env.gold(q)
    return [(c, a) for c in sorted(g.condition_only_chunks) for a in sorted(g.answer_chunks)]


def nli_scores(name: str) -> dict:
    """Contradiction scores under one backbone: the top-8 pool of every conditional evaluation question
    (both directions of every pair), its gold condition-answer chunk pairs, and MNLI accuracy."""
    from detection.nli import CrossEncoderNLI
    import dataclasses

    from study import operators

    have = json.loads(NLI_SENS.read_text(encoding="utf-8")) if NLI_SENS.exists() else {}
    if name in have and "mnli" in have[name]:
        return have[name]
    nli = CrossEncoderNLI(model_name=NLI_BACKBONES[name])
    nli.spec = dataclasses.replace(nli.spec, max_seq_length=512, batch_size=16)
    env = systems.Env()
    store = operators.load_store()
    rec: dict = {"pools": {}, "gold": {}}
    for q in cqa.eval_questions(["conditional"]):
        if name == "deberta-v3-base":
            rec["pools"][q.id] = store[q.id]["contradiction"]          # the study's own scores
        else:
            rec["pools"][q.id] = _matrix(nli, q, env)
        pairs = _gold_pairs(q, env)
        if pairs:
            fwd = nli.score_batch([(env.chunk(c).text, env.chunk(a).text) for c, a in pairs])
            bwd = nli.score_batch([(env.chunk(a).text, env.chunk(c).text) for c, a in pairs])
            rec["gold"][q.id] = [[c, a, round(f.contradiction, 4), round(b.contradiction, 4)]
                                 for (c, a), f, b in zip(pairs, fwd, bwd)]
    rec["mnli"] = _mnli_accuracy(nli)
    have[name] = rec
    NLI_SENS.parent.mkdir(parents=True, exist_ok=True)
    NLI_SENS.write_text(json.dumps(have), encoding="utf-8")
    return rec


def _matrix(nli, q: cqa.Question, env: systems.Env) -> list[list[float]]:
    ps = env.ranked(q)[:systems.DEFAULT_K]
    n = len(ps)
    pairs = [(ps[i].text, ps[j].text) for i in range(n) for j in range(n) if i != j]
    scores = iter(nli.score_batch(pairs))
    return [[0.0 if i == j else round(next(scores).contradiction, 4) for j in range(n)] for i in range(n)]


def _mnli_accuracy(nli) -> dict:
    from datasets import load_dataset

    ds = load_dataset("nyu-mll/glue", "mnli", split="validation_matched")
    idx = sorted(np.random.default_rng(0).choice(len(ds), MNLI_N, replace=False).tolist())
    rows = [ds[i] for i in idx]
    scores = nli.score_batch([(r["premise"], r["hypothesis"]) for r in rows])
    names = ("entailment", "neutral", "contradiction")          # GLUE MNLI label ids 0, 1, 2
    pred = [max(range(3), key=lambda k: getattr(s, names[k])) for s in scores]
    return {"n": MNLI_N, "accuracy": sum(p == r["label"] for p, r in zip(pred, rows)) / MNLI_N}


def _survival(decide) -> dict:
    """Share of the retrieved gold condition and answer chunks a reducer removes (as the paper's
    operator survival), and the share of conditional questions whose top 8 it changes."""
    env = systems.Env()
    changed, cond, ans = [], [], []
    for q in cqa.eval_questions(["conditional"]):
        g = env.gold(q)
        top8 = [c.id for c in env.ranked(q)[:systems.DEFAULT_K]]
        kept = set(decide(q, top8))
        changed.append(kept != set(top8))
        pc, pa = g.condition_chunks & set(top8), g.answer_chunks & set(top8)
        if pc:
            cond.append(len(pc - kept) / len(pc))
        if pa:
            ans.append(len(pa - kept) / len(pa))
    return {"changed": st.fmean(changed), "condition_dropped": st.fmean(cond), "answer_dropped": st.fmean(ans)}


def nli_sensitivity() -> dict:
    from study import operators

    if not NLI_SENS.exists():
        raise FileNotFoundError(f"{NLI_SENS} is missing; run `python -m study.round7 nli`")
    data = json.loads(NLI_SENS.read_text(encoding="utf-8"))
    out: dict = {}
    for name in NLI_BACKBONES:
        if name not in data:
            continue
        rec, row = data[name], {"mnli": data[name]["mnli"]["accuracy"]}
        gold = [max(f, b) for pairs in rec["gold"].values() for _, _, f, b in pairs]
        for t in NLI_THRESHOLDS:
            s = _survival(lambda q, top8: operators.nli_filter([operators.P(i, "") for i in top8],
                                                               rec["pools"][q.id], threshold=t).kept)
            row[f"t{int(t * 10)}"] = {**s, "exception_contradiction": st.fmean(x >= t for x in gold)}
        row["n_gold_pairs"] = len(gold)
        out[name] = row
    for t in NLI_THRESHOLDS:
        vals = [out[n][f"t{int(t * 10)}"] for n in NLI_BACKBONES if n in out]
        for k in ("condition_dropped", "answer_dropped", "exception_contradiction", "changed"):
            out.setdefault(f"t{int(t * 10)}", {})[f"{k}_min"] = min(v[k] for v in vals)
            out[f"t{int(t * 10)}"][f"{k}_max"] = max(v[k] for v in vals)
    out["max_gap"] = max(abs(out[n][f"t{int(t * 10)}"]["condition_dropped"] - out[n][f"t{int(t * 10)}"]["answer_dropped"])
                         for n in NLI_BACKBONES if n in out for t in NLI_THRESHOLDS)
    out["mnli_min"] = min(out[n]["mnli"] for n in NLI_BACKBONES if n in out)
    out["mnli_max"] = max(out[n]["mnli"] for n in NLI_BACKBONES if n in out)
    out["mnli_n"] = MNLI_N
    return out


def reranker_validation() -> dict:
    """Does the reranker do its job? Gold chunks kept by rerank-3 against the retriever's own top 3."""
    from study import operators

    env, store = systems.Env(), operators.load_store()
    out = {}
    for kind in ("conditional", "unconditional"):
        rr, base = [], []
        for q in cqa.eval_questions([kind]):
            g = env.gold(q)
            gold = g.all_chunks
            top8 = [c.id for c in env.ranked(q)[:systems.DEFAULT_K]]
            found = gold & set(top8)
            if not found:
                continue
            kept = set(operators.stored_rerank(store[q.id], 3).kept)
            rr.append(len(found & kept) / len(found))
            base.append(len(found & set(top8[:3])) / len(found))
        out[kind] = {"rerank3": st.fmean(rr), "top3": st.fmean(base), "n": len(rr)}
    return out


# --------------------------------------------------------------------------- #
# A4: the ConflictRAG-style resolver's choices
# --------------------------------------------------------------------------- #

CRS_DELTAS = (0.0, 0.05, 0.10, 0.20)


def _crs_decide(q: cqa.Question, top8: list[str], matrix, *, delta: float, threshold: float,
                weights: str, specificity: bool = True) -> list[str]:
    from baselines import conflictrag_topsis as ct

    env = systems.Env()
    texts = {i: env.chunk(i).text for i in top8}
    drop: set[str] = set()
    for j in range(len(top8)):
        for i in range(j):
            a, b = top8[i], top8[j]
            if a in drop or b in drop or max(matrix[i][j], matrix[j][i]) < threshold:
                continue
            # Every ConditionalQA passage is undated gov.uk guidance: authority and recency tie.
            cols = [[ct.AUTHORITY[ct.SourceType.GOVERNMENT_GUIDANCE], 0.0] + ([ct.specificity_score(texts[x])] if specificity else [])
                    for x in (a, b)]
            n = len(cols[0])
            w = ct.entropy_weights(cols) if weights == "entropy" else [1 / n] * n
            if sum(w) == 0:
                continue                                   # nothing discriminates: keep both
            close = ct.topsis_closeness(cols, w)
            if abs(close[0] - close[1]) > delta:
                drop.add(b if close[0] > close[1] else a)
    return [x for x in top8 if x not in drop]


def crs_sensitivity() -> dict:
    from study import operators

    store = operators.load_store()
    out: dict = {}
    for weights in ("entropy", "equal"):
        for delta in CRS_DELTAS:
            for t in (0.5, 0.7, 0.9):
                out[f"{weights}_d{delta}_t{t}"] = _survival(
                    lambda q, top8: _crs_decide(q, top8, store[q.id]["contradiction"], delta=delta, threshold=t,
                                                weights=weights))
    out["no_specificity"] = _survival(lambda q, top8: _crs_decide(q, top8, store[q.id]["contradiction"], delta=0.10,
                                                                  threshold=0.5, weights="entropy", specificity=False))
    out["reproduces_study"] = _survival(lambda q, top8: store[q.id]["crs_kept"])
    keys = [k for k in out if k.startswith(("entropy", "equal"))]
    for x in ("condition", "answer"):
        out[f"{x}_min"] = min(out[k][f"{x}_dropped"] for k in keys)
        out[f"{x}_max"] = max(out[k][f"{x}_dropped"] for k in keys)
    out["max_gap"] = max(abs(out[k]["condition_dropped"] - out[k]["answer_dropped"]) for k in keys)
    return out


# --------------------------------------------------------------------------- #
# A2: context-preserving designs without the word budget
# --------------------------------------------------------------------------- #

UNIT_COUNTS = {"sentwin": (4, 8, 16, 24), "parentchild": (1, 2, 4, 8)}
TOPK_CURVE = (3, 5, 8, 12, 16, 24)


def _fill_units(q: cqa.Question, unit_for, max_units: int) -> set[str]:
    """The first ``max_units`` units of the element ranking, each passed whole (no word budget)."""
    from study import baselines

    docs = cqa.documents()
    picked: dict[int, set[int]] = {}
    n = 0
    for eid in baselines.element_ranking()[q.id]:
        doc, i = (int(x) for x in eid[1:].split("e"))
        have = picked.get(doc, set())
        if i in have:
            continue
        new = [j for j in unit_for(doc, i, 10 ** 9, have) if j not in have]
        if not new:
            continue
        picked.setdefault(doc, set()).update(new)
        n += 1
        if n == max_units:
            break
    return {docs[d].elements[j] for d, js in picked.items() for j in js}


#: Tokens are counted with the Qwen2.5 tokenizer (the local generator's); Llama 3's gives similar counts.
TOKENIZER = "Qwen/Qwen2.5-7B-Instruct"


@lru_cache(maxsize=None)
def _tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER)


@lru_cache(maxsize=None)
def _n_tokens(element: str) -> int:
    return len(_tokenizer()(cqa.split_element(element)[1], add_special_tokens=False)["input_ids"])


def _coverage(qs, shown_of) -> dict:
    cov = tot = complete = words = tokens = 0
    for q in qs:
        shown = shown_of(q)
        c, a = set(q.conditions), set(q.answer_evidence)
        cov, tot = cov + len(c & shown), tot + len(c)
        complete += (c | a) <= shown
        words += sum(cqa.n_words(cqa.split_element(e)[1]) for e in shown)
        tokens += sum(_n_tokens(e) for e in shown)
    return {"coverage": cov / tot, "complete": complete / len(qs), "words": words / len(qs),
            "tokens": tokens / len(qs)}


def budget_sensitivity() -> dict:
    """Condition coverage against context size: the top-k chunk curve, and sentence windows and
    parent-child sections at fixed numbers of retrieved units with no word budget (no truncation)."""
    from study import baselines

    env = systems.Env()
    qs = cqa.eval_questions(["conditional"])
    out: dict = {"topk": {str(k): _coverage(qs, lambda q, k=k: {el for c in env.ranked(q)[:k] for el in c.elements})
                          for k in TOPK_CURVE}}
    for name, unit in (("sentwin", baselines._window), ("parentchild", baselines._parent)):
        out[name] = {str(n): _coverage(qs, lambda q, n=n, unit=unit: _fill_units(q, unit, n)) for n in UNIT_COUNTS[name]}
    # at matched size: the top-k coverage interpolated at each design point's mean words, and tokens
    def topk_at(size: float, unit: str) -> float:
        pts = sorted((v[unit], v["coverage"]) for v in out["topk"].values())
        for (w0, c0), (w1, c1) in zip(pts, pts[1:]):
            if w0 <= size <= w1:
                return c0 + (c1 - c0) * (size - w0) / (w1 - w0)
        return float("nan")

    for unit, key, tag in (("words", "topk_at_words", ""), ("tokens", "topk_at_tokens", "_tokens")):
        gaps = []
        for name in UNIT_COUNTS:
            for v in out[name].values():
                v[key] = topk_at(v[unit], unit)
                if v[key] == v[key]:
                    gaps.append(v["coverage"] - v[key])
        out[f"max_gain_over_topk{tag}"] = max(gaps) if gaps else float("nan")
        out[f"min_gain_over_topk{tag}"] = min(gaps) if gaps else float("nan")
    # the structure-aware chunkers' own top-k curves, against the fixed chunks at equal words
    out["chunkers"], gaps = {}, []
    for strategy in ("section", "rulex", "semantic"):
        e = systems.Env(150, strategy, "hybrid")
        curve = {str(k): _coverage(qs, lambda q, k=k, e=e: {el for c in e.ranked(q)[:k] for el in c.elements})
                 for k in TOPK_CURVE}
        for v in curve.values():
            v["fixed_at_words"] = topk_at(v["words"], "words")
            if v["fixed_at_words"] == v["fixed_at_words"]:
                gaps.append(v["coverage"] - v["fixed_at_words"])
        out["chunkers"][strategy] = curve
    out["chunkers_max_gain"] = max(gaps) if gaps else float("nan")
    out["chunkers_min_gain"] = min(gaps) if gaps else float("nan")
    top8 = out["topk"]["8"]
    out["tokens_per_word"] = top8["tokens"] / top8["words"]
    out["top8_tokens"] = top8["tokens"]
    return out


# --------------------------------------------------------------------------- #
# A5: power on the hosted subsample
# --------------------------------------------------------------------------- #


def _cluster_se(diffs: dict[str, float], doc: dict[str, int]) -> float:
    by: dict[int, list[float]] = {}
    for q, d in diffs.items():
        by.setdefault(doc[q], []).append(d)
    n = len(diffs)
    m = sum(diffs.values()) / n
    g = len(by)
    s = sum((sum(v) - m * len(v)) ** 2 for v in by.values())
    return (s * g / (g - 1)) ** 0.5 / n


def power() -> dict:
    """Minimum detectable paired difference in F1 with conditions (two-sided 5%, 80% power) from the
    page-clustered standard error of each comparison: MDE = (1.96 + 0.84) * SE."""
    from study import confirm
    from study.analysis import load

    out: dict = {}
    combos = [("eval", m) for m in ("qwen7b", "llama8b")] + [("hosted", m) for m in ("oss20b", "gemma31b", "nemotron")]
    for qset, m in combos:
        row = {}
        for name, a, b, pop in (("gold_vs_top8", "gold", "top8", "conditional"),
                                ("c2", "gold", "gold_nocondchk", "condition_only"),
                                ("completion_vs_top8", "qc", "top8", "conditional")):
            try:
                ca, cb = load(a, m, qset), load(b, m, qset)
            except FileNotFoundError:
                continue
            ids = confirm.population(qset, pop) & set(ca) & set(cb)
            if not ids:
                continue
            diffs = {q: ca[q].f1_cond - cb[q].f1_cond for q in ids}
            se = _cluster_se(diffs, {q: ca[q].doc for q in ids})
            row[name] = {"n": len(ids), "se": se * 100, "mde": 2.8 * se * 100}
        out[f"{qset}_{m}"] = row
    hosted = [r[k]["mde"] for key, r in out.items() if key.startswith("hosted") for k in r]
    local = [r[k]["mde"] for key, r in out.items() if key.startswith("eval") for k in r]
    rows = dict(out)
    for where in ("hosted", "eval"):
        for name in ("gold_vs_top8", "c2", "completion_vs_top8"):
            vals = [r[name]["mde"] for key, r in rows.items() if key.startswith(where) and name in r]
            if vals:
                out[f"{where}_{name}_min"], out[f"{where}_{name}_max"] = min(vals), max(vals)
    return out


# --------------------------------------------------------------------------- #
# A6: single- and multi-answer conditional questions
# --------------------------------------------------------------------------- #


def strata() -> dict:
    """The stage measures and the oracle ladder separately for conditional questions with one answer
    and with several (each with its own conditions), on the evaluation set."""
    from study import confirm
    from study.analysis import load, summarise

    env = systems.Env()
    qs = cqa.eval_questions(["conditional"])
    groups = {"single": [q for q in qs if len(q.answers) == 1], "multi": [q for q in qs if len(q.answers) > 1]}
    only = confirm.population("eval", "condition_only")
    out: dict = {}
    for name, group in groups.items():
        locs = [env.gold(q) for q in group]
        top8 = {q.id: {c.id for c in env.ranked(q)[:systems.DEFAULT_K]} for q in group}
        row: dict = {"n": len(group), "separated": st.fmean(l.separated for l in locs),
                     "condition_only": st.fmean(bool(l.condition_only_chunks) for l in locs),
                     "complete_top8": st.fmean(l.all_chunks <= top8[q.id] for q, l in zip(group, locs)),
                     "conditions_per_q": st.fmean(len(q.conditions) for q in group)}
        ids = {q.id for q in group}
        for m in ("qwen7b", "llama8b"):
            g, t, nc = load("gold", m), load("top8", m), load("gold_nocondchk", m)
            sg = summarise([g[i] for i in ids])
            row[m] = {"gold_f1c": sg["f1_cond"] * 100, "gold_recall": sg["cond_recall"],
                      "top8_f1c": summarise([t[i] for i in ids])["f1_cond"] * 100,
                      "c2": (summarise([g[i] for i in ids & only])["f1_cond"]
                             - summarise([nc[i] for i in ids & only])["f1_cond"]) * 100,
                      "n_c2": len(ids & only)}
        out[name] = row
    return out


# --------------------------------------------------------------------------- #
# A7: precision and recall of stated conditions, and where spurious ones come from
# --------------------------------------------------------------------------- #

_REQ_CUES = ("if ", "unless", "only", "must", "need", "except", "eligible", "provided", "cannot", "can't",
             "have to", "at least", "before", "within")


def _spurious_kind(el: str, q: cqa.Question) -> str:
    if el in set(q.evidences):
        return "answer_line"
    text = cqa.split_element(el)[1].lower()
    return "requirement_like" if any(c in text for c in _REQ_CUES) else "other"


def _consistency(rec: dict) -> list:
    """Drop stated conditions that are the answer's own evidence lines (the post-hoc rule)."""
    ev = set(rec.get("evidence", []))
    return [(a, tuple(c for c in cs if c not in ev)) for a, cs in rec["answers"]]


def precision_recall() -> dict:
    from study import scoring
    from study.run import cell_path, read_cell

    idx = cqa.by_id()
    cells = [("eval", m, "gold") for m in ("qwen7b", "llama8b")] + \
            [("hosted", m, "gold") for m in ("oss20b", "gemma31b", "nemotron")] + \
            [("eval", m, "gold_verify") for m in ("qwen7b", "llama8b")] + \
            [("hosted", m, "gold_verify") for m in ("gemma31b", "nemotron")]
    out: dict = {}
    for qset, m, system in cells:
        recs = read_cell(cell_path(system, m, qset, systems.Env()))
        kinds = {"conditional": {}, "unconditional": {}}
        f1 = {"conditional": [], "unconditional": []}
        f1_rule = {"conditional": [], "unconditional": []}
        tp = n_pred = n_gold = tp_rule = n_pred_rule = 0
        for qid, rec in recs.items():
            q = idx[qid]
            if q.kind not in kinds:
                continue
            pred = [(a, tuple(c)) for a, c in rec["answers"]]
            rule = _consistency(rec)
            f1[q.kind].append(scoring.score(pred, q.reference()).f1_cond)
            f1_rule[q.kind].append(scoring.score(rule, q.reference()).f1_cond)
            gold = set(q.conditions)
            stated, stated_rule = {c for _, cs in pred for c in cs}, {c for _, cs in rule for c in cs}
            for el in stated - gold:
                k = _spurious_kind(el, q)
                kinds[q.kind][k] = kinds[q.kind].get(k, 0) + 1
            if q.kind == "conditional":
                tp, n_pred, n_gold = tp + len(stated & gold), n_pred + len(stated), n_gold + len(gold)
                tp_rule, n_pred_rule = tp_rule + len(stated_rule & gold), n_pred_rule + len(stated_rule)
        row = {"precision": tp / n_pred if n_pred else float("nan"), "recall": tp / n_gold,
               "f1c_c": st.fmean(f1["conditional"]) * 100, "f1c_u": st.fmean(f1["unconditional"]) * 100,
               "rule_precision": tp_rule / n_pred_rule if n_pred_rule else float("nan"), "rule_recall": tp_rule / n_gold,
               "rule_f1c_c": st.fmean(f1_rule["conditional"]) * 100, "rule_f1c_u": st.fmean(f1_rule["unconditional"]) * 100}
        for kind, counts in kinds.items():
            total = sum(counts.values())
            row[f"spurious_{kind}"] = {k: v / total for k, v in counts.items()} if total else {}
            row[f"n_spurious_{kind}"] = total
        out[f"{system}_{m}"] = row
    frozen = [v for k, v in out.items() if k.startswith("gold_") and not k.startswith("gold_verify")]
    for kind in ("conditional", "unconditional"):
        shares = [r[f"spurious_{kind}"].get("answer_line", 0) for r in frozen]
        out[f"answer_line_{kind}_min"], out[f"answer_line_{kind}_max"] = min(shares), max(shares)
    for c in ("c", "u"):
        d = [r[f"rule_f1c_{c}"] - r[f"f1c_{c}"] for r in frozen]
        out[f"rule_delta_{c}_min"], out[f"rule_delta_{c}_max"] = min(d), max(d)
    prec = [r["precision"] for r in frozen]
    out["precision_min"], out["precision_max"] = min(prec), max(prec)
    out["rule_recall_loss_max"] = max(r["recall"] - r["rule_recall"] for r in frozen)
    return out


# --------------------------------------------------------------------------- #
# B1-B3: the generation controls (cells from study.controls and study.run)
# --------------------------------------------------------------------------- #


def _need(path):
    from study.analysis import score_cell

    if not path.exists():
        raise FileNotFoundError(f"{path.name} not run yet")
    return score_cell(path)


def _judge_verdicts(path) -> dict:
    """Share of the judged candidate lines given each verdict (met, not met, open, not a condition)."""
    from collections import Counter

    seen: Counter = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            reply = json.loads(json.loads(line)["text"])
        except (ValueError, TypeError, KeyError):
            continue
        for ans in reply.get("answers", []) if isinstance(reply, dict) else []:
            for check in ans.get("checks", []) if isinstance(ans, dict) else []:
                if isinstance(check, dict) and check.get("status"):
                    seen[check["status"]] += 1
    n = sum(seen.values())
    return {"n": n, **{k: v / n for k, v in seen.items()}} if n else {"n": 0}


def controls() -> dict:
    from study import confirm
    from study.analysis import score_cell
    from study.round6 import _compare, _stats
    from study.run import RUNS, cell_path, read_cell

    pops = {k: confirm.population("hosted", k) for k in ("conditional", "unconditional")}
    answerable = pops["conditional"] | pops["unconditional"]
    out: dict = {"ejv": {}, "ejv_top8": {}, "demos": {}, "demos_extract": {}, "quant": {}, "rerun": {}}

    def frozen(m: str, system: str = "gold") -> dict:
        qset = "eval" if m in ("qwen7b", "llama8b") else "hosted"
        return score_cell(cell_path(system, m, qset, systems.Env()))

    def complete(cell: dict, pop=answerable) -> bool:
        return pop <= set(cell)

    for m in ("qwen7b", "llama8b", "nemotron"):
        path = RUNS / "hosted" / f"gold_pejv__{m}.jsonl"
        if not path.exists():
            continue
        ejv, ext, base = score_cell(path), score_cell(RUNS / "hosted" / f"gold_pextract__{m}.jsonl"), frozen(m)
        if not complete(ejv):
            continue
        row = {name: {pop: _stats(c, pops[pop]) for pop in pops} for name, c in (("ejv", ejv), ("extract", ext), ("frozen", base))}
        for pop in pops:
            row[f"vs_frozen_{pop}"] = _compare(ejv, base, pops[pop])
            row[f"vs_extract_{pop}"] = _compare(ejv, ext, pops[pop])
        row["verdicts"] = _judge_verdicts(path)
        out["ejv"][m] = row
    # The same top-8 contexts the pipeline delivers: extraction and extract-judge-verify inside retrieval.
    hosted_all = frozenset(q.id for q in question_set_hosted())
    for m in ("qwen7b", "llama8b", "nemotron"):
        paths = {"ejv": RUNS / "hosted" / f"top8_pejv__{m}.jsonl", "extract": RUNS / "hosted" / f"top8_pextract__{m}.jsonl"}
        if not all(p.exists() for p in paths.values()):
            continue
        cells = {k: score_cell(p) for k, p in paths.items()}
        cells["frozen"] = frozen(m, "top8")
        if not all(complete(c) for c in cells.values()):
            continue
        row = {name: {pop: _stats(c, pops[pop]) for pop in pops} for name, c in cells.items()}
        for pop in pops:
            row[f"vs_frozen_{pop}"] = _compare(cells["ejv"], cells["frozen"], pops[pop])
            row[f"extract_vs_frozen_{pop}"] = _compare(cells["extract"], cells["frozen"], pops[pop])
        out["ejv_top8"][m] = row
    # Demonstration sets: the frozen prompt (all three generators) and direct extraction (local generators).
    for key, prefix, base_of in (("demos", "gold_demo", lambda m: frozen(m)),
                                 ("demos_extract", "gold_pextract_demo",
                                  lambda m: score_cell(RUNS / "hosted" / f"gold_pextract__{m}.jsonl"))):
        for m in ("qwen7b", "llama8b", "nemotron"):
            paths = [RUNS / "hosted" / f"{prefix}{seed}__{m}.jsonl" for seed in (1, 2)]
            if not all(p.exists() for p in paths):
                continue
            cells = {"set1": base_of(m), **{f"set{i + 2}": score_cell(p) for i, p in enumerate(paths)}}
            if not all(complete(c) for c in cells.values()):
                continue
            row = {name: {pop: _stats(c, pops[pop]) for pop in pops} for name, c in cells.items()}
            for pop, keys in (("conditional", ("cond_recall", "f1_cond", "any_condition")),
                              ("unconditional", ("f1_cond", "any_condition"))):
                for k in keys:
                    vals = [row[n][pop][k] for n in cells]
                    row[f"{pop}_{k}_mean"], row[f"{pop}_{k}_sd"] = st.fmean(vals), st.stdev(vals)
                    row[f"{pop}_{k}_min"], row[f"{pop}_{k}_max"] = min(vals), max(vals)
            out[key][m] = row
    for m in ("qwen7b", "llama8b"):
        q8 = {s: cell_path(s, f"{m}_q8", "hosted", systems.Env()) for s in ("gold", "top8")}
        if not all(p.exists() for p in q8.values()):
            continue
        c8 = {s: score_cell(p) for s, p in q8.items()}
        c4 = {s: score_cell(cell_path(s, m, "eval", systems.Env())) for s in ("gold", "top8")}
        if not all(complete(c, answerable if s == "gold" else frozenset(q.id for q in question_set_hosted())) for s, c in c8.items()):
            continue
        row = {}
        for s in ("gold", "top8"):
            row[s] = {"q8": {pop: _stats(c8[s], pops[pop]) for pop in pops},
                      "q4": {pop: _stats(c4[s], pops[pop]) for pop in pops},
                      "q8_vs_q4_conditional": _compare(c8[s], c4[s], pops["conditional"]),
                      "q8_vs_q4_unconditional": _compare(c8[s], c4[s], pops["unconditional"])}
        row["gold_vs_top8_q8"] = _compare(c8["gold"], c8["top8"], pops["conditional"])
        row["gold_vs_top8_q4"] = _compare(c4["gold"], c4["top8"], pops["conditional"])
        out["quant"][m] = row
    # One family, three sizes at one precision, and one size at three precisions (Qwen2.5; R1.6, R2.10).
    hosted_ids = frozenset(q.id for q in question_set_hosted())
    for m in LADDER:
        row = {}
        for s in ("gold", "top8"):
            path = cell_path(s, m, "eval" if m == "qwen7b" else "hosted", systems.Env())
            if not path.exists():
                break
            cell = score_cell(path)
            if not complete(cell, answerable if s == "gold" else hosted_ids & answerable):
                break
            row[s] = {pop: _stats(cell, pops[pop]) for pop in pops}
            row[f"_{s}"] = cell
        else:
            row["gap"] = _compare(row.pop("_gold"), row.pop("_top8"), pops["conditional"])
            out.setdefault("ladder", {})[m] = row
    # Completion under the clean threshold protocol for the hosted generators (R1.11: clean is primary).
    for m in ("oss20b", "gemma31b", "nemotron"):
        path = RUNS / "hosted" / f"qcclean__{m}.jsonl"
        if not path.exists():
            continue
        qc, top = score_cell(path), score_cell(cell_path("top8", m, "hosted", systems.Env()))
        if not complete(qc):
            continue
        from study.controls import LATE_PROVIDER, top8_rerun_cell

        provs = {r.get("served_by", "").split(":")[0] for r in read_cell(path).values()}
        if m in LATE_PROVIDER and provs == {LATE_PROVIDER[m]}:
            # deviation 8: the completion ran on another provider than most of the top 8, whose rerun there
            # is the baseline; the two top-8 cells measure the provider change
            g = RUNS / "provider_check" / f"{top8_rerun_cell(m)}.jsonl"
            if not g.exists() or not complete(score_cell(g)):
                continue
            nv, top = top, score_cell(g)
            ga, gb = read_cell(cell_path("top8", m, "hosted", systems.Env())), read_cell(g)
            norm = lambda r: tuple(sorted(x[0].strip().lower() for x in r["answers"]))
            keys = sorted(set(ga) & set(gb))
            out.setdefault("provider_top8", {})[m] = {
                "n": len(keys), "same_answers": st.fmean(norm(ga[k]) == norm(gb[k]) for k in keys),
                "parse_ok_nvidia": st.fmean(bool(ga[k].get("ok")) for k in keys),
                "parse_ok_google": st.fmean(bool(gb[k].get("ok")) for k in keys),
                "conditional": _compare(top, nv, pops["conditional"]),
                "unconditional": _compare(top, nv, pops["unconditional"])}
        out.setdefault("hosted_clean", {})[m] = {
            "conditional": _compare(qc, top, pops["conditional"]),
            "unconditional": _compare(qc, top, pops["unconditional"])}
    for m in ("nemotron",):
        path = RUNS / "hosted" / f"gold_rerun__{m}.jsonl"
        if not path.exists():
            continue
        from study.controls import RERUN_N

        again, first = read_cell(path), read_cell(cell_path("gold", m, "hosted", systems.Env()))
        if len(again) < RERUN_N:
            continue
        same = [again[q]["answers"] == first[q]["answers"] for q in again]
        sa, sf = score_cell(path), frozen(m)
        ids = frozenset(again)
        out["rerun"][m] = {"n": len(again), "identical": st.fmean(same),
                           "diff": _compare(sa, sf, ids & pops["conditional"] | ids & pops["unconditional"]),
                           "f1c_first": st.fmean(sf[q].f1_cond for q in ids), "f1c_again": st.fmean(sa[q].f1_cond for q in ids)}
    if not any(out.values()):
        raise FileNotFoundError("no generation-control cells yet")
    return out


def rulex_end_to_end() -> dict:
    """``top8`` and ``gold`` with rule-exception chunks against the fixed chunks, end to end on the
    evaluation set with the local generators (as section-aware chunks were). Exploratory, unadjusted."""
    from study import confirm
    from study.analysis import score_cell
    from study.round6 import _compare, _stats
    from study.run import cell_path

    env = systems.Env(cqa.DEFAULT_CHUNK_WORDS, "rulex", "hybrid")
    pops = {k: confirm.population("eval", k) for k in ("conditional", "unconditional")}
    out: dict = {}
    for m in ("qwen7b", "llama8b"):
        row = {}
        for s in ("top8", "gold"):
            path = cell_path(s, m, "eval", env)
            if not path.exists():
                continue
            a, b = score_cell(path), score_cell(cell_path(s, m, "eval", systems.Env()))
            res = {pop: _compare(a, b, ids) for pop, ids in pops.items()}
            if all(res.values()):
                row[s] = {**res, "rulex": {p: _stats(a, ids) for p, ids in pops.items()},
                          "fixed": {p: _stats(b, ids) for p, ids in pops.items()}}
        if row:
            out[m] = row
    if not out:
        raise FileNotFoundError("no rule-exception end-to-end cells yet")
    return out


def human_validation() -> dict:
    """The human validation sample's design, and the two annotators' verdicts once both sheets are labelled."""
    from study import human_eval

    key = json.loads(human_eval.KEY.read_text(encoding="utf-8"))
    missed = sum(c["missed"] for c in key["counts"].values())
    no_cand = sum(c["no_candidate"] for c in key["counts"].values())
    out: dict = {"design": {"n": len(key["items"]), "population": sum(key["population_strata"].values()),
                            "no_candidate_share": no_cand / missed}}
    try:
        out["labels"] = human_eval.analyse()
    except (FileNotFoundError, ValueError) as exc:          # sheets not back yet
        print(f"human validation: {exc}")
    return out


# --------------------------------------------------------------------------- #
# Completion scorer: scenario-conditioned and multi-chunk candidate representations (R2.12)
# --------------------------------------------------------------------------- #

SCORER_VARIANTS = ARTIFACTS / "qualifier" / "variants.json"
#: Untrained reranker inputs, each a (query, passage) pair for one candidate chunk of the anchor's page.
#: ``scenario`` is the study's own zero-shot baseline (question and scenario against the candidate).
VARIANT_INPUTS = {
    "question": "question only against the candidate",
    "anchor": "question, scenario and anchor chunk against the candidate (the trained scorer's input)",
    "neighbours": "question and scenario against the candidate with the chunks either side of it",
    "joint": "question and scenario against the anchor and the candidate read together",
}


def _variant_pair(kind: str, q: cqa.Question, env: systems.Env, pair) -> tuple[str, str]:
    cand, anchor = env.chunk(pair.candidate), env.chunk(pair.anchor)
    qs = q.retrieval_query
    if kind == "question":
        return q.question, cand.text
    if kind == "anchor":
        return f"{qs}\n\n{anchor.body}", cand.text
    if kind == "joint":
        return qs, f"{anchor.text}\n\n{cand.text}"
    page = env.doc_chunks(pair.doc)
    i = next(k for k, c in enumerate(page) if c.id == pair.candidate)
    return qs, "\n\n".join(c.text for c in page[max(i - 1, 0):i + 2])


def scorer_variant_scores() -> dict:
    """Untrained reranker scores of every evaluation candidate pair under each input variant (cached)."""
    from study import operators, qualifier

    have = json.loads(SCORER_VARIANTS.read_text(encoding="utf-8")) if SCORER_VARIANTS.exists() else {}
    env, idx = systems.Env(), cqa.by_id()
    model = operators._reranker()
    for kind in VARIANT_INPUTS:
        rec = have.setdefault(kind, {})
        for n, q in enumerate(cqa.eval_questions()):
            if q.id in rec:
                continue
            pairs = qualifier.candidate_pairs(idx[q.id], env)
            texts = [_variant_pair(kind, q, env, p) for p in pairs]
            s = model.predict(texts, batch_size=16, show_progress_bar=False) if texts else []
            rec[q.id] = {p.candidate: round(float(x), 4) for p, x in zip(pairs, s)}
            if n % 100 == 0:
                SCORER_VARIANTS.write_text(json.dumps(have), encoding="utf-8")
                print(kind, n, flush=True)
        SCORER_VARIANTS.write_text(json.dumps(have), encoding="utf-8")
    return have


def _auc(pos: list[float], neg: list[float]) -> float:
    import bisect

    neg = sorted(neg)
    wins = sum(bisect.bisect_left(neg, x) + 0.5 * (bisect.bisect_right(neg, x) - bisect.bisect_left(neg, x))
               for x in pos)
    return wins / (len(pos) * len(neg)) if pos and neg else float("nan")


def scorer_variants() -> dict:
    """Ranking quality of the condition chunks among a page's candidates under each scorer input:
    threshold-free AUC over every evaluation candidate pair (as reported for the trained scorer), and,
    on conditional questions with at least one condition candidate, the share of condition candidates
    ranked in the top 3 (the most completion may add) and the mean within-question AUC."""
    from study import qualifier

    if not SCORER_VARIANTS.exists():
        raise FileNotFoundError(f"{SCORER_VARIANTS} is missing; run `python -m study.round7 variants`")
    data = json.loads(SCORER_VARIANTS.read_text(encoding="utf-8"))
    stored = qualifier.load_scores()
    tables = {"trained": stored["trained"], "scenario": stored["zeroshot"], **data}
    env, idx = systems.Env(), cqa.by_id()
    ev = cqa.eval_questions()
    out: dict = {"inputs": {"trained": "fine-tuned scorer (question, scenario and anchor against the candidate)",
                            "scenario": "question and scenario against the candidate (the untrained baseline)",
                            **VARIANT_INPUTS}}
    k = qualifier.BUDGET - qualifier.ANCHOR_K
    for name, table in tables.items():
        pos, neg, at_k, n_gold, within = [], [], 0, 0, []
        for q in ev:
            s = table.get(q.id, {})
            pairs = [p for p in qualifier.candidate_pairs(idx[q.id], env) if p.candidate in s]
            for p in pairs:
                (pos if p.label else neg).append(s[p.candidate])
            gold = {p.candidate for p in pairs if p.label}
            if gold and len(gold) < len(pairs):
                top = {p.candidate for p in sorted(pairs, key=lambda p: -s[p.candidate])[:k]}
                at_k += len(top & gold)
                n_gold += len(gold)
                within.append(_auc([s[p.candidate] for p in pairs if p.label],
                                   [s[p.candidate] for p in pairs if not p.label]))
        out[name] = {"auc": _auc(pos, neg), "recall_at_k": at_k / n_gold if n_gold else float("nan"),
                     "within_auc": float(np.mean(within)) if within else float("nan"),
                     "n_pos": len(pos), "n_neg": len(neg), "n_questions": len(within)}
    untrained = [v for n, v in out.items() if n not in ("inputs", "trained")]
    out["untrained_auc_min"] = min(v["auc"] for v in untrained)
    out["untrained_auc_max"] = max(v["auc"] for v in untrained)
    out["untrained_recall_min"] = min(v["recall_at_k"] for v in untrained)
    out["untrained_recall_max"] = max(v["recall_at_k"] for v in untrained)
    out["k"] = k
    return out


# --------------------------------------------------------------------------- #
# Recommendation (iv): flag a possibly missing caveat (R1.10)
# --------------------------------------------------------------------------- #

FLAG_RULES = {
    "next": "the chunk after the top-ranked chunk on its page is not in the context",
    "section": "a chunk under the same heading as the top-ranked chunk is not in the context",
    "page_any": "a chunk adjacent to any retrieved chunk of the top-ranked chunk's page is not in the context",
}


def _flag(rule: str, top: list, env: systems.Env) -> bool:
    first = top[0]
    have = {c.id for c in top}
    page = env.doc_chunks(first.doc)
    if rule == "next":
        nxt = [c for c in page if c.index == first.index + 1]
        return bool(nxt) and nxt[0].id not in have
    if rule == "section":
        return any(c.heading == first.heading and c.id not in have for c in page)
    if rule == "page_any":
        mine = {c.index for c in top if c.doc == first.doc}
        return any(c.id not in have and (c.index - 1 in mine or c.index + 1 in mine) for c in page)
    raise ValueError(rule)


def caveat_flag(k: int = systems.DEFAULT_K) -> dict:
    """A structural flag a pipeline can raise without any model: does the context leave out a chunk
    the page ties to the top-ranked chunk? Evaluated against whether a gold condition chunk is in
    fact missing from the top ``k`` (conditional questions), and by how often it fires on
    unconditional questions, whose answers need no caveat."""
    env = systems.Env()
    out: dict = {"rules": FLAG_RULES, "k": k}
    cond = cqa.eval_questions(["conditional"])
    unc = cqa.eval_questions(["unconditional"])
    for rule in FLAG_RULES:
        tp = fp = fn = tn = 0
        for q in cond:
            top = env.ranked(q)[:k]
            missing = not env.gold(q).condition_chunks <= {c.id for c in top}
            f = _flag(rule, top, env)
            tp, fp, fn, tn = tp + (f and missing), fp + (f and not missing), fn + (not f and missing), tn + (not f and not missing)
        fires_u = st.fmean(_flag(rule, env.ranked(q)[:k], env) for q in unc)
        out[rule] = {"precision": tp / (tp + fp) if tp + fp else float("nan"),
                     "recall": tp / (tp + fn) if tp + fn else float("nan"),
                     "fires_conditional": (tp + fp) / len(cond), "fires_unconditional": fires_u,
                     "base_rate": (tp + fn) / len(cond)}
    return out


def output_budgets() -> dict:
    """Do the generators' different output budgets matter? Truncated and unparsable answers, and the
    longest answer, in every gold and top-8 cell of the five generators."""
    from study.run import RUNS, model_id

    budgets = {}
    import settings

    for m in (*LOCAL_MODELS, *HOSTED_MODELS):
        budgets[m] = settings.models().tier(model_tier(m).value).max_tokens
    rows, out = [], {}
    for qset, models in (("eval", LOCAL_MODELS), ("hosted", HOSTED_MODELS)):
        for m in models:
            n = trunc = bad = 0
            longest = 0
            for system in ("gold", "top8"):
                for line in (RUNS / qset / f"{system}__{m}.jsonl").read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    n += 1
                    trunc += str(r.get("text", "")).startswith("[truncated]")
                    bad += not r.get("ok", True)
                    longest = max(longest, r.get("completion_tokens") or 0)
            out[m] = {"answers": n, "truncated": trunc, "invalid": bad, "longest": longest, "budget": budgets[m],
                      "model": model_id(m)}
            rows.append(out[m])
    out["answers"] = sum(r["answers"] for r in rows)
    out["truncated"] = sum(r["truncated"] for r in rows)
    out["invalid"] = sum(r["invalid"] for r in rows)
    out["longest"] = max(r["longest"] for r in rows)
    out["budget_min"] = min(r["budget"] for r in rows)
    return out


LOCAL_MODELS = ("qwen7b", "llama8b")
HOSTED_MODELS = ("oss20b", "gemma31b", "nemotron")


OTHER_COLLECTIONS = ("housingqa", "trials", "doc2dial")
#: An operator's removal rates are reported only when at least this many questions have a condition chunk
#: in the retrieved top 8 for it to act on; TrialGPT, with patient notes as queries, has one.
MIN_OPERATOR_N = 30


def other_domains() -> dict:
    """The model-free stage measurements on the other collections (``study.domains.measure``, one
    ``summary.json`` per collection) and the scorer's transfer (``study.domains.scorer_transfer``)."""
    out: dict = {"min_operator_n": MIN_OPERATOR_N}
    for name in OTHER_COLLECTIONS:
        path = ARTIFACTS / "domains" / name / "summary.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            rec.pop("notes", None)
            for op in rec.get("reduction", {}).values():
                op["estimable"] = op["n_condition"] >= MIN_OPERATOR_N
                if not op["estimable"]:
                    op["condition_dropped"] = op["answer_dropped"] = op["condition_minus_answer"] = None
            out[name] = rec
    present = [n for n in OTHER_COLLECTIONS if n in out]
    seps = [out[n]["chunking"]["fixed"]["conditional"]["separated"] for n in present]
    if seps:
        out["separated_min"], out["separated_max"] = min(seps), max(seps)
    path = ARTIFACTS / "domains" / "transfer_summary.json"
    if path.exists():
        from study.domains.transfer import AGREEMENT_STAT

        rec = json.loads(path.read_text(encoding="utf-8"))
        for ds in ("dnli", "sharc", "microtext", "conflicts"):
            if ds in rec:
                for m in ("trained", "reranker"):
                    rec[ds][m].pop("groups", None)
                rec[ds]["agreement_stat"] = AGREEMENT_STAT[ds]
        out["transfer"] = rec
    if not present and "transfer" not in out:
        raise FileNotFoundError("no other-collection measurements yet")
    return out


def domain_generation() -> dict:
    """Gold-context generation on the other collections (``study.domains.generate``): condition recall
    and precision on conditional questions and conditions named on unconditional ones, per complete cell."""
    from study.domains import generate

    cells = generate.all_summaries()
    if not cells:
        raise FileNotFoundError("no complete other-collection generation cells yet")
    out: dict = {}
    for key, s in cells.items():
        name, model = key.split("__", 1)
        c, u = s.get("conditional", {}), s.get("unconditional", {})
        out.setdefault(name, {})[model] = {
            "n": s["n"], "parse_failure": s["parse_failure"], "recall": c.get("recall"),
            "recall_ci": c.get("recall_ci"), "recall_unmentioned": c.get("recall_unmentioned"),
            "mentioned_share": c.get("mentioned_share"), "precision": c.get("precision"),
            "not_cited": c.get("not_cited"), "any_condition_u": u.get("any_condition")}
    recalls = [r["recall"] for v in out.values() for r in v.values() if r["recall"] is not None]
    out["recall_min"], out["recall_max"] = min(recalls), max(recalls)
    return out


RAM_TYPES = ("correct", "misinfo", "noise")
#: The Qwen2.5 size and precision ladder: (key, parameters in billions, precision).
LADDER = {"qwen3b": (3, "Q4"), "qwen7b": (7, "Q4"), "qwen14b": (14, "Q4"), "qwen3b_q8": (3, "Q8"),
          "qwen3b_fp16": (3, "FP16"), "qwen7b_q8": (7, "Q8")}


def operator_validation() -> dict:
    """Does each operator do its own published job where that job is defined (R1.4)?

    On RAMDocs every document is labelled correct, misinformation or noise, so each operator's own
    decision can be checked against the labels, with no answer scored:
    the contradiction model should flag correct--misinformation pairs and not correct--correct ones;
    the reranker should rank a question's correct documents above its noise (within-question pairwise AUC); relevance grading (corrective RAG) should
    keep correct documents and drop noise; listwise selection (Astute RAG) should keep correct
    documents and drop misinformation and noise. ``flag`` is the share of document pairs whose
    contradiction probability reaches the filter's 0.5 in either direction."""
    from study import operators, ramdocs
    from study.ram import RUNS

    store, qs = operators.load_store("ramdocs", "all"), ramdocs.questions()
    flags: dict[str, list[int]] = {}
    rr_auc: dict[str, list[float]] = {"correct_noise": [], "correct_misinfo": []}
    for q in qs:
        rec = store[q.id]
        pos = {pid: i for i, pid in enumerate(rec["ids"])}
        kind = {d.id: d.type for d in q.documents}
        c = rec["contradiction"]
        ids = [d.id for d in q.documents]
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = pos[ids[a]], pos[ids[b]]
                pair = "_".join(sorted((kind[ids[a]], kind[ids[b]])))
                flags.setdefault(pair, []).append(int(max(c[i][j], c[j][i]) >= 0.5))
        score = dict(zip(rec["ids"], rec["rerank"]))
        for name, other in (("correct_noise", "noise"), ("correct_misinfo", "misinfo")):
            for d in ids:
                for e in ids:
                    if kind[d] == "correct" and kind[e] == other:
                        rr_auc[name].append(1.0 if score[d] > score[e] else 0.5 if score[d] == score[e] else 0.0)
    out: dict = {"nli_flag": {p: {"rate": st.fmean(v), "n": len(v)} for p, v in sorted(flags.items())}}
    out["rerank_auc"] = {n: {"auc": st.fmean(v), "pairs": len(v)} for n, v in rr_auc.items()}
    by_id = {q.id: q for q in qs}
    for system in ("grade", "select"):
        for m in ("qwen7b", "llama8b"):
            path = RUNS / f"{system}__{m}.jsonl"
            if not path.exists():
                continue
            kept = {t: [0, 0] for t in RAM_TYPES}
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                k = set(r["kept"])
                for d in by_id[r["qid"]].documents:
                    kept[d.type][0] += d.id in k
                    kept[d.type][1] += 1
            out.setdefault(system, {})[m] = {t: a / b for t, (a, b) in kept.items() if b}
    return out


def model_tier(m: str):
    from study.run import MODELS

    return MODELS[m]


def question_set_hosted():
    from study.run import question_set

    return question_set("hosted")


SECTIONS = {"chunking_designs": chunking, "nli_sensitivity": nli_sensitivity, "reranker_validation": reranker_validation,
            "crs_sensitivity": crs_sensitivity, "budget_sensitivity": budget_sensitivity, "power": power,
            "answer_strata": strata, "precision_recall": precision_recall, "controls": controls,
            "rulex_end_to_end": rulex_end_to_end, "human_validation": human_validation,
            "scorer_variants": scorer_variants, "caveat_flag": caveat_flag, "output_budgets": output_budgets,
            "operator_validation": operator_validation, "other_domains": other_domains,
            "domain_generation": domain_generation}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("breaks", "rankings", "nli", "variants", "time-chunkers", *SECTIONS))
    args = ap.parse_args(argv)
    if args.action == "nli":
        for name in NLI_BACKBONES:
            print(name, json.dumps(nli_scores(name)["mnli"]), flush=True)
    elif args.action == "time-chunkers":
        print(json.dumps(time_chunkers(), indent=1))
    elif args.action == "variants":
        scorer_variant_scores()
    elif args.action == "breaks":
        print(json.dumps(semantic_breaks()))
    elif args.action == "rankings":
        print(json.dumps(build_rankings(), indent=1))
    else:
        print(json.dumps(SECTIONS[args.action](), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
