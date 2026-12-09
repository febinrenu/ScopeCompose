"""The model-free stage measurements on other collections (journal revision, R1.2; exploratory).

The same code paths as the main study, on a ``Collection`` (``study.domains``):

1. *Chunking*: every document is cut by ``cqa.chunk_doc`` (fixed 150-word packing, the study's
   baseline, and the section-aware and rule-exception chunkers). A question's gold is *separated*
   when its answer and condition elements fall in more than one chunk; it has a *condition-only
   chunk* when a chunk holds a condition element and no answer element.
2. *Retrieval*: BM25 and Contriever fused by reciprocal rank (the study's retriever), over the chunks
   of the question's scope; at the top 8, the share of gold condition chunks, gold answer chunks and
   condition-only chunks retrieved (chunk recall), and the share of condition and answer elements
   whose chunk is retrieved (coverage).
3. *Evidence reduction*: the study's stored-score operators on each conditional question's top 8:
   reranking to 3, the NLI contradiction filter and the ConflictRAG-style resolver; the share of
   retrieved gold condition chunks and answer chunks each removes.

    python -m study.domains.measure housingqa          # retrieval + operator scores, then the summary
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from functools import lru_cache
from pathlib import Path

from study import cqa
from study.domains import Collection, DQuestion
from study.retrieve import ARTIFACTS

K = 8
#: The operators run on at most this many conditional questions per collection, drawn at random with a
#: fixed seed (NLI over all pairs of the top 8 is the costly step).
OPERATOR_SAMPLE = 1000
SEED = 0
RERANK_KEEP = 3
STRATEGIES = ("fixed", "section", "rulex")
OUT = ARTIFACTS / "domains"


def load(name: str) -> Collection:
    import importlib

    return importlib.import_module(f"study.domains.{name}").load()


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=None)
def _chunks(name: str, strategy: str = "fixed", words: int = cqa.DEFAULT_CHUNK_WORDS) -> tuple:
    col = load(name)
    return tuple(tuple(cqa.chunk_doc(d, words=words, strategy=strategy)) for d in col.docs)


def chunk_of(name: str, strategy: str = "fixed") -> dict[tuple[int, int], str]:
    """(document, element) -> chunk id."""
    out = {}
    for doc_chunks in _chunks(name, strategy):
        for c in doc_chunks:
            for e in c.element_ids:
                out[e] = c.id
    return out


def cluster_ci(pairs: list[tuple[int, float]], *, b: int = 1000, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of a mean, resampling documents (clusters) with replacement."""
    import numpy as np

    if not pairs:
        return float("nan"), float("nan")
    keys = sorted({c for c, _ in pairs})
    pos = {c: i for i, c in enumerate(keys)}
    sums, cnts = np.zeros(len(keys)), np.zeros(len(keys))
    for c, v in pairs:
        sums[pos[c]] += v
        cnts[pos[c]] += 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(b, len(keys)))
    means = sums[draws].sum(axis=1) / cnts[draws].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def doc_of(q: DQuestion) -> int:
    """The document a question's answer is in: the cluster for resampling."""
    return q.answer[0][0]


def gold_chunks(q: DQuestion, where: dict) -> tuple[set[str], set[str]]:
    return {where[e] for e in q.conditions}, {where[e] for e in q.answer}


def chunking(name: str) -> dict:
    col = load(name)
    out: dict = {}
    for strategy in STRATEGIES:
        where = chunk_of(name, strategy)
        row: dict = {"chunks": sum(len(c) for c in _chunks(name, strategy))}
        for kind in ("conditional", "unconditional"):
            qs = [q for q in col.questions if q.kind == kind]
            if not qs:
                continue
            sep, conly = [], []
            for q in qs:
                cond, ans = gold_chunks(q, where)
                sep.append((doc_of(q), float(len(cond | ans) > 1)))
                conly.append((doc_of(q), float(bool(cond - ans))))
            row[kind] = {"n": len(qs), "separated": st.fmean(v for _, v in sep),
                         "separated_ci": cluster_ci(sep),
                         "condition_only": st.fmean(v for _, v in conly), "condition_only_ci": cluster_ci(conly),
                         "documents": len({c for c, _ in sep})}
        out[strategy] = row
    words = [c.n_words for doc in _chunks(name, "fixed") for c in doc]
    out["mean_words"] = st.fmean(words)
    return out


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


def _scope_key(q: DQuestion) -> str:
    return "all" if not q.scope else f"s{min(q.scope)}-{max(q.scope)}-{len(q.scope)}"


def rankings(name: str, *, depth: int = 50) -> dict[str, list[str]]:
    """``question id -> ranked chunk ids`` (fixed chunks), one hybrid index per scope; cached on disk."""
    from contract.models import Passage
    from retrieval.corpus import Corpus
    from retrieval.fusion import reciprocal_rank_fusion
    from retrieval.pipeline import HybridRetriever

    path = OUT / name / "rankings.json"
    have: dict[str, list[str]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    col = load(name)
    by_scope: dict[str, list[DQuestion]] = {}
    for q in col.questions:
        if q.id not in have:
            by_scope.setdefault(_scope_key(q), []).append(q)
    chunks = _chunks(name, "fixed")
    for key, qs in sorted(by_scope.items()):
        docs = qs[0].scope or tuple(range(len(col.docs)))
        corpus = Corpus([Passage(id=c.id, text=c.text) for d in docs for c in chunks[d]])
        r = HybridRetriever(corpus, embedding_cache=OUT / name / "embeddings" / f"{key}.npz")
        for q in qs:
            lists = [r.sparse.search(q.query, k=200), r.dense.search(q.query, k=200)]
            have[q.id] = [f.passage_id for f in reciprocal_rank_fusion(lists, k=r.rrf_k, top_k=depth)]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(have), encoding="utf-8")
        print(f"  {name} {key}: {len(qs)} questions over {len(corpus)} chunks", flush=True)
    return have


def retrieval(name: str, k: int = K) -> dict:
    col = load(name)
    ranks = rankings(name)
    where = chunk_of(name, "fixed")
    out: dict = {"k": k}
    for kind in ("conditional", "unconditional"):
        qs = [q for q in col.questions if q.kind == kind]
        if not qs:
            continue
        rc, ra, ro, cc, ca, diff = [], [], [], [], [], []
        for q in qs:
            top = set(ranks[q.id][:k])
            cond, ans = gold_chunks(q, where)
            if cond:
                rc.append(len(cond & top) / len(cond))
                cc.append(st.fmean(where[e] in top for e in q.conditions))
            if ans:
                ra.append(len(ans & top) / len(ans))
                ca.append(st.fmean(where[e] in top for e in q.answer))
            if cond and ans:
                diff.append((doc_of(q), len(cond & top) / len(cond) - len(ans & top) / len(ans)))
            if cond - ans:
                ro.append((doc_of(q), len((cond - ans) & top) / len(cond - ans)))
        out[kind] = {"n": len(qs), "condition_chunks": st.fmean(rc) if rc else None,
                     "answer_chunks": st.fmean(ra) if ra else None,
                     "condition_minus_answer": st.fmean(v for _, v in diff) if diff else None,
                     "condition_minus_answer_ci": cluster_ci(diff),
                     "condition_only_chunks": st.fmean(v for _, v in ro) if ro else None,
                     "condition_only_chunks_ci": cluster_ci(ro),
                     "condition_coverage": st.fmean(cc) if cc else None,
                     "answer_coverage": st.fmean(ca) if ca else None}
    return out


# --------------------------------------------------------------------------- #
# Evidence reduction
# --------------------------------------------------------------------------- #


def operator_questions(name: str) -> list[DQuestion]:
    import random

    cond = sorted((q for q in load(name).questions if q.kind == "conditional"), key=lambda q: q.id)
    if len(cond) <= OPERATOR_SAMPLE:
        return cond
    return sorted(random.Random(SEED).sample(cond, OPERATOR_SAMPLE), key=lambda q: q.id)


def precompute_operators(name: str) -> dict:
    from study import operators

    col = load(name)
    ranks = rankings(name)
    text = {c.id: c.text for doc in _chunks(name, "fixed") for c in doc}
    items = [(q.id, q.query, [operators.P(cid, text[cid]) for cid in ranks[q.id][:K]])
             for q in operator_questions(name)]
    return operators.precompute(name, items, "fixed150-hybrid")


def reduction(name: str) -> dict:
    from study import operators

    col = load(name)
    store = operators.load_store(name, "fixed150-hybrid")
    ranks = rankings(name)
    where = chunk_of(name, "fixed")
    text = {c.id: c.text for doc in _chunks(name, "fixed") for c in doc}

    def crs(rec):
        ps = [operators.P(i, text[i]) for i in rec["ids"]]
        return operators.conflictrag_select(ps, rec["contradiction"])

    deciders = {"rerank3": lambda rec: operators.stored_rerank(rec, RERANK_KEEP),
                "nli": operators.stored_nli, "crs": crs}
    out: dict = {}
    for op, decide in deciders.items():
        cond, ans, changed, gap = [], [], [], []
        for q in col.questions:
            if q.kind != "conditional" or q.id not in store:
                continue
            rec = store[q.id]
            top = set(ranks[q.id][:K])
            kept = set(decide(rec).kept)
            changed.append(kept != top)
            c, a = gold_chunks(q, where)
            pc, pa = c & top, a & top
            if pc:
                cond.append(len(pc - kept) / len(pc))
            if pa:
                ans.append(len(pa - kept) / len(pa))
            if pc and pa:
                gap.append((doc_of(q), len(pc - kept) / len(pc) - len(pa - kept) / len(pa)))
        out[op] = {"condition_dropped": st.fmean(cond) if cond else None,
                   "answer_dropped": st.fmean(ans) if ans else None,
                   "condition_minus_answer": st.fmean(v for _, v in gap) if gap else None,
                   "condition_minus_answer_ci": cluster_ci(gap),
                   "changed": st.fmean(changed) if changed else None,
                   "n_condition": len(cond), "n_answer": len(ans), "n_both": len(gap)}
    return out


def summary(name: str) -> dict:
    col = load(name)
    return {"collection": col.name, "domain": col.domain, "counts": col.check(), "notes": col.notes,
            "chunking": chunking(name), "retrieval": retrieval(name), "reduction": reduction(name)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--stage", choices=("rankings", "operators", "summary", "all"), default="all")
    args = ap.parse_args(argv)
    if args.stage in ("rankings", "all"):
        rankings(args.name)
    if args.stage in ("operators", "all"):
        precompute_operators(args.name)
    if args.stage in ("summary", "all"):
        res = summary(args.name)
        path = OUT / args.name / "summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "notes"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
