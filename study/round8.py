"""Adaptive, dependency-aware chunking (TCSST-26-797, second round, comment 2; exploratory).

Three chunkers join the four of ``study.round7`` (all in ``study.cqa.chunk_doc``; all keep whole elements,
so separation and condition coverage stay exact):

``dependency``  adaptive and model-free: a segment ends at the first weak link between an element and
                the text before it (structural glue and condition cues, NLI entailment or contradiction,
                embedding similarity); no budget is filled, the threshold matches the fixed chunks' mean
                size on the tuning pages.
``llmseg``      adaptive: an LLM reads each page as numbered elements and chooses where each passage
                starts, keeping rules with their conditions and exceptions (local Qwen2.5-14B).
``oracle``      an upper bound that reads the annotation: cuts split the labelled gold as little as any
                segmentation into as many chunks per page as the fixed chunks can.

    python -m study.round8 links          # element links and the break threshold (CPU, under a minute)
    python -m study.round8 llmseg         # the LLM's passage starts for every page (resumable)
    python -m study.round8 rankings       # hybrid rankings for the three chunkings
    python -m study.round8 time-chunkers

Report sections are registered in ``study.report`` (``SECTIONS``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics as st
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from study import cqa, systems
from study.retrieve import ARTIFACTS

CHUNKING = ARTIFACTS / "chunking"
ADAPTIVE = (("dependency", 150), ("llmseg", 150), ("oracle", 150))
#: Each element is linked to the most similar of the elements this far before it.
WINDOW = 3
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"          # the contradiction filter's model
HEADINGS = frozenset(("h1", "h2", "h3", "h4"))
TAU_GRID = tuple(round(x, 3) for x in np.arange(0.0, 1.0001, 0.005))


def _text(element: str) -> str:
    return cqa.split_element(element)[1]


# --------------------------------------------------------------------------- #
# Element links, the break threshold and the oracle's penalty
# --------------------------------------------------------------------------- #


def element_links(window: int = WINDOW, nli=None, *, docs=None, emb=None) -> dict[str, dict]:
    """Per page: ``cos[i]``, the Contriever similarity of element ``i`` to the most similar of the
    ``window`` elements before it, and ``ent[i]``/``con[i]``, the NLI entailment and contradiction
    probabilities with that element as premise. NLI is not asked where ``rulex`` already glues ``i``
    to the element before it (the link is certain) or where either element is a heading (a heading
    states no rule); those stay None."""
    docs = docs if docs is not None else cqa.documents()
    if emb is None:
        z = np.load(ARTIFACTS / "embeddings" / "cqa_elements.npz", allow_pickle=False)
        emb = z["emb"].astype(np.float64)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    if sum(len(d.elements) for d in docs) != len(emb):
        raise RuntimeError("element embeddings do not match the corpus")
    pages: dict[str, dict] = {}
    pairs: dict[tuple[str, str], list[tuple[str, int]]] = {}
    pos = 0
    for d in docs:
        n = len(d.elements)
        cos: list = [None] * n
        for i in range(1, n):
            lo = max(0, i - window)
            sims = emb[pos + lo:pos + i] @ emb[pos + i]
            k = int(np.flatnonzero(sims >= sims.max() - 1e-12)[-1])       # ties: the nearer element
            cos[i] = round(float(sims[k]), 4)
            heads = {cqa.split_element(d.elements[j])[0] for j in (lo + k, i)} & HEADINGS
            if not cqa._glued(d, i) and not heads:
                pairs.setdefault((_text(d.elements[lo + k]), _text(d.elements[i])), []).append((str(d.index), i))
        pages[str(d.index)] = {"cos": cos, "ent": [None] * n, "con": [None] * n}
        pos += n
    if nli is None:
        from study import operators

        nli = operators._nli()
    keys = sorted(pairs, key=lambda p: len(p[0]) + len(p[1]))          # similar lengths batch with less padding
    step = 4096
    t0 = time.time()
    for start in range(0, len(keys), step):
        part = keys[start:start + step]
        for key, s in zip(part, nli.score_batch(part)):
            for doc, i in pairs[key]:
                pages[doc]["ent"][i] = round(float(s.entailment), 4)
                pages[doc]["con"][i] = round(float(s.contradiction), 4)
        done = min(start + step, len(keys))
        print(f"  NLI {done}/{len(keys)} distinct pairs, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return pages


def _strengths(d: cqa.Doc, pages: dict) -> list[float]:
    rec = pages[str(d.index)]
    return cqa.link_strengths(d, rec["cos"], rec["ent"], rec["con"])


def choose_tau(pages: dict, words: int = cqa.DEFAULT_CHUNK_WORDS) -> dict:
    """The threshold whose segments on the tuning pages average the fixed chunks' size there (the
    smaller threshold on ties). Nothing about the gold is used."""
    docs = cqa.documents()
    tuning = sorted({q.doc for q in cqa.tuning_questions()})
    target = st.fmean(c.n_words for d in tuning for c in cqa.chunk_doc(docs[d], words=words))
    strengths = {d: _strengths(docs[d], pages) for d in tuning}
    sizes = {d: cqa.element_words(docs[d]) for d in tuning}
    best = None
    for tau in TAU_GRID:
        got = [sum(sizes[d][a:b]) for d in tuning for a, b in cqa.segment(strengths[d], sizes[d], tau, cap=2 * words)]
        key = (abs(st.fmean(got) - target), tau)
        if best is None or key < best[0]:
            best = (key, {"tau": tau, "target_words": target, "mean_words": st.fmean(got),
                          "tuning_pages": len(tuning)})
    return best[1]


def links() -> dict:
    pages = element_links()
    tau = choose_tau(pages)
    CHUNKING.mkdir(parents=True, exist_ok=True)
    cqa.DEPENDENCY_LINKS.write_text(json.dumps({"window": WINDOW, "nli_model": NLI_MODEL, "nli_link": cqa.NLI_LINK,
                                                "embeddings": "cqa_elements.npz (facebook/contriever-msmarco)",
                                                **tau, "pages": pages}, separators=(",", ":")), encoding="utf-8")
    cqa._dependency_links.cache_clear()
    return tau


# --------------------------------------------------------------------------- #
# LLM segmentation
# --------------------------------------------------------------------------- #

SEG_MODEL = "qwen14b"
#: A page longer than this is read in parts that end at a heading where one falls in the part's second half.
SEG_WINDOW_WORDS = 2000
SEG_MAX_TOKENS = 512
SEG_SYSTEM = (
    "You split a page of government guidance into passages for a search index. A passage is a run of "
    "consecutive elements, and every element belongs to exactly one passage. Someone who retrieves one "
    "passage should get everything needed to apply what it says, so never separate:\n"
    "- a rule or entitlement from the conditions, exceptions and limits that qualify it;\n"
    "- a list from the sentence that introduces it, or a list item from the rest of its list;\n"
    "- a heading from the text under it;\n"
    "- a table row from the rest of its table.\n"
    "Start a new passage where a new rule, step or topic begins. Passages are usually 50 to 250 words; one "
    "may be longer only to keep a rule with its conditions and exceptions.\n"
    'Answer with JSON only, in the form {"starts": [...]}: the numbers of the elements that begin a passage, '
    "in increasing order, beginning with the first element shown.")
_KIND = {"h1": "heading", "h2": "heading", "h3": "heading", "h4": "heading", "p": "paragraph", "li": "list item",
         "tr": "table row"}


def seg_windows(doc: cqa.Doc, limit: int = SEG_WINDOW_WORDS) -> list[tuple[int, int]]:
    sizes = cqa.element_words(doc)
    n, out, s = len(sizes), [], 0
    while s < n:
        e, total = s, 0
        while e < n and (e == s or total + sizes[e] <= limit):
            total += sizes[e]
            e += 1
        if e < n:
            heads = [k for k in range(s + 1, e)
                     if cqa.split_element(doc.elements[k])[0] in ("h1", "h2", "h3") and sum(sizes[s:k]) >= limit / 2]
            if heads:
                e = heads[-1]
        out.append((s, e))
        s = e
    return out


def seg_prompt(doc: cqa.Doc, s: int, e: int) -> str:
    lines = [f"Page: {doc.title}", "", "Elements:"]
    for i in range(s, e):
        tag, text = cqa.split_element(doc.elements[i])
        lines.append(f"[{i}] ({_KIND.get(tag, 'paragraph')}, {cqa.n_words(text)} words) {text}")
    lines += ["", f"The first element shown is [{s}] and the last is [{e - 1}]. "
                  "Which elements begin a passage?"]
    return "\n".join(lines)


def prompt_sha() -> str:
    return hashlib.sha256((SEG_SYSTEM + seg_prompt(cqa.Doc(0, "", "T", ("<p>x</p>",)), 0, 1)).encode()).hexdigest()[:12]


def parse_starts(text: str, s: int, e: int) -> list[int] | None:
    """The passage starts in an answer, or None when it cannot be used: not JSON, no list of whole
    numbers, or a number outside the elements shown. The first element is added if missing."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```\w*\s*|\s*```$", "", t)
    try:
        obj = json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        try:
            obj = json.loads(m.group(0)) if m else None
        except ValueError:
            return None
    starts = obj.get("starts") if isinstance(obj, dict) else obj
    if not isinstance(starts, list) or not starts:
        return None
    if any(isinstance(k, bool) or not isinstance(k, int) or not s <= k < e for k in starts):
        return None
    return sorted(set(starts) | {s})


def _load_seg() -> dict:
    if cqa.LLMSEG_STARTS.exists():
        return json.loads(cqa.LLMSEG_STARTS.read_text(encoding="utf-8"))
    return {"model": SEG_MODEL, "prompt_sha": prompt_sha(), "window_words": SEG_WINDOW_WORDS, "pages": {}}


def llm_segment(model_key: str = SEG_MODEL, *, workers: int = 1, limit: int | None = None) -> dict:
    """Ask the LLM where each passage starts, page by page; saved after every page, so a rerun resumes.
    A part of a page whose answer cannot be used is stored as None (packed as ``fixed``)."""
    from api_budget import BackendError, RateLimitError, TruncatedResponseError
    from api_budget.client import get_client
    from study.run import MODELS

    have = _load_seg()
    if (have["model"], have["prompt_sha"]) != (model_key, prompt_sha()):
        raise RuntimeError(f"{cqa.LLMSEG_STARTS} holds another model or prompt; move it away to start again")
    tier = MODELS[model_key]
    client = get_client()
    todo = [d for d in cqa.documents() if str(d.index) not in have["pages"]][:limit]
    lock = threading.Lock()
    summary = {"pages": 0, "windows": 0, "unusable": 0, "failed": 0}
    t0 = time.time()

    def one(d: cqa.Doc) -> None:
        wins, raw = [], []
        for s, e in seg_windows(d):
            text = ""
            try:
                res = client.complete(messages=[{"role": "user", "content": seg_prompt(d, s, e)}], system=SEG_SYSTEM,
                                      tier=tier, step="study_llmseg", response_format={"type": "json_object"},
                                      max_tokens=SEG_MAX_TOKENS)
                text = res.text
                starts = parse_starts(text, s, e)
            except TruncatedResponseError as exc:
                text, starts = f"[truncated] {exc}"[:300], None
            except (RateLimitError, BackendError) as exc:
                with lock:
                    summary["failed"] += 1
                print(f"  page {d.index}: {str(exc)[:120]}", file=sys.stderr, flush=True)
                return
            wins.append([s, e, starts])
            raw.append(None if starts is not None else text[:300])
        with lock:
            have["pages"][str(d.index)] = {"windows": wins, **({"unusable": raw} if any(raw) else {})}
            summary["pages"] += 1
            summary["windows"] += len(wins)
            summary["unusable"] += sum(w[2] is None for w in wins)
            CHUNKING.mkdir(parents=True, exist_ok=True)
            cqa.LLMSEG_STARTS.write_text(json.dumps(have, separators=(",", ":")), encoding="utf-8")
            if summary["pages"] % 25 == 0:
                print(f"  {summary['pages']}/{len(todo)} pages, {(time.time() - t0) / summary['pages']:.1f}s each, "
                      f"{summary['unusable']} unusable parts", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for f in as_completed([pool.submit(one, d) for d in todo]):
            f.result()
    cqa._llmseg_starts.cache_clear()
    summary["segmented"] = len(have["pages"])
    summary["of"] = len(cqa.documents())
    return summary


# --------------------------------------------------------------------------- #
# Report sections
# --------------------------------------------------------------------------- #


def _available(strategy: str) -> bool:
    from study import retrieve

    try:
        cqa.chunks(cqa.DEFAULT_CHUNK_WORDS, strategy)
    except FileNotFoundError:
        return False
    return retrieve.rankings_path("hybrid", cqa.DEFAULT_CHUNK_WORDS, strategy).exists()


def _per_question(strategy: str, words: int = cqa.DEFAULT_CHUNK_WORDS) -> dict[str, dict]:
    """Per labelled conditional question: separated, a condition-only chunk; per conditional evaluation
    question also coverage and completeness within the fixed top 8's word budget."""
    from study import round7

    out: dict[str, dict] = {}
    for q in cqa.questions():
        if q.kind != "conditional":
            continue
        g = cqa.locate_gold(q, words=words, strategy=strategy)
        if g.all_chunks:
            out[q.id] = {"separated": float(g.separated), "condition_only": float(bool(g.condition_only_chunks))}
    base, env = systems.Env(), systems.Env(words, strategy, "hybrid")
    for q in cqa.eval_questions(["conditional"]):
        budget = sum(c.n_words for c in base.ranked(q)[:systems.DEFAULT_K])
        shown = round7._budget_context(q, env, budget)
        c, a = set(q.conditions), set(q.answer_evidence)
        out.setdefault(q.id, {}).update({"coverage": len(c & shown) / len(c), "complete": float((c | a) <= shown)})
    return out


def _link_summary() -> dict:
    links = cqa._dependency_links()
    glued = nli_links = contra = cosine = 0
    for d in cqa.documents():
        rec = links["pages"][str(d.index)]
        for i in range(1, len(d.elements)):
            if cqa._glued(d, i):
                glued += 1
            elif max(rec["ent"][i] or 0.0, rec["con"][i] or 0.0) >= cqa.NLI_LINK:
                nli_links += 1
                contra += rec["con"][i] > rec["ent"][i]
            else:
                cosine += 1
    total = glued + nli_links + cosine
    breaks = sum(len(cqa.chunk_doc(d, strategy="dependency")) - 1 for d in cqa.documents())
    return {"tau": links["tau"], "target_words": links["target_words"], "tuning_pages": links["tuning_pages"],
            "links": total, "glued": glued / total, "nli": nli_links / total,
            "nli_contradiction": contra / nli_links if nli_links else 0.0, "cosine": cosine / total,
            "breaks": breaks}


def _seg_summary() -> dict:
    rec = cqa._llmseg_starts()
    wins = [w for p in rec["pages"].values() for w in p["windows"]]
    sizes = []
    over = 0
    for d in cqa.documents():
        p = rec["pages"].get(str(d.index))
        if p is None:
            continue
        w = cqa.element_words(d)
        for s, e, starts in p["windows"]:
            if starts is None:
                continue
            cuts = sorted({s, *(k for k in starts if s < k < e)})
            for a, b in zip(cuts, cuts[1:] + [e]):
                sizes.append(sum(w[a:b]))
                over += sum(w[a:b]) > 2 * cqa.DEFAULT_CHUNK_WORDS
    return {"model": rec["model"], "pages": len(rec["pages"]), "windows": len(wins),
            "unusable": sum(w[2] is None for w in wins), "unusable_share": sum(w[2] is None for w in wins) / len(wins),
            "passages": len(sizes), "passage_mean_words": st.fmean(sizes) if sizes else float("nan"),
            "passages_cut": over}


def adaptive_chunking() -> dict:
    """The three chunkers beside the fixed chunks: the measures of ``round7.chunking`` with paired page-bootstrap
    intervals against the fixed chunks, top-k coverage curves, and how each chunker decided."""
    from study import round7
    from study.stats import paired

    designs = [d for d in ADAPTIVE if _available(d[0])]
    if not designs:
        raise FileNotFoundError("no adaptive chunking ready; run `python -m study.round8 links` and `rankings`")
    out = round7.chunking([("fixed", cqa.DEFAULT_CHUNK_WORDS), *designs])
    doc_of = {q.id: q.doc for q in cqa.questions()}
    fixed = _per_question("fixed")
    qs = cqa.eval_questions(["conditional"])
    top = round7.TOPK_CURVE
    env0 = systems.Env()
    fixed_curve = {str(k): round7._coverage(qs, lambda q, k=k: {el for c in env0.ranked(q)[:k] for el in c.elements})
                   for k in top}

    def at_words(size: float) -> float:
        pts = sorted((v["words"], v["coverage"]) for v in fixed_curve.values())
        for (w0, c0), (w1, c1) in zip(pts, pts[1:]):
            if w0 <= size <= w1:
                return c0 + (c1 - c0) * (size - w0) / (w1 - w0)
        return float("nan")

    out["curves"] = {}
    for strategy, words in designs:
        mine = _per_question(strategy, words)
        out[strategy]["vs_fixed"] = {m: paired({k: v[m] for k, v in mine.items() if m in v},
                                               {k: v[m] for k, v in fixed.items() if m in v}, doc_of)
                                     for m in ("separated", "condition_only", "coverage", "complete")}
        env = systems.Env(words, strategy, "hybrid")
        curve = {str(k): round7._coverage(qs, lambda q, k=k, e=env: {el for c in e.ranked(q)[:k] for el in c.elements})
                 for k in top}
        for v in curve.values():
            v["fixed_at_words"] = at_words(v["words"])
        out["curves"][strategy] = curve
        gaps = [v["coverage"] - v["fixed_at_words"] for v in curve.values() if v["fixed_at_words"] == v["fixed_at_words"]]
        out[strategy]["max_gain_at_words"] = max(gaps) if gaps else float("nan")
        out[strategy]["min_gain_at_words"] = min(gaps) if gaps else float("nan")
    out["curves"]["fixed"] = fixed_curve
    gains = [out[s][k] for s in ("dependency", "llmseg") if s in out for k in ("max_gain_at_words", "min_gain_at_words")]
    if gains:                                   # the two adaptive chunkers (the oracle is reported apart)
        out["adaptive_max_gain"], out["adaptive_min_gain"] = max(gains), min(gains)
    if "dependency" in out:
        out["dependency"]["links"] = _link_summary()
    if "llmseg" in out:
        out["llmseg"]["segmenter"] = _seg_summary()
    if "oracle" in out:
        out["oracle"]["gold_pages"] = len(cqa.gold_spans())
        out["oracle"]["gold_spans"] = sum(len(v) for v in cqa.gold_spans().values())
    return out


#: The adaptive chunker run end to end (the better of the two on condition coverage at equal words).
E2E_STRATEGY = "dependency"


def adaptive_end_to_end(strategy: str | None = None) -> dict:
    """``top8`` and ``gold`` with the adaptive chunks against the fixed chunks, end to end on the evaluation
    set with the local generators (as rule-exception chunks were). Exploratory, unadjusted."""
    from study import confirm
    from study.analysis import score_cell
    from study.round6 import _compare, _stats
    from study.run import cell_path

    strategy = strategy or E2E_STRATEGY
    env = systems.Env(cqa.DEFAULT_CHUNK_WORDS, strategy, "hybrid")
    pops = {k: confirm.population("eval", k) for k in ("conditional", "unconditional")}
    out: dict = {"strategy": strategy}
    for m in ("qwen7b", "llama8b"):
        row = {}
        for s in ("top8", "gold"):
            path = cell_path(s, m, "eval", env)
            if not path.exists():
                continue
            a, b = score_cell(path), score_cell(cell_path(s, m, "eval", systems.Env()))
            res = {pop: _compare(a, b, ids) for pop, ids in pops.items()}
            if all(res.values()):
                row[s] = {**res, "adaptive": {p: _stats(a, ids) for p, ids in pops.items()},
                          "fixed": {p: _stats(b, ids) for p, ids in pops.items()}}
        if row:
            out[m] = row
    if len(out) == 1:
        raise FileNotFoundError(f"no {strategy} end-to-end cells yet")
    return out


# --------------------------------------------------------------------------- #
# Comment 3: variability across five demonstration sets
# --------------------------------------------------------------------------- #

#: (generator, prompt) rows of the five-set comparison, in table order
DEMO_ROWS = (("qwen7b", "frozen"), ("llama8b", "frozen"), ("gemma31b", "frozen"), ("nemotron", "frozen"),
             ("qwen7b", "extract"), ("llama8b", "extract"))


def demo_cells(m: str, prompt: str) -> dict[str, object]:
    """``set1`` (the published demonstrations) to ``set5``: the cell files of one generator and prompt.
    A generator whose sets were asked on another provider (``controls.DEMO_ROUTE``) has its frozen set
    asked there again, so that all five come from one provider. Those five are reported once every one
    is complete; until then the generator's usual cells are, so a run in progress changes no table."""
    from study.controls import DEMO_ROUTE, DEMO_SEEDS
    from study.run import RUNS, cell_path

    hosted, check = RUNS / "hosted", RUNS / "provider_check"
    if prompt == "extract":
        return {"set1": hosted / f"gold_pextract__{m}.jsonl",
                **{f"set{s + 1}": hosted / f"gold_pextract_demo{s}__{m}.jsonl" for s in DEMO_SEEDS}}
    if m in DEMO_ROUTE:
        p = DEMO_ROUTE[m][0]
        moved = {"set1": check / f"gold_{p}__{m}.jsonl",
                 **{f"set{s + 1}": check / f"gold_demo{s}_{p}__{m}.jsonl" for s in DEMO_SEEDS}}
        if all(_complete(f) for f in moved.values()):
            return moved
    first = cell_path("gold", m, "eval" if m in ("qwen7b", "llama8b") else "hosted", systems.Env())
    return {"set1": first, **{f"set{s + 1}": hosted / f"gold_demo{s}__{m}.jsonl" for s in DEMO_SEEDS}}


def _complete(path) -> bool:
    """Every question of the hosted subsample that the gold context can answer has a record in ``path``."""
    from study.run import applicable, question_set, read_cell

    if not path.exists():
        return False
    return {q.id for q in applicable("gold", question_set("hosted"))} <= set(read_cell(path))


def _stated(rec: dict | None) -> frozenset[str]:
    """The conditions an answer states, over all its answers (None when the question is missing)."""
    if rec is None:
        return frozenset({"<missing>"})
    return frozenset(c.strip() for a in rec.get("answers") or [] for c in (a[1] if len(a) > 1 else []))


def _spread(vals: list[float]) -> dict:
    return {"mean": st.fmean(vals), "sd": st.stdev(vals) if len(vals) > 1 else 0.0, "min": min(vals), "max": max(vals)}


def demo_variability() -> dict:
    """Per generator and prompt, over the demonstration sets whose cells are complete on the hosted
    subsample: mean, SD and range of each measure, the share of conditional questions whose stated
    conditions are identical in every set, every pairwise F1c difference with its paired page-bootstrap
    interval, and the SD across sets beside the SD across the six prompting strategies (frozen prompt)."""
    from itertools import combinations

    from study import confirm
    from study.analysis import score_cell
    from study.round6 import PROMPTS, _compare, _stats, prompt_robustness
    from study.run import read_cell

    pops = {k: confirm.population("hosted", k) for k in ("conditional", "unconditional")}
    answerable = pops["conditional"] | pops["unconditional"]
    try:
        pr = prompt_robustness()
    except FileNotFoundError:
        pr = {}
    out: dict = {}
    for m, prompt in DEMO_ROWS:
        paths = {k: p for k, p in demo_cells(m, prompt).items() if p.exists()}
        cells = {k: score_cell(p) for k, p in paths.items()}
        cells = {k: c for k, c in cells.items() if answerable <= set(c)}
        if "set1" not in cells or len(cells) < 3:
            continue
        raw = {k: read_cell(paths[k]) for k in cells}
        per = {k: {pop: _stats(c, pops[pop]) for pop in pops} for k, c in cells.items()}
        row: dict = {"sets": sorted(cells), "n_sets": len(cells), "per_set": per}
        for pop, keys in (("conditional", ("cond_precision", "cond_recall", "f1_cond")),
                          ("unconditional", ("f1_cond", "any_condition"))):
            for k in keys:
                row[f"{pop}_{k}"] = _spread([per[n][pop][k] for n in cells])
        row["same_conditions"] = st.fmean(len({_stated(raw[n].get(q)) for n in cells}) == 1
                                          for q in sorted(pops["conditional"]))
        pairs = {f"{a}-{b}": _compare(cells[a], cells[b], pops["conditional"]) for a, b in combinations(sorted(cells), 2)}
        row["pairs"] = pairs
        worst = max(pairs, key=lambda k: abs(pairs[k]["diff"]))
        row["largest_pair"], row["largest"] = worst, pairs[worst]
        row["pairs_excluding_zero"] = sum(p["low"] > 0 or p["high"] < 0 for p in pairs.values())
        if prompt == "frozen" and m in pr:
            strat = [pr[m][p]["conditional"]["f1_cond"] for p in PROMPTS if p in pr[m]]
            row["strategies"] = {"n": len(strat), **_spread(strat)}
        out[f"{m}_{prompt}"] = row
    if not out:
        raise FileNotFoundError("no five-set demonstration cells yet")
    rows = [r for r in out.values() if isinstance(r, dict) and "n_sets" in r]
    out["max_sd_f1c"] = max(r["conditional_f1_cond"]["sd"] for r in rows)
    out["min_sd_f1c"] = min(r["conditional_f1_cond"]["sd"] for r in rows)
    out["max_range_f1c"] = max(r["conditional_f1_cond"]["max"] - r["conditional_f1_cond"]["min"] for r in rows)
    out["max_largest_pair"] = max(abs(r["largest"]["diff"]) for r in rows)
    out["min_same_conditions"] = min(r["same_conditions"] for r in rows)
    out["max_same_conditions"] = max(r["same_conditions"] for r in rows)
    out["pairs_excluding_zero"] = sum(r["pairs_excluding_zero"] for r in rows)
    out["pairs"] = sum(len(r["pairs"]) for r in rows)
    out["max_recall"] = max(r["conditional_cond_recall"]["max"] for r in rows)
    out["max_any_uncond_range"] = max(r["unconditional_any_condition"]["max"] - r["unconditional_any_condition"]["min"]
                                      for r in rows)
    strat = [r["strategies"]["sd"] for r in rows if "strategies" in r]
    if strat:
        out["min_sd_strategies"], out["max_sd_strategies"] = min(strat), max(strat)
    return out


SECTIONS = {"adaptive_chunking": adaptive_chunking, "adaptive_end_to_end": adaptive_end_to_end,
            "demo_variability": demo_variability}


def main(argv: list[str] | None = None) -> int:
    from study import round7

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("links", "llmseg", "rankings", "time-chunkers", *SECTIONS))
    ap.add_argument("--model", default=SEG_MODEL, help="llmseg: the segmenting model (study.run.MODELS key)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="llmseg: at most this many pages")
    args = ap.parse_args(argv)
    if args.action == "links":
        print(json.dumps(links(), indent=1))
    elif args.action == "llmseg":
        print(json.dumps(llm_segment(args.model, workers=args.workers, limit=args.limit), indent=1))
    elif args.action == "rankings":
        ready = [d for d in ADAPTIVE if _chunkable(d[0])]
        print(json.dumps(round7.build_rankings(ready), indent=1))
    elif args.action == "time-chunkers":
        print(json.dumps(round7.time_chunkers(designs=[d for d in ADAPTIVE if _chunkable(d[0])]), indent=1))
    else:
        print(json.dumps(SECTIONS[args.action](), indent=1))
    return 0


def _chunkable(strategy: str) -> bool:
    try:
        cqa.chunks(cqa.DEFAULT_CHUNK_WORDS, strategy)
    except FileNotFoundError:
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
