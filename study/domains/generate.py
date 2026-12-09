"""The gold-context generation test on other collections (journal revision, R1.2; exploratory).

On ConditionalQA the largest loss is at generation: given exactly the gold chunks, generators state
only a minority of the gold conditions as conditions. This module repeats that test, with the
paper's frozen generator contract (``study.reader``), on the collections of ``study.domains``:
``housingqa`` (U.S. state housing statutes), ``trials`` (clinical-trial eligibility, SIGIR 2016
patients) and ``doc2dial`` (U.S. government service pages).

Sample (``sample``; seed 0, fixed, stored the first time in
``study/artifacts/domains/<name>/generation_sample.json`` and reused)
    A question is *eligible* if (a) its gold context (below) has at most ``CAP_WORDS`` words and (b)
    it is unconditional, or conditional with at least one condition element that is not also an
    answer element (``DQuestion.condition_only``; a condition that is also the answer line cannot be
    told apart from evidence). ``trials``: every eligible question. ``housingqa`` and ``doc2dial``:
    ``N_CONDITIONAL`` conditional and ``N_UNCONDITIONAL`` unconditional questions drawn at random
    (``random.Random(SEED).sample`` over the eligible questions sorted by id; all of them if there
    are fewer). The file records how many questions each rule removed.

Context (``context``)
    Exactly the chunks of the fixed 150-word chunker (``measure._chunks``) that hold an answer or a
    condition element, in document order, numbered by ``reader.render_evidence``. Line ``n`` is the
    ``n``-th element of those chunks, so every cited line maps back to a (document, element) id.

Prompt (``system_prompt``, ``ask_for``)
    ``reader.SYSTEM`` with only its first sentence (the domain) replaced (``DOMAIN``); rules 1-5, the
    output contract, the four worked examples (gov.uk questions) and the user-turn format
    (``reader.user_prompt``: "Lines: ... Situation: ... Question: ...") are unchanged. Question and
    situation per collection:

    * ``housingqa``: question = the dataset's yes/no question (written generically; the jurisdiction
      is the question's scope), situation = ``"State: <state>"``.
    * ``trials``: question = ``Is this patient eligible for the trial "<brief title>"?``, situation =
      the patient note (the SIGIR topic text, ``DQuestion.scenario``). Every kept pair is one the
      physicians did not find ineligible, so the expected answer is "yes"; its conditions are the
      criteria labelled "not enough information" (the note leaves them open).
    * ``doc2dial``: question = the first user utterance of the window (the request), situation = the
      later user utterances of the window (``DQuestion.scenario``, empty when there is one). The
      module's ``query`` is these two joined, so nothing is added or lost. Caveat: a later user
      utterance can answer the agent's clarifying question ("Yes, I am a veteran"), so some gold
      preconditions are ones the situation addresses; each record keeps ``situation`` (non-empty or
      not) and the summary splits recall by it.

Cells: ``study/runs/domains/<collection>__<model>.jsonl``, one JSON line per question, appended as it
is answered; a question already in the cell is skipped, and a cell written under another prompt,
model or chunking is refused. An output cut off at the token limit or aborted as degenerate is
recorded as a failed answer (``ok`` false) and not retried, as in ``reader.generate``; a question every
provider refused is left out and asked again on the next run.

Scoring (``summary``), from the cell records only. Conditional questions: condition recall (share
of gold condition-only elements cited as a condition by any answer; micro over elements, macro over
questions), condition precision (share of cited condition elements that are gold condition
elements), the share of gold condition-only elements cited only as evidence and the share not cited
at all (the three shares sum to 1). Unconditional questions: the share whose answers name any
condition. Every record counts, a failed one as citing nothing; ``parse_failure`` is the failed
share. 95% intervals resample documents (``measure.cluster_ci``; the cluster is the answer's
document). Yes/no accuracy is reported where the gold answer is known (``housingqa``; ``trials``,
where it is always "yes"). Sensitivity check: a gold condition is *mentioned* when at least half of
its content words occur in the question or situation (``mentioned``; lexical, deterministic). Rule 4
tells the model not to cite a condition the person's words already raise, which happens in doc2dial
("what if I never change my junior license?" against the gold "If you do not change your junior
license to a senior license"), so recall is also reported over unmentioned conditions only.

    python -m study.domains.generate --collection housingqa trials doc2dial --show 2   # no model
    python -m study.domains.generate --collection housingqa trials doc2dial --model qwen7b llama8b
    python -m study.domains.generate --summary
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import statistics as st
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import settings
from study import cqa, reader
from study.domains import Collection, DQuestion, measure

COLLECTIONS = ("housingqa", "trials", "doc2dial")
SEED = 0
CAP_WORDS = 1500
N_CONDITIONAL = 150
N_UNCONDITIONAL = 100
#: Collections whose every eligible question is asked (no draw).
TAKE_ALL = frozenset({"trials"})
#: ``mentioned``: share of a condition element's content words found in the question or situation.
MENTION_SHARE = 0.5
STRATEGY = "fixed"
WORDS = cqa.DEFAULT_CHUNK_WORDS

OUT = measure.OUT
RUNS = settings.REPO_ROOT / "study" / "runs" / "domains"

_UK = "You answer a person's question about UK government guidance."
DOMAIN: dict[str, str] = {
    "housingqa": "You answer a person's question about US state housing law.",
    "trials": "You answer a person's question about whether a patient is eligible for a clinical trial.",
    "doc2dial": "You answer a person's question about US government services.",
}


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #


def system_prompt(name: str) -> str:
    """``reader.SYSTEM`` with the first sentence replaced by the collection's domain sentence."""
    if not reader.SYSTEM.startswith(_UK + "\n"):
        raise RuntimeError("reader.SYSTEM no longer starts with the domain sentence this module replaces")
    return DOMAIN[name] + reader.SYSTEM[len(_UK):]


def prompt_sha(name: str) -> str:
    blob = json.dumps({"system": system_prompt(name), "demos": reader.DEMOS}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Ask:
    """What ``reader.user_prompt`` reads: ``question`` and ``scenario``."""

    question: str
    scenario: str


def ask_for(name: str, q: DQuestion, col: Collection) -> Ask:
    if name == "housingqa":
        return Ask(q.query, f"State: {q.meta['state']}")
    if name == "trials":
        return Ask(f'Is this patient eligible for the trial "{col.docs[measure.doc_of(q)].title}"?', q.scenario)
    if name == "doc2dial":
        first = q.query
        if q.scenario and q.query.endswith(q.scenario):
            first = q.query[: len(q.query) - len(q.scenario)].strip()
        return Ask(first, q.scenario)
    raise ValueError(f"unknown collection {name!r}")


def gold_answer(name: str, q: DQuestion) -> str | None:
    if name == "housingqa":
        return str(q.meta.get("answer", "")).strip().lower() or None
    if name == "trials":
        return "yes"
    return None


# --------------------------------------------------------------------------- #
# Context
# --------------------------------------------------------------------------- #


def _where(name: str) -> dict:
    return measure.chunk_of(name, STRATEGY)


def context(name: str, q: DQuestion, where: dict) -> tuple[cqa.Chunk, ...]:
    """The gold chunks (answer and condition elements), in document order."""
    cond, ans = measure.gold_chunks(q, where)
    ids = cond | ans
    chunks = measure._chunks(name, STRATEGY)
    docs = sorted({d for d, _ in (*q.answer, *q.conditions)})
    return tuple(c for d in docs for c in chunks[d] if c.id in ids)


def line_ids(chunks) -> dict[int, tuple[int, int]]:
    """Line number -> (document, element), in ``reader.render_evidence``'s numbering."""
    return {n: eid for n, eid in enumerate((e for c in chunks for e in c.element_ids), start=1)}


def _encode(eid) -> str:
    return f"{eid[0]}:{eid[1]}"


def _decode(s: str) -> list[int]:
    d, e = s.split(":")
    return [int(d), int(e)]


@dataclass(frozen=True)
class Item:
    """Everything a call and its scoring need, so the collection can be released before calling."""

    qid: str
    kind: str
    doc: int
    ask: Ask
    chunk_ids: tuple[str, ...]
    evidence: reader.Evidence
    ids: reader.Evidence          # same numbering, each line's text replaced by "doc:element"
    n_words: int
    gold: dict
    answer: str | None
    situation: bool


_STOP = frozenset("""the and for are you your with that this not any can may will was were has have had who what
when which where how why does did from into been being they them their there than then also only other such
shall must under per its it's our out more most some all one two upon after before over each who whom whose
would should could his her him she yes""".split())


def content_words(text: str) -> set[str]:
    import re

    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _STOP}


def mentioned(element: str, ask: Ask) -> bool:
    """Heuristic: at least ``MENTION_SHARE`` of the element's content words occur in the question or
    situation. Such a condition is one the person's own words already raise, which rule 4 tells the
    model not to cite; the summary reports recall without them as a sensitivity check."""
    words = content_words(cqa.split_element(element)[1])
    return bool(words) and len(words & content_words(f"{ask.question} {ask.scenario}")) / len(words) >= MENTION_SHARE


def item(name: str, q: DQuestion, col: Collection, where: dict) -> Item:
    chunks = context(name, q, where)
    ev = reader.render_evidence(chunks)
    lid = line_ids(chunks)
    if ev.n_lines != len(lid) or any(ev.line_element[n] != col.docs[d].elements[e] for n, (d, e) in lid.items()):
        raise RuntimeError(f"{q.id}: rendered lines do not match the chunks' elements")
    ask = ask_for(name, q, col)
    gold = {"answer": [list(e) for e in q.answer], "conditions": [list(e) for e in q.conditions],
            "condition_only": [list(e) for e in q.condition_only],
            "condition_mentioned": [list(e) for e in q.condition_only if mentioned(col.docs[e[0]].elements[e[1]], ask)]}
    return Item(q.id, q.kind, measure.doc_of(q), ask, tuple(c.id for c in chunks), ev,
                reader.Evidence("", {n: _encode(e) for n, e in lid.items()}),
                sum(c.n_words for c in chunks), gold, gold_answer(name, q), bool(ask.scenario.strip()))


# --------------------------------------------------------------------------- #
# Sample
# --------------------------------------------------------------------------- #


def sample_path(name: str) -> Path:
    return OUT / name / "generation_sample.json"


def build_sample(name: str) -> dict:
    col = measure.load(name)
    where = _where(name)
    words: dict[str, int] = {}
    for q in col.questions:
        words[q.id] = sum(c.n_words for c in context(name, q, where))
    counts = {"questions": len(col.questions)}
    pools: dict[str, list[str]] = {}
    for kind in ("conditional", "unconditional"):
        qs = sorted((q for q in col.questions if q.kind == kind), key=lambda q: q.id)
        counts[kind] = len(qs)
        if kind == "conditional":
            counts["conditional_without_condition_only"] = sum(not q.condition_only for q in qs)
            qs = [q for q in qs if q.condition_only]
        counts[f"{kind}_over_cap"] = sum(words[q.id] > CAP_WORDS for q in qs)
        pools[kind] = [q.id for q in qs if words[q.id] <= CAP_WORDS]
        counts[f"{kind}_eligible"] = len(pools[kind])
    picked: dict[str, list[str]] = {}
    for kind, n in (("conditional", N_CONDITIONAL), ("unconditional", N_UNCONDITIONAL)):
        pool = pools[kind]
        take = pool if name in TAKE_ALL or len(pool) <= n else random.Random(SEED).sample(pool, n)
        picked[kind] = sorted(take)
        counts[f"{kind}_sampled"] = len(picked[kind])
    chosen = picked["conditional"] + picked["unconditional"]
    w = [words[i] for i in chosen]
    return {"collection": name, "seed": SEED, "cap_words": CAP_WORDS, "strategy": STRATEGY, "words": WORDS,
            "rule": ("eligible: gold-chunk context <= cap_words words, and conditional questions need a "
                     "condition element that is not an answer element; "
                     + ("all eligible questions" if name in TAKE_ALL else
                        f"{N_CONDITIONAL} conditional + {N_UNCONDITIONAL} unconditional drawn with "
                        f"random.Random({SEED}).sample over eligible ids sorted")),
            "counts": counts,
            "context_words": {"median": st.median(w) if w else None, "max": max(w) if w else None,
                              "eligible_max": CAP_WORDS},
            "conditional": picked["conditional"], "unconditional": picked["unconditional"]}


def sample(name: str) -> dict:
    """The stored sample, built and written the first time."""
    path = sample_path(name)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    s = build_sample(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(s, indent=1), encoding="utf-8")
    return s


def sample_ids(name: str) -> list[str]:
    s = sample(name)
    return s["conditional"] + s["unconditional"]


def prepare(name: str, limit: int | None = None) -> list[Item]:
    col = measure.load(name)
    where = _where(name)
    by_id = {q.id: q for q in col.questions}
    s = sample(name)
    ids = s["conditional"][:limit] + s["unconditional"][:limit]      # ``limit``: at most that many of each kind
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise RuntimeError(f"{name}: {len(missing)} sampled questions are not in the collection, e.g. {missing[:3]}")
    return [item(name, by_id[i], col, where) for i in ids]


def release(name: str) -> None:
    """Drop the cached collection and chunks (the machine is short of memory)."""
    import importlib

    measure._chunks.cache_clear()
    mod = importlib.import_module(f"study.domains.{name}")
    if hasattr(getattr(mod, "load", None), "cache_clear"):
        mod.load.cache_clear()
    gc.collect()


def messages(it: Item) -> list[dict[str, str]]:
    return reader.messages_for(it.ask, it.evidence)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


def cell_path(name: str, model_key: str) -> Path:
    return RUNS / f"{name}__{model_key}.jsonl"


def model_id(model_key: str) -> str:
    from study.run import model_id as mid

    return mid(model_key)


def _call(client, msgs: list[dict], system: str, model_key: str, step: str) -> dict | None:
    """One answer through the model's provider routes in turn (``study.prompts.run_messages``'s policy).

    Returns ``{"text", "prompt_tokens", "completion_tokens", "latency_s", "served_by", "failed"}``;
    ``failed`` marks a truncated or degenerate output (recorded, not retried). Returns ``None`` when
    every provider refused (the question is asked again on the next run)."""
    from api_budget import BackendError, RateLimitError, TruncatedResponseError
    from study.run import MODELS, ROUTES, served_by

    last: Exception | None = None
    for use in ROUTES.get(model_key, (MODELS[model_key],)):
        try:
            res = client.complete(messages=msgs, system=system, tier=use, step=step,
                                  response_format={"type": "json_object"})
        except TruncatedResponseError as exc:
            return {"text": f"[truncated] {exc}"[:300], "prompt_tokens": 0, "completion_tokens": 0,
                    "latency_s": 0.0, "served_by": served_by(use), "failed": True}
        except (RateLimitError, BackendError) as exc:
            if "token repeat limit" in str(exc):
                return {"text": f"[degenerate] {exc}"[:300], "prompt_tokens": 0, "completion_tokens": 0,
                        "latency_s": 0.0, "served_by": served_by(use), "failed": True}
            last = exc
            continue
        return {"text": res.text, "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                "latency_s": round(res.latency_s, 3), "served_by": served_by(use), "failed": False}
    print(f"  {model_key}: every provider refused ({str(last)[:120]})", file=sys.stderr, flush=True)
    return None


def record(name: str, it: Item, config: dict, out: dict) -> dict:
    if out["failed"]:
        parsed, pid = reader.Parsed((), ok=False), reader.Parsed((), ok=False)
    else:
        parsed, pid = reader.parse_output(out["text"], it.evidence), reader.parse_output(out["text"], it.ids)
    return {"qid": it.qid, **config, "kind": it.kind, "doc": it.doc, "chunks": list(it.chunk_ids),
            "n_lines": it.evidence.n_lines, "n_words": it.n_words, "situation": it.situation,
            "gold": it.gold, "gold_answer": it.answer,
            "answers": [[a, list(c)] for a, c in parsed.answers], "evidence": list(parsed.evidence),
            "cited": [[a, [_decode(x) for x in c]] for a, c in pid.answers],
            "evidence_ids": [_decode(x) for x in pid.evidence],
            "ok": parsed.ok, "bad_citations": parsed.bad_citations, "text": out["text"],
            "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
            "latency_s": out["latency_s"], "served_by": out["served_by"]}


def config_for(name: str, model_key: str) -> dict:
    return {"collection": name, "model": model_id(model_key), "prompts": prompt_sha(name),
            "words": WORDS, "strategy": STRATEGY}


def run_cell(name: str, model_key: str, items: list[Item], *, client=None, workers: int = 1) -> dict:
    from study.run import read_cell

    path = cell_path(name, model_key)
    if path.exists():                       # drop a line cut off by an interrupted run before appending
        raw = path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            path.write_bytes(raw[: raw.rfind(b"\n") + 1])
    done = read_cell(path)
    config = config_for(name, model_key)
    for rec in done.values():
        got = {k: rec.get(k) for k in config}
        if got != config:
            diff = {k: (got[k], config[k]) for k in config if got[k] != config[k]}
            raise RuntimeError(f"{path.name} was produced under a different configuration: {diff}")
    todo = [it for it in items if it.qid not in done]
    summary = {"cell": path.stem, "total": len(items), "skipped": len(items) - len(todo), "ran": 0,
               "refused": 0, "failed_outputs": 0}
    if not todo:
        return summary
    if client is None:
        from api_budget.client import get_client

        client = get_client()
    system = system_prompt(name)
    lock = threading.Lock()
    started = time.time()

    def one(it: Item, fh) -> None:
        out = _call(client, messages(it), system, model_key, f"domains_{name}")
        with lock:
            if out is None:
                summary["refused"] += 1
                return
            rec = record(name, it, config, out)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            summary["ran"] += 1
            summary["failed_outputs"] += int(not rec["ok"])
            if summary["ran"] % 25 == 0:
                print(f"  {path.stem}: {summary['ran']}/{len(todo)}, {(time.time() - started) / summary['ran']:.1f}s each",
                      file=sys.stderr, flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        if workers <= 1:
            for it in todo:
                one(it, fh)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for f in as_completed([ex.submit(one, it, fh) for it in todo]):
                    f.result()
    summary["seconds"] = round(time.time() - started, 1)
    return summary


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _ids(xs) -> set[tuple[int, int]]:
    return {tuple(x) for x in xs}


def score_records(recs: list[dict]) -> dict:
    """Element-level condition measures over a cell's records (see the module docstring)."""
    cond = [r for r in recs if r["kind"] == "conditional"]
    unc = [r for r in recs if r["kind"] == "unconditional"]
    out: dict = {"n": len(recs), "parse_failure": st.fmean(not r["ok"] for r in recs) if recs else None,
                 "bad_citations": sum(r.get("bad_citations", 0) for r in recs)}
    el, macro, n_cited, n_correct, ev_only, missed = [], [], 0, 0, 0, 0
    by_sit: dict[bool, list[float]] = {True: [], False: []}
    unmentioned: list[tuple[int, float]] = []
    n_mentioned = 0
    for r in cond:
        gold = _ids(r["gold"]["condition_only"])
        allc = _ids(r["gold"]["conditions"])
        cited = {tuple(e) for _, cs in r["cited"] for e in cs}
        evid = _ids(r["evidence_ids"])
        if not gold:
            continue
        hits = [e in cited for e in sorted(gold)]
        el += [(r["doc"], float(h)) for h in hits]
        by_sit[bool(r.get("situation"))] += [float(h) for h in hits]
        ment = _ids(r["gold"].get("condition_mentioned", ()))
        n_mentioned += len(gold & ment)
        unmentioned += [(r["doc"], float(e in cited)) for e in sorted(gold - ment)]
        macro.append((r["doc"], st.fmean(hits)))
        n_cited += len(cited)
        n_correct += len(cited & allc)
        ev_only += len((gold - cited) & evid)
        missed += len(gold - cited - evid)
    if el:
        n_el = len(el)
        out["conditional"] = {
            "n": len(cond), "gold_condition_elements": n_el,
            "recall": st.fmean(v for _, v in el), "recall_ci": measure.cluster_ci(el),
            "recall_macro": st.fmean(v for _, v in macro), "recall_macro_ci": measure.cluster_ci(macro),
            "precision": n_correct / n_cited if n_cited else None, "cited_conditions": n_cited,
            "evidence_only": ev_only / n_el, "not_cited": missed / n_el,
            "recall_ok_only": _recall_ok(cond),
            "mentioned_share": n_mentioned / n_el,
            "recall_unmentioned": st.fmean(v for _, v in unmentioned) if unmentioned else None,
            "recall_unmentioned_ci": measure.cluster_ci(unmentioned),
            "recall_by_situation": {("with" if k else "without"): {"elements": len(v), "recall": st.fmean(v)}
                                    for k, v in by_sit.items() if v},
            "documents": len({d for d, _ in el})}
    if unc:
        anyc = [(r["doc"], float(any(cs for _, cs in r["cited"]))) for r in unc]
        out["unconditional"] = {"n": len(unc), "any_condition": st.fmean(v for _, v in anyc),
                                "any_condition_ci": measure.cluster_ci(anyc), "documents": len({d for d, _ in anyc})}
    yn = [r for r in recs if r.get("gold_answer") in ("yes", "no")]
    if yn:
        out["yes_no_accuracy"] = {"n": len(yn), "accuracy": st.fmean(
            bool(r["answers"]) and r["answers"][0][0].strip().lower().rstrip(".") == r["gold_answer"] for r in yn)}
    return out


def _recall_ok(cond: list[dict]) -> float | None:
    hits = []
    for r in cond:
        if not r["ok"]:
            continue
        cited = {tuple(e) for _, cs in r["cited"] for e in cs}
        hits += [e in cited for e in _ids(r["gold"]["condition_only"])]
    return st.fmean(hits) if hits else None


def summary(name: str, model_key: str) -> dict:
    from study.run import read_cell

    ids = sample_ids(name)
    done = read_cell(cell_path(name, model_key))
    recs = [done[i] for i in ids if i in done]
    out = {"collection": name, "model": model_key, "sample": len(ids), "answered": len(recs),
           "complete": len(recs) == len(ids)}
    if recs:
        out["model_id"] = recs[0].get("model")
        out["prompts"] = recs[0].get("prompts")
    out.update(score_records(recs))
    return out


def all_summaries(*, include_partial: bool = False) -> dict[str, dict]:
    """``"<collection>__<model>" -> summary`` for every complete cell (and partial ones if asked)."""
    res = {}
    for path in sorted(RUNS.glob("*__*.jsonl")) if RUNS.exists() else ():
        name, model_key = path.stem.split("__", 1)
        if name not in COLLECTIONS or not sample_path(name).exists():
            continue
        s = summary(name, model_key)
        if s["complete"] or include_partial:
            res[path.stem] = s
    return res


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def show(name: str, n: int) -> None:
    """Build the sample and print ``n`` conditional and ``n`` unconditional prompts (no model)."""
    s = sample(name)
    print(f"== {name}: {json.dumps(s['counts'])}\n   context words {s['context_words']}\n   prompt sha {prompt_sha(name)}")
    items = prepare(name)
    sys_words = len(system_prompt(name).split())
    demo_words = sum(len(u.split()) + len(a.split()) for u, a in reader.DEMOS)
    pw = [len(reader.user_prompt(it.ask, it.evidence).split()) for it in items]
    print(f"   user-turn words: median {st.median(pw)}, max {max(pw)}; system {sys_words} + demos {demo_words} words; "
          f"lines: median {st.median(it.evidence.n_lines for it in items)}")
    co = sum(len(it.gold["condition_only"]) for it in items)
    cm = sum(len(it.gold["condition_mentioned"]) for it in items)
    print(f"   condition-only elements {co}, mentioned in question/situation {cm}; "
          f"empty situation {sum(not it.situation for it in items)}/{len(items)}")
    for kind in ("conditional", "unconditional"):
        for it in [i for i in items if i.kind == kind][:n]:
            gold_lines = {k: [ln for ln, e in it.ids.line_element.items() if _decode(e) in it.gold[k]]
                          for k in ("answer", "condition_only")}
            user = reader.user_prompt(it.ask, it.evidence)
            print(f"\n--- {it.qid} ({kind}; {len(user.split())} words, {it.evidence.n_lines} lines; "
                  f"gold answer lines {gold_lines['answer']}, condition-only lines {gold_lines['condition_only']})")
            print(user)


def main(argv: list[str] | None = None) -> int:
    from study.run import MODELS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", nargs="+", default=list(COLLECTIONS), choices=COLLECTIONS)
    ap.add_argument("--model", nargs="+", choices=sorted(MODELS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--show", type=int, default=None, metavar="N",
                    help="build the samples and print N prompts of each kind; calls no model")
    ap.add_argument("--summary", action="store_true", help="print the scores of every complete cell")
    ap.add_argument("--partial", action="store_true", help="with --summary: include incomplete cells")
    args = ap.parse_args(argv)
    if args.summary:
        print(json.dumps(all_summaries(include_partial=args.partial), indent=1))
        return 0
    if args.show is not None:
        for name in args.collection:
            show(name, args.show)
            release(name)
        return 0
    if not args.model:
        ap.error("--model is required to run cells")
    status = 0
    for name in args.collection:
        items = prepare(name, args.limit)
        release(name)
        for model_key in args.model:
            s = run_cell(name, model_key, items, workers=args.workers)
            print(json.dumps(s), flush=True)
            status = status or int(bool(s["refused"]))
    return 3 if status else 0


if __name__ == "__main__":
    raise SystemExit(main())
