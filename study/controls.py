"""Generation controls added for the journal revision (TCSST-26-797; exploratory).

``demos``    Demonstration-set variance (R2.6). The frozen prompt with its four worked examples replaced
             by two other sets drawn, by a fixed rule and seed, from the tuning pages: an unconditional
             yes/no answer, an unconditional extractive answer, a conditional answer with one condition
             and one with two or more, each trimmed to its gold lines and their neighbours as the frozen
             examples are. Cells ``gold_demo<k>__<model>`` on the hosted subsample.
``ejv``      Extract, judge, verify (R1.5, R2.7). Step 1 is the ``extract`` prompt variant's output
             (``study.prompts``): every requirement line, then answers. Step 2 asks the same model,
             once per question, to classify each candidate line of each answer as open, met, not met or
             not a condition, given the situation. Step 3 keeps as conditions only the lines judged
             open. Cells ``gold_pejv__<model>``.
``rerun``    Run-to-run variance of a hosted model (R1.6, R2.10): the frozen prompt and gold context
             asked again, uncached, on 100 questions of the hosted subsample. Cell ``gold_rerun__<model>``.

Second set (``local2``, ``hosted2``): extract-judge-verify inside the retrieval pipeline (the top 8
instead of the gold chunks; cells ``top8_pextract__<model>`` and ``top8_pejv__<model>``), demonstration
sets for a non-frozen strategy (the ``extract`` prompt; cells ``gold_pextract_demo<k>__<model>``) and
for the hosted generator (cells ``gold_demo<k>__nemotron``), and the clean completion protocol on the
hosted generators (``qcclean``).

The quantisation and size controls need no code here: they are ``study.run`` with the models
``qwen7b_q8``, ``llama8b_q8`` and the Qwen2.5 ladder ``qwen3b``, ``qwen3b_q8``, ``qwen3b_fp16``, ``qwen14b``.

    python -m study.controls local                       # B1 + B2 for Qwen2.5-7B and Llama-3.1-8B
    python -m study.controls hosted --model nemotron     # B1 + rerun for Nemotron-3-Ultra
    python -m study.controls local2                      # second set, local generators
    python -m study.controls hosted2                     # second set, hosted generators
    python -m study.controls demos5-local                # sets 4 and 5 (seeds 3, 4), frozen + extract, local
    python -m study.controls demos5-hosted               # all five sets, frozen, Gemma-4-31B and Nemotron-3-Ultra

Second journal revision: two more demonstration sets (``NEW_DEMO_SEEDS``), drawn excluding every example
of the earlier sets (``DISJOINT_FROM``), so that variability is summarised over five sets. Gemma-4-31B's
five sets are asked on the Gemini API (``DEMO_ROUTE``). Nemotron-3-Ultra's sets 4 and 5 are asked on NVIDIA,
where its sets 1-3 ran, whenever its intermittent endpoint answers (``demos5_one``); it answered again on
2026-12-22 after a day of HTTP 404. ``PAID_ROUTE`` is the standby if it goes for good: all five sets through
OpenRouter on KT's NVFP4 endpoint, under the key's spending cap (``api_budget.spend``).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import random
import subprocess
import sys
import time

from api_budget.client import Tier
from study import cqa, reader, systems
from study.prompts import LOCAL, run_messages
from study.run import RUNS, question_set, read_cell

DEMO_SEEDS = (1, 2, 3, 4)
#: the two sets added for the second journal revision
NEW_DEMO_SEEDS = (3, 4)
RERUN_N = 100
RERUN_SEED = 7


# --------------------------------------------------------------------------- #
# Alternative demonstration sets
# --------------------------------------------------------------------------- #


def _trimmed_evidence(q: cqa.Question, env: systems.Env) -> reader.Evidence | None:
    """The question's single gold chunk cut to its gold elements and one neighbour either side."""
    g = env.gold(q)
    if len(g.all_chunks) != 1:
        return None
    chunk = env.chunk(next(iter(g.all_chunks)))
    gold = set(q.evidences) | set(q.conditions)
    keep = {i for i, el in enumerate(chunk.elements) if el in gold}
    if not keep or not gold <= set(chunk.elements):
        return None
    keep |= {i + d for i in keep for d in (-1, 1) if 0 <= i + d < len(chunk.elements)}
    trimmed = dataclasses.replace(chunk, elements=tuple(el for i, el in enumerate(chunk.elements) if i in keep))
    return reader.render_evidence([trimmed])


def _reply(q: cqa.Question, ev: reader.Evidence) -> str:
    line = {el: n for n, el in ev.line_element.items()}
    (answer, conds), = q.answers
    support = sorted(line[e] for e in (q.answer_evidence or set(q.evidences)) if e in line)
    return json.dumps({"answers": [{"answer": answer, "evidence": support, "conditions": sorted(line[c] for c in conds)}]})


SLOTS = (("unconditional", "yesno", 0), ("unconditional", "extractive", 0), ("conditional", "yesno", 1),
         ("conditional", None, 2))


def _slot_of(q: cqa.Question) -> int | None:
    n = len(q.conditions)
    for k, (kind, atype, nc) in enumerate(SLOTS):
        if q.kind != kind or (atype and q.answer_type != atype):
            continue
        if (nc == 0 and n == 0) or (nc == 1 and n == 1) or (nc == 2 and n >= 2):
            return k
    return None


#: Seeds 1 and 2 were drawn independently of each other and share two of their four examples. The sets
#: added for the second journal revision (seeds 3 and 4) are drawn excluding every example of the sets
#: before them, so each adds four examples no other set has.
DISJOINT_FROM = 3


@functools.lru_cache(maxsize=None)
def _demo_pool(max_lines: int) -> dict[int, tuple]:
    env = systems.Env()
    pool: dict[int, list] = {k: [] for k in range(len(SLOTS))}
    for q in sorted(cqa.tuning_questions(), key=lambda q: q.id):
        if q.id in reader.DEMO_QUESTION_IDS or q.kind == "unanswerable" or len(q.answers) != 1:
            continue
        k = _slot_of(q)
        ev = _trimmed_evidence(q, env) if k is not None else None
        if ev is not None and 2 <= ev.n_lines <= max_lines:
            pool[k].append((q, ev))
    return {k: tuple(v) for k, v in pool.items()}


@functools.lru_cache(maxsize=None)
def demo_picks(seed: int, max_lines: int = 10) -> tuple:
    """The (question, trimmed evidence) of each slot of demonstration set ``seed``."""
    pool = _demo_pool(max_lines)
    avoid: set[str] = set()
    if seed >= DISJOINT_FROM:
        for s in range(1, seed):
            avoid |= {q.id for q, _ in demo_picks(s, max_lines)}
    rng = random.Random(seed)
    used_docs = {q.doc for q in cqa.tuning_questions() if q.id in reader.DEMO_QUESTION_IDS}
    out = []
    for k in range(len(SLOTS)):
        cands = [(q, ev) for q, ev in pool[k] if q.doc not in used_docs and q.id not in avoid]
        q, ev = rng.choice(cands)
        used_docs.add(q.doc)
        out.append((q, ev))
    return tuple(out)


def demo_set(seed: int, *, max_lines: int = 10) -> tuple[tuple[str, str], ...]:
    """Four worked examples in the frozen examples' roles, drawn from the tuning pages."""
    return tuple((reader.user_prompt(q, ev), _reply(q, ev)) for q, ev in demo_picks(seed, max_lines))


def demo_sha(demos) -> str:
    return hashlib.sha256(json.dumps({"system": reader.SYSTEM, "demos": demos}, sort_keys=True).encode()).hexdigest()


def _as_extract(reply: str) -> str:
    """A worked example's reply in the ``extract`` format: its gold conditions are its requirement lines."""
    r = json.loads(reply)
    return json.dumps({"requirements": sorted({n for a in r["answers"] for n in a["conditions"]}), **r})


def run_demos(model_key: str, seed: int, *, workers: int = 1, variant: str | None = None,
              moved: bool = False, stop_after: int | None = None) -> dict:
    """One demonstration set. ``moved``: through the model's ``DEMO_ROUTE`` instead of its usual routes,
    in cell ``provider_check/gold_demo<k>_<provider>__<model>``. ``stop_after``: as ``run_messages``."""
    from study import prompts
    from study.run import applicable

    demos = demo_set(seed)
    if variant == "extract":
        demos = tuple((u, _as_extract(a)) for u, a in demos)
    elif variant is not None:
        raise ValueError(f"no demonstration format for the {variant!r} prompt")
    system_prompt = reader.SYSTEM if variant is None else prompts.VARIANTS[variant]
    tag = f"demo{seed}" if variant is None else f"p{variant}_demo{seed}"

    def build(q, ev):
        msgs = []
        for u, a in demos:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        return msgs + [{"role": "user", "content": reader.user_prompt(q, ev)}]

    sha = hashlib.sha256(json.dumps({"system": system_prompt, "demos": demos}, sort_keys=True).encode()).hexdigest()
    if moved:
        provider, tier = DEMO_ROUTE[model_key]
        return run_messages(system="gold", cell=f"gold_{tag}_{provider}__{model_key}", label=f"gold_{tag}",
                            sha=sha, model_key=model_key, qset="provider_check", build=build,
                            system_prompt=system_prompt, max_tokens=768, step=f"study_{tag}", workers=workers,
                            questions=applicable("gold", question_set("hosted")), routes=(tier,),
                            stop_after=stop_after)
    return run_messages(system="gold", cell=f"gold_{tag}__{model_key}", label=f"gold_{tag}",
                        sha=sha, model_key=model_key, qset="hosted", build=build, system_prompt=system_prompt,
                        max_tokens=768, step=f"study_{tag}", workers=workers, stop_after=stop_after)


# --------------------------------------------------------------------------- #
# Extract, judge, verify
# --------------------------------------------------------------------------- #

JUDGE_SYSTEM = """\
You check the conditions of answers about UK government guidance.
You are given numbered lines copied from official guidance pages, a person's situation and question, draft answers, and for each answer the candidate lines that may state a requirement for it.
For every candidate line decide its status for that answer:
- "open": it states something that must also be true for the answer to hold, and the situation does not say whether it is true;
- "met": the situation shows it is true;
- "not_met": the situation shows it is false;
- "not_a_condition": it states the answer itself, or background, or something the answer does not depend on.
Reply with JSON only, in this form:
{"answers": [{"answer": "...", "checks": [{"line": n, "status": "open"}]}]}"""

#: The frozen worked examples as judge cases: same lines, situations and answers; candidate lines are
#: the requirement lines the ``extract`` variant's examples list, and the verdicts give the gold
#: conditions exactly.
_JUDGE_DEMOS = (
    ([("yes", [2], [3])], {"answers": [{"answer": "yes", "checks": [{"line": 3, "status": "met"}]}]}),
    ([("within 6 weeks", [3], [1])], {"answers": [{"answer": "within 6 weeks", "checks": [{"line": 1, "status": "met"}]}]}),
    ([("yes", [1], [1])], {"answers": [{"answer": "yes", "checks": [{"line": 1, "status": "open"}]}]}),
    ([("at least 6 years", [2], [3, 4, 5])],
     {"answers": [{"answer": "at least 6 years", "checks": [{"line": 3, "status": "open"}, {"line": 4, "status": "open"},
                                                            {"line": 5, "status": "not_a_condition"}]}]}),
)


def _drafts(answers) -> str:
    rows = []
    for i, (a, ev, cand) in enumerate(answers, 1):
        rows.append(f'{i}. "{a}" (stated by lines {ev or "none"}); candidate lines: {cand}')
    return "Draft answers:\n" + "\n".join(rows)


def judge_messages(user: str, answers) -> list[dict[str, str]]:
    msgs = []
    for (demo_user, _), (demo_answers, verdict) in zip(reader.DEMOS, _JUDGE_DEMOS):
        msgs += [{"role": "user", "content": f"{demo_user}\n\n{_drafts(demo_answers)}"},
                 {"role": "assistant", "content": json.dumps(verdict)}]
    return msgs + [{"role": "user", "content": f"{user}\n\n{_drafts(answers)}"}]


def judge_sha() -> str:
    return hashlib.sha256(json.dumps({"system": JUDGE_SYSTEM, "demos": _JUDGE_DEMOS}, sort_keys=True).encode()).hexdigest()


def candidates(step1: dict, ev: reader.Evidence) -> list[tuple[str, list[int], list[int]]]:
    """Per draft answer: its text, its evidence lines and its candidate condition lines (the extracted
    requirement lines plus any condition it already cites)."""
    line = {el: n for n, el in ev.line_element.items()}
    raw = None
    for cand in (step1.get("text") or "", *(m.group(0) for m in [reader._JSON_RE.search(step1.get("text") or "")] if m)):
        try:
            raw = json.loads(cand)
            break
        except (TypeError, ValueError):
            continue
    reqs = [int(x) for x in (raw or {}).get("requirements", []) if str(x).isdigit() and int(x) in ev.line_element] \
        if isinstance(raw, dict) else []
    support = sorted(line[e] for e in step1.get("evidence", []) if e in line)
    out = []
    for a, conds in step1.get("answers", []):
        cand = sorted(set(reqs) | {line[c] for c in conds if c in line})
        out.append((a, support, cand))
    return out


def parse_judge(text: str, ev: reader.Evidence, drafts) -> reader.Parsed:
    raw = None
    for cand in (text, *(m.group(0) for m in [reader._JSON_RE.search(text or "")] if m)):
        try:
            raw = json.loads(cand)
            break
        except (TypeError, ValueError):
            continue
    items = raw.get("answers") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return reader.Parsed(tuple((a, ()) for a, _, _ in drafts), ok=False)
    out, bad = [], 0
    for k, (a, _, cand) in enumerate(drafts):       # verdicts are matched to drafts by position
        item = items[k] if k < len(items) and isinstance(items[k], dict) else {}
        keep = []
        for chk in item.get("checks") or []:
            try:
                n = int(chk.get("line"))
            except (TypeError, ValueError, AttributeError):
                bad += 1
                continue
            if n in cand and str(chk.get("status", "")).strip().lower() == "open":
                keep.append(ev.line_element[n])
            elif n not in ev.line_element:
                bad += 1
        out.append((a, tuple(dict.fromkeys(keep))))
    return reader.Parsed(tuple(out), ok=True, bad_citations=bad)


def run_ejv(model_key: str, *, workers: int = 1, limit: int | None = None, system: str = "gold") -> dict:
    step1 = read_cell(RUNS / "hosted" / f"{system}_pextract__{model_key}.jsonl")
    drafts_of: dict[str, list] = {}

    def build(q, ev):
        rec = step1.get(q.id)
        if rec is None:
            raise RuntimeError(f"step 1 ({system}_pextract__{model_key}) has no answer for {q.id}")
        drafts = candidates(rec, ev)
        drafts_of[q.id] = drafts
        if not any(c for _, _, c in drafts):
            return None
        return judge_messages(reader.user_prompt(q, ev), drafts)

    def keep_drafts(q, ev):        # nothing to judge: the drafts stand, with no conditions
        return reader.Parsed(tuple((a, ()) for a, _, _ in drafts_of[q.id]), ok=True)

    return run_messages(system=system, cell=f"{system}_pejv__{model_key}", label=f"{system}_pejv", sha=judge_sha(),
                        model_key=model_key, qset="hosted", build=build, system_prompt=JUDGE_SYSTEM,
                        max_tokens=768, step="study_ejv", workers=workers, extra=keep_drafts, limit=limit,
                        parse=lambda text, ev, q: parse_judge(text, ev, drafts_of[q.id]))


# --------------------------------------------------------------------------- #
# Uncached repeat
# --------------------------------------------------------------------------- #


def rerun_questions() -> list[cqa.Question]:
    qs = sorted((q for q in question_set("hosted") if q.kind != "unanswerable"), key=lambda q: q.id)
    return sorted(random.Random(RERUN_SEED).sample(qs, RERUN_N), key=lambda q: q.id)


def run_rerun(model_key: str, *, workers: int = 1) -> dict:
    return run_messages(system="gold", cell=f"gold_rerun__{model_key}", label="gold", sha=reader.prompts_sha(),
                        model_key=model_key, qset="hosted", build=lambda q, ev: reader.messages_for(q, ev),
                        system_prompt=reader.SYSTEM, max_tokens=None, step="study_rerun", workers=workers,
                        use_cache=False, questions=rerun_questions())


# --------------------------------------------------------------------------- #


def local() -> int:
    for m in LOCAL:
        for other in ("scopecompose-qwen7b", "scopecompose-reader"):
            subprocess.run(["ollama", "stop", other], capture_output=True)
        print(json.dumps(run_ejv(m)), flush=True)
        for seed in DEMO_SEEDS:
            print(json.dumps(run_demos(m, seed)), flush=True)
    return 0


def hosted(model_key: str, workers: int) -> int:
    """Repeat passes until complete: a question refused with HTTP 429 is asked again next pass."""
    for _ in range(12):
        failed = 0
        try:
            for r in (run_ejv(model_key, workers=workers), run_rerun(model_key, workers=workers)):
                failed += r["failed"]
                print(json.dumps(r), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"paused ({str(exc)[:120]})", file=sys.stderr, flush=True)
            failed += 1
        if not failed:
            return 0
        time.sleep(120)
    return 1


HOSTED_COMPLETION = ("nemotron", "gemma31b", "oss20b")

#: NVIDIA withdrew gpt-oss-20b and Gemma-4-31B before their clean completion ran (deviation 8), so it ran
#: on Groq and on the Gemini API. Their top-8 baselines, mostly NVIDIA's, are asked again on those providers,
#: so the completion effect compares answers from one provider and the two providers' top-8 answers measure
#: the provider change itself.
LATE_PROVIDER = {"gemma31b": "google", "oss20b": "groq"}


def top8_rerun_cell(model_key: str) -> str:
    return f"top8_{LATE_PROVIDER[model_key]}__{model_key}"


GEMMA_TOP8_GOOGLE = top8_rerun_cell("gemma31b")


def set_aside_other_providers(model_key: str) -> int:
    """Move the model's ``qcclean`` answers served by another provider than ``LATE_PROVIDER`` (written
    before the change) to the provider check, one file per provider, so the cell comes from one provider;
    they stay as pairs with it. Returns the count moved."""
    src = RUNS / "hosted" / f"qcclean__{model_key}.jsonl"
    if not src.exists():
        return 0
    lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prov = lambda ln: json.loads(ln).get("served_by", "").split(":")[0]
    old = [ln for ln in lines if prov(ln) != LATE_PROVIDER[model_key]]
    for p in sorted({prov(ln) for ln in old}):
        dst = RUNS / "provider_check" / f"qcclean__{model_key}_{p}.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(ln + "\n" for ln in old if prov(ln) == p))
    if old:
        keep = [ln for ln in lines if prov(ln) == LATE_PROVIDER[model_key]]
        src.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8", newline="\n")
    return len(old)


def run_gold_rerun(model_key: str, *, workers: int = 1, stop_after: int | None = None) -> dict:
    """The model's frozen gold-context cell asked again through its ``DEMO_ROUTE``, so that demonstration
    sets asked there compare with a frozen set from the same provider (cell ``gold_<provider>__<model>``)."""
    from study.run import applicable

    provider, tier = DEMO_ROUTE[model_key]
    return run_messages(system="gold", cell=f"gold_{provider}__{model_key}", label="gold",
                        sha=reader.prompts_sha(), model_key=model_key, qset="provider_check",
                        build=lambda q, ev: reader.messages_for(q, ev), system_prompt=reader.SYSTEM,
                        max_tokens=None, step="study_provider_check", workers=workers, use_cache=False,
                        questions=applicable("gold", question_set("hosted")), routes=(tier,),
                        stop_after=stop_after)


def run_top8_rerun(model_key: str, *, workers: int = 1) -> dict:
    """The model's top-8 cell asked again through its current route (``LATE_PROVIDER``)."""
    from study.run import applicable

    return run_messages(system="top8", cell=top8_rerun_cell(model_key), label="top8", sha=reader.prompts_sha(),
                        model_key=model_key, qset="provider_check",
                        build=lambda q, ev: reader.messages_for(q, ev), system_prompt=reader.SYSTEM,
                        max_tokens=None, step="study_provider_check", workers=workers, use_cache=False,
                        questions=applicable("top8", question_set("hosted")))


def local2() -> int:
    from study import prompts

    for m in LOCAL:
        for other in ("scopecompose-qwen7b", "scopecompose-reader"):
            subprocess.run(["ollama", "stop", other], capture_output=True)
        print(json.dumps(prompts.run_variant("top8", "extract", m)), flush=True)
        print(json.dumps(run_ejv(m, system="top8")), flush=True)
        for seed in DEMO_SEEDS:
            print(json.dumps(run_demos(m, seed, variant="extract")), flush=True)
    return 0


def hosted2(workers: int, models: tuple[str, ...] = HOSTED_COMPLETION) -> int:
    """Repeat passes until complete, as ``hosted``. Each job is isolated, so one
    unavailable model never holds up the others."""
    from study import prompts, qualifier  # noqa: F401  (registers the completion systems)
    from study.run import run_cell

    jobs = []
    if "nemotron" in models:
        jobs += [(f"demos{s}", lambda s=s: run_demos("nemotron", s, workers=workers)) for s in DEMO_SEEDS]
        jobs += [("extract", lambda: prompts.run_variant("top8", "extract", "nemotron", workers=workers)),
                 ("ejv", lambda: run_ejv("nemotron", workers=workers, system="top8"))]
    jobs += [(f"qcclean__{m}", lambda m=m: run_cell("qcclean", m, "hosted", workers=workers)) for m in models]
    for m in models:
        if m in LATE_PROVIDER and (moved := set_aside_other_providers(m)):
            print(f"set aside {moved} {m} qcclean answers from earlier providers", file=sys.stderr, flush=True)
    jobs += [(top8_rerun_cell(m), lambda m=m: run_top8_rerun(m, workers=workers)) for m in models if m in LATE_PROVIDER]
    for _ in range(12):
        failed = 0
        for name, job in jobs:
            try:
                r = job()
                failed += r.get("failed", 0)
                print(json.dumps(r), flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"{name} paused ({str(exc)[:300]})", file=sys.stderr, flush=True)
                failed += 1
        if not failed:
            return 0
        time.sleep(120)
    return 1


class GroqKeyPool:
    """One Groq backend per key, the calls spread over them: a key that answers 429 rests for the time Groq
    asks (at least a minute) while the others carry on; with every key resting the last 429 is raised and
    the client's own backoff applies. The provider and model stay the same, so ``served_by`` is unchanged."""

    def __init__(self, backends: list) -> None:
        import threading

        self.backends = backends
        self.rest_until = [0.0] * len(backends)
        self.turn = 0
        self.lock = threading.Lock()

    def _pick(self) -> int | None:
        with self.lock:
            now, n = time.time(), len(self.backends)
            order = [(self.turn + k) % n for k in range(n)]
            self.turn = (self.turn + 1) % n
            return next((j for j in order if self.rest_until[j] <= now), None)

    def complete(self, **kwargs):
        from api_budget.backends import RateLimitError
        from api_budget.client import retry_after_seconds

        last: Exception | None = None
        for _ in self.backends:
            j = self._pick()
            if j is None:
                break
            try:
                return self.backends[j].complete(**kwargs)
            except RateLimitError as exc:
                last = exc
                wait = min(max(retry_after_seconds(str(exc)) or 60.0, 60.0), 3600.0)
                limit = "per day" if "(TPD)" in str(exc) or "per day" in str(exc) else "per minute"
                with self.lock:
                    self.rest_until[j] = time.time() + wait
                print(f"  groq key {j + 1}: 429 {limit}, resting {wait:.0f}s", file=sys.stderr, flush=True)
        with self.lock:
            wake = max(min(self.rest_until) - time.time(), 1.0)
        raise RateLimitError(f"429: every Groq key is resting; try again in {wake:.1f}s") from last


def groq_keys(names: str = r"GROQ_KEY-\d+") -> list[str]:
    """The Groq keys in ``.env`` whose names match ``names``, in name order (values never printed)."""
    import re

    from dotenv import dotenv_values

    import settings

    vals = dotenv_values(settings.REPO_ROOT / ".env")
    return [v.strip() for k, v in sorted(vals.items()) if re.fullmatch(names, k) and v and v.strip()]


def groq_pool(workers: int) -> int:
    """gpt-oss-20b's top-8 repeat on Groq with every key in ``groq_keys()`` sharing the calls."""
    from api_budget.backends import OpenAICompatibleBackend
    from api_budget.client import get_client

    import settings

    keys = groq_keys()
    if not keys:
        print("no GROQ_KEY-n entries in .env", file=sys.stderr)
        return 1
    spec = settings.models().provider("groq")
    client = get_client()
    client._backends["groq"] = GroqKeyPool(
        [OpenAICompatibleBackend("groq", spec.base_url, k, timeout=spec.timeout_s) for k in keys])
    print(f"groq pool: {len(keys)} keys, {workers} workers", file=sys.stderr, flush=True)
    for _ in range(12):
        r = run_top8_rerun("oss20b", workers=workers)
        print(json.dumps(r), flush=True)
        if not r.get("failed", 0):
            return 0
        time.sleep(120)
    return 1


def demos5_local() -> int:
    """The two demonstration sets added in the second journal revision (``NEW_DEMO_SEEDS``), for the frozen
    and the extraction prompt, with the local generators; cells resume where they stopped."""
    for m in LOCAL:
        for other in ("scopecompose-qwen7b", "scopecompose-reader"):
            subprocess.run(["ollama", "stop", other], capture_output=True)
        for seed in NEW_DEMO_SEEDS:
            print(json.dumps(run_demos(m, seed)), flush=True)
            print(json.dumps(run_demos(m, seed, variant="extract")), flush=True)
    return 0


def wait_until_served(model_key: str, *, hours: float = 48.0, every: float = 900.0, client=None,
                      routes=None) -> bool:
    """One short, uncached request per provider route (``routes``, else the model's ``ROUTES``) until one
    answers; ``False`` after ``hours``.

    On 2026-12-19 NVIDIA marked Nemotron-3-Ultra's function DEGRADED on both keys (HTTP 400, "cannot
    be invoked"): every request fails in seconds, so a pass would send 250 questions x 4 attempts x 2
    routes for nothing. This costs one request per route every ``every`` seconds instead."""
    from api_budget import TruncatedResponseError
    from api_budget.client import get_client
    from api_budget.spend import BudgetExhausted
    from study.run import MODELS, ROUTES

    client = client or get_client()
    give_up = time.time() + hours * 3600
    tries = 0
    while True:
        last = ""
        for tier in routes or ROUTES.get(model_key, (MODELS[model_key],)):
            try:
                client.complete(messages=[{"role": "user", "content": "Reply with the word OK."}], tier=tier,
                                step="study_probe", max_tokens=16, use_cache=False)
                return True
            except TruncatedResponseError:       # it answered, only at more length than 16 tokens
                return True
            except BudgetExhausted:              # the spending cap: waiting cannot help
                raise
            except Exception as exc:  # noqa: BLE001
                last = str(exc)[:200]
        if time.time() + every > give_up:
            return False
        if tries % max(1, round(1800 / every)) == 0:          # first failure, then every half hour
            print(f"{time.strftime('%d %b %H:%M')} {model_key} not served ({last}); checking every "
                  f"{every / 60:.0f} min", file=sys.stderr, flush=True)
        tries += 1
        time.sleep(every)


#: Hosted generators whose five sets are all asked on another provider than their published cells', the
#: frozen one included (``run_gold_rerun``), in cells ``provider_check/gold[_demo<k>]_<label>__<model>``.
#: NVIDIA withdrew Gemma-4-31B on 2026-11-24, so Gemma's sets come from the Gemini API. Nemotron-3-Ultra stays
#: on NVIDIA, where its sets 1-3 ran: only its sets 4 and 5 are asked, whenever the endpoint answers.
DEMO_ROUTE = {"gemma31b": ("google", Tier.STUDY_GEMMA31B_GG)}
#: Not used unless added to ``DEMO_ROUTE``: Nemotron's five sets through OpenRouter on KT's NVFP4 endpoint
#: (CoreWeave, the bf16 host behind ``STUDY_NEMOTRON_OR``, stopped serving it), paid and capped. The label
#: ``kt`` keeps those cells apart from the partial CoreWeave ones (``gold_openrouter__*``).
PAID_ROUTE = {"nemotron": ("kt", Tier.STUDY_NEMOTRON_KT)}
DEMOS5_HOSTED = ("gemma31b", "nemotron")


def demos5_jobs(model_key: str, workers: int, stop_after: int | None = None) -> list[tuple[str, object]]:
    """The cells a hosted generator needs for five sets: every set through its ``DEMO_ROUTE``, frozen one
    included, or for a generator without one only the added sets on its usual routes."""
    if model_key in DEMO_ROUTE:
        return ([("gold rerun", lambda: run_gold_rerun(model_key, workers=workers, stop_after=stop_after))]
                + [(f"demos{s}", lambda s=s: run_demos(model_key, s, workers=workers, moved=True,
                                                         stop_after=stop_after))
                   for s in DEMO_SEEDS])
    return [(f"demos{s}", lambda s=s: run_demos(model_key, s, workers=workers, stop_after=stop_after))
            for s in NEW_DEMO_SEEDS]


def demos5_one(model_key: str, workers: int, *, hours: float = 72.0, every: float = 120.0,
               stop_after: int = 6, max_passes: int = 500) -> int:
    """One hosted generator's demonstration sets (frozen prompt), in passes until complete, for up to
    ``hours``. Before each pass a probe every ``every`` seconds waits until the model answers at all; a pass
    stops asking once ``stop_after`` questions in a row have failed (the provider went down again), so an
    intermittent endpoint is used whenever it is up and costs one probe per ``every`` while it is down."""
    from api_budget.spend import BudgetExhausted

    jobs = demos5_jobs(model_key, workers, stop_after)
    routes = (DEMO_ROUTE[model_key][1],) if model_key in DEMO_ROUTE else None
    if routes and not paid_route_ready(routes[0]):
        return 4
    if routes and _spend_cap(routes[0]) is not None:
        hours = min(hours, PAID_HOURS)
    give_up = time.time() + hours * 3600
    try:
        return _demos5_passes(model_key, jobs, routes, give_up, hours, every, max_passes)
    except BudgetExhausted as exc:
        print(f"{model_key}: STOPPED, nothing more will be sent: {exc}. Answers written so far are kept.",
              file=sys.stderr, flush=True)
        return 3


#: The longest a run on a paid route keeps trying: OpenRouter refunds unused credit only within 24 hours of
#: the purchase, so a run that cannot finish must end well inside that.
PAID_HOURS = 12.0


def _spend_cap(tier) -> float | None:
    import settings

    return settings.models().provider(settings.models().tier(tier.value).provider).spend_cap_usd


def paid_route_ready(tier) -> bool:
    """For a route with a spending cap: print what the OpenRouter account holds, and ``False`` (nothing is
    sent) unless the key's own limit is set at or under the cap and its account has the credit."""
    import settings
    from api_budget.spend import openrouter_account, preflight

    spec = settings.models().provider(settings.models().tier(tier.value).provider)
    if spec.spend_cap_usd is None:
        return True
    try:
        acct = openrouter_account(spec.base_url, spec.api_key)
    except Exception as exc:  # noqa: BLE001
        print(f"not started: {exc}", file=sys.stderr, flush=True)
        return False
    limit = "none" if acct["limit"] is None else f"${acct['limit']:.2f}"
    print(f"OpenRouter: ${acct['credits']:.2f} credit bought, ${acct['credits'] - acct['account_usage']:.2f} left; "
          f"this key's limit {limit}, spent ${acct['usage']:.4f}; the run stops before ${spec.spend_cap_usd:.2f}",
          file=sys.stderr, flush=True)
    problems = preflight(spec.spend_cap_usd, acct)
    for p in problems:
        print(f"not started: {p}", file=sys.stderr, flush=True)
    return not problems


def _demos5_passes(model_key, jobs, routes, give_up, hours, every, max_passes) -> int:
    from api_budget.spend import BudgetExhausted

    for _ in range(max_passes):
        left = (give_up - time.time()) / 3600
        if left <= 0 or not wait_until_served(model_key, routes=routes, every=every, hours=left):
            break
        failed = 0
        for name, job in jobs:
            try:
                r = job()
                failed += r.get("failed", 0)
                print(json.dumps(r), flush=True)
            except BudgetExhausted:
                raise
            except Exception as exc:  # noqa: BLE001
                print(f"{model_key} {name} paused ({str(exc)[:300]})", file=sys.stderr, flush=True)
                failed += 1
        if not failed:
            print(f"{model_key}: all demonstration sets complete", file=sys.stderr, flush=True)
            return 0
        time.sleep(every)
    print(f"{model_key}: not complete after {hours:.0f} hours; rerun to resume", file=sys.stderr, flush=True)
    return 1


def demos5_hosted(workers: int, models: tuple[str, ...] = DEMOS5_HOSTED) -> int:
    """``demos5_one`` for each hosted generator at once (they are on different providers)."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        codes = list(pool.map(lambda m: demos5_one(m, workers), models))
    return max(codes, default=0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=("local", "hosted", "local2", "hosted2", "groq-pool", "show-demos",
                                      "demos5-local", "demos5-hosted"))
    ap.add_argument("--model", default=None, help="hosted: default nemotron; demos5-hosted: default both")
    ap.add_argument("--models", nargs="+", choices=HOSTED_COMPLETION, default=list(HOSTED_COMPLETION),
                    help="hosted2 only: the generators to finish")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    if args.which == "show-demos":
        for seed in DEMO_SEEDS:
            for u, a in demo_set(seed):
                print(f"--- seed {seed}\n{u}\n=> {a}\n")
        return 0
    if args.which == "demos5-local":
        return demos5_local()
    if args.which == "demos5-hosted":
        return demos5_hosted(args.workers, (args.model,) if args.model else DEMOS5_HOSTED)
    if args.which == "local2":
        return local2()
    if args.which == "hosted2":
        return hosted2(args.workers, tuple(args.models))
    if args.which == "groq-pool":
        return groq_pool(args.workers)
    return local() if args.which == "local" else hosted(args.model or "nemotron", args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
