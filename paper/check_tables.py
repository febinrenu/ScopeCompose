"""Rescore every F1-with-conditions cell of Tables 6 and 10, and Table 5's means and SDs over demonstration sets,
with the official ConditionalQA evaluate.py, from the raw cell files and the raw benchmark files, without the
study's scoring code, and compare with the generated LaTeX tables.

    python paper/check_tables.py
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ev", ROOT / "third_party" / "conditionalqa" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

refs = {}
for split in ("train", "dev"):
    for d in json.load(open(ROOT / "data" / "external" / "conditionalqa" / f"{split}.json", encoding="utf-8")):
        refs[d["id"]] = d["answers"]

LABEL = {"closed": "closed-book", "gold": "gold", "gold_nocondel": r"gold\,$-$\,cond.\ elements",
         "gold_nocondchk": r"gold\,$-$\,cond.-only chunks", "goldpad8": r"gold\,+\,distractors", "top3": "top-3",
         "top8": "top-8", "rr8to3": "rerank-3", "nli": "NLI filter", "crs": "ConflictRAG-style",
         "select": "listwise selection", "adj": "adjacent", "page": "page", "qc0": "completion (untrained)",
         "qc": r"completion (pre-reg.\ $\tau$)", "qcclean": "completion", "sentwin": "sentence window",
         "parentchild": "parent-child"}


def table_rows(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\texttt\{(.+?)\}(?: \(ours\))?(?:\$\^\\d?dagger\$)?((?:, C\$\^\\dagger\$ only)?) & (.*)\\\\", line)
        if m:
            rows[(m.group(1), bool(m.group(2)))] = [c.strip() for c in m.group(3).split("&")]
    return rows


def official(preds, ids):
    """Mean F1 with conditions over ids, per question by the official compute_metrics."""
    return 100 * sum(ev.compute_metrics(preds.get(q, []), refs[q])[3] for q in ids) / len(ids)


def cells(qset, model):
    for p in sorted((ROOT / "study" / "runs" / qset).glob(f"*__{model}.jsonl")):
        recs = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["qid"]] = [[a, list(c)] for a, c in r["answers"]]
        yield p.stem.split("__")[0], recs


def check(table, qset, models, width):
    rows = table_rows(table)
    bad = n = 0
    for mi, model in enumerate(models):
        for system, preds in cells(qset, model):
            if system not in LABEL or (LABEL[system], False) not in rows:
                continue
            cond = [q for q in preds if any(a[1] for a in refs[q])]
            unc = [q for q in preds if refs[q] and not any(a[1] for a in refs[q])]
            got = rows[(LABEL[system], False)][mi * width: mi * width + width]
            for name, ids, cell in (("C", cond, got[0]), ("U", unc, got[-1])):
                if cell == "--" or not ids:
                    continue
                v = f"{official(preds, ids):.1f}"
                n += 1
                if v != cell:
                    bad += 1
                    print(f"MISMATCH {table} {model} {system} {name}: table {cell}, official {v} (n={len(ids)})")
    print(f"{Path(table).name}: {n} values rescored, {bad} mismatches")
    return bad


def read_preds(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["qid"]] = [[a, list(c)] for a, c in r["answers"]]
    return out


#: Table 5's rows: (prompt group, generator label) -> the cell file of each demonstration set, set 1 first
DEMO_FILES = {}
for _m, _label in (("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B")):
    DEMO_FILES[("Frozen prompt", _label)] = [f"eval/gold__{_m}"] + [f"hosted/gold_demo{s}__{_m}" for s in (1, 2, 3, 4)]
    DEMO_FILES[("Direct condition extraction", _label)] = ([f"hosted/gold_pextract__{_m}"]
                                                           + [f"hosted/gold_pextract_demo{s}__{_m}" for s in (1, 2, 3, 4)])
DEMO_FILES[("Frozen prompt", r"Gemma-4-31B$^{\ast}$")] = (["provider_check/gold_google__gemma31b"]
                                                          + [f"provider_check/gold_demo{s}_google__gemma31b" for s in (1, 2, 3, 4)])
DEMO_FILES[("Frozen prompt", r"Nemotron-3-Ultra$^{\dagger}$")] = ["hosted/gold__nemotron"] + [f"hosted/gold_demo{s}__nemotron"
                                                                                for s in (1, 2, 3, 4)]


def check_demos(table):
    """Table 5: the mean and SD over demonstration sets of F1 with conditions on conditional and unconditional
    questions, rescored per set with the official scorer on the hosted subsample's answerable questions."""
    import statistics

    pop = set(read_preds(ROOT / "study" / "runs" / "hosted" / "gold_demo1__qwen7b.jsonl"))
    cond = sorted(q for q in pop if any(a[1] for a in refs[q]))
    unc = sorted(q for q in pop if refs[q] and not any(a[1] for a in refs[q]))
    group, bad, n = None, 0, 0
    for line in Path(table).read_text(encoding="utf-8").splitlines():
        if m := re.match(r"\\multicolumn\{\d+\}\{l\}\{\\textit\{(.+?)\}\}", line):
            group = m.group(1)
            continue
        m = re.match(r"\\quad (.+?) & (.*)\\\\", line)
        if not m:
            continue
        if (group, m.group(1)) not in DEMO_FILES:  # a row the check cannot rescore is itself a failure
            bad += 1
            print(f"MISMATCH {group} / {m.group(1)}: no cell files known for this row")
            continue
        got = [c.strip() for c in m.group(2).split("&")]
        if got[0] == "--":
            continue
        sets = []
        for f in DEMO_FILES[(group, m.group(1))]:
            p = ROOT / "study" / "runs" / f"{f}.jsonl"
            if p.exists() and pop <= set(preds := read_preds(p)):
                sets.append(preds)
        if str(len(sets)) != got[0]:
            bad += 1
            print(f"MISMATCH {group} / {m.group(1)}: table has {got[0]} sets, {len(sets)} complete cell files")
            continue
        for name, ids, cell in (("F1c C", cond, got[3]), ("F1c U", unc, got[4])):
            vals = [official(s, ids) for s in sets]
            v = f"{statistics.fmean(vals):.1f}\\,$\\pm$\\,{statistics.stdev(vals):.1f}"
            n += 1
            if v != cell:
                bad += 1
                print(f"MISMATCH {group} / {m.group(1)} {name}: table {cell}, official {v}")
    print(f"{Path(table).name}: {n} values rescored, {bad} mismatches")
    return bad


bad = check(ROOT / "paper/tables/endtoend.tex", "eval", ("qwen7b", "llama8b"), 3)
bad += check(ROOT / "paper/tables/hosted.tex", "hosted", ("oss20b", "gemma31b", "nemotron"), 3)
bad += check_demos(ROOT / "paper/tables/demos.tex")
sys.exit(1 if bad else 0)
