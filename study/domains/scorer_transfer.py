"""Transfer of the qualifier scorer to independently annotated data (journal revision, R1.8; exploratory).

The scorer trained on ConditionalQA's condition annotation (the model trained on all five
evaluation folds, which never saw these data) scores every pair of ``study.domains.transfer``:
the first segment is the query and the anchor, the second the candidate, exactly as in training.
Where a dataset does not say which passage is the rule (CONFLICTS), each pair is scored in both
directions and the higher score kept, as in the earlier check (``study.ood``).

Reported per dataset and per group: AUC of qualifier positives against negatives with a
Hanley-McNeil 95% interval, and the mean score of each of the dataset's own categories. For
reference, the untrained reranker the study uses (BAAI/bge-reranker-base) scores the same pairs
with the anchor as the query.

    python -m study.domains.scorer_transfer            # scores every dataset (cached), then the summary
"""

from __future__ import annotations

import argparse
import json
import statistics as st

from study.domains import transfer
from study.qualifier import MAX_LEN, MODELS
from study.retrieve import ARTIFACTS

DATASETS = ("dnli", "sharc", "microtext", "conflicts")
BOTH_WAYS = {"conflicts"}
SCORES = ARTIFACTS / "domains" / "transfer_scores.json"


def _first(p: transfer.TPair, anchor: str) -> str:
    return f"{p.query}\n\n{anchor}".strip() if p.query else anchor


def score(dataset: str, have: dict) -> dict:
    import torch
    from sentence_transformers import CrossEncoder
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from study.operators import RERANKER

    rec = have.setdefault(dataset, {"trained": {}, "reranker": {}})
    todo = [p for p in transfer.pairs(dataset) if p.id not in rec["trained"]]
    if not todo:
        return rec
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = MODELS / "tuning"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).to(device).eval()
    rr = CrossEncoder(RERANKER, device=device, max_length=512)
    for start in range(0, len(todo), 32):
        batch = todo[start:start + 32]
        dirs = [[(_first(p, p.anchor), p.candidate)] + ([(_first(p, p.candidate), p.anchor)] if dataset in BOTH_WAYS else [])
                for p in batch]
        flat = [x for d in dirs for x in d]
        enc = tok([a for a, _ in flat], [b for _, b in flat], truncation="only_first", max_length=MAX_LEN,
                  padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].tolist()
        base = rr.predict(flat, batch_size=32, show_progress_bar=False).tolist()
        k = 0
        for p, d in zip(batch, dirs):
            rec["trained"][p.id] = round(max(probs[k:k + len(d)]), 5)
            rec["reranker"][p.id] = round(max(base[k:k + len(d)]), 4)
            k += len(d)
        if (start // 32) % 50 == 0:
            SCORES.parent.mkdir(parents=True, exist_ok=True)
            SCORES.write_text(json.dumps(have), encoding="utf-8")
            print(f"  {dataset}: {len(rec['trained'])}/{len(todo) + len(rec['trained']) - len(batch)}", flush=True)
    SCORES.write_text(json.dumps(have), encoding="utf-8")
    return rec


def _auc(pos: list[float], neg: list[float]) -> float:
    import bisect

    neg = sorted(neg)
    wins = sum(bisect.bisect_left(neg, x) + 0.5 * (bisect.bisect_right(neg, x) - bisect.bisect_left(neg, x))
               for x in pos)
    return wins / (len(pos) * len(neg)) if pos and neg else float("nan")


def _hanley_mcneil(a: float, n_pos: int, n_neg: int) -> tuple[float, float]:
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = ((a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / (n_pos * n_neg)) ** 0.5
    return max(0.0, a - 1.96 * se), min(1.0, a + 1.96 * se)


def _block(ps, scores) -> dict:
    pos = [scores[p.id] for p in ps if p.label]
    neg = [scores[p.id] for p in ps if not p.label]
    a = _auc(pos, neg)
    lo, hi = _hanley_mcneil(a, len(pos), len(neg)) if pos and neg else (float("nan"), float("nan"))
    return {"auc": a, "low": lo, "high": hi, "n_pos": len(pos), "n_neg": len(neg)}


def summary() -> dict:
    have = json.loads(SCORES.read_text(encoding="utf-8")) if SCORES.exists() else {}
    out: dict = {}
    for ds in DATASETS:
        rec = score(ds, have)
        ps = transfer.pairs(ds)
        row: dict = {"agreement": transfer.AGREEMENT.get(ds, ""), "n": len(ps)}
        for name in ("trained", "reranker"):
            s = rec[name]
            row[name] = _block(ps, s)
            row[name]["groups"] = {g: _block([p for p in ps if p.group == g], s)
                                   for g in sorted({p.group for p in ps})}
            row[name]["categories"] = {c: st.fmean(s[p.id] for p in ps if p.category == c)
                                       for c in sorted({p.category for p in ps})}
        out[ds] = row
    aucs = [out[d]["trained"]["auc"] for d in DATASETS]
    out["trained_auc_min"], out["trained_auc_max"] = min(aucs), max(aucs)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    res = summary()
    path = ARTIFACTS / "domains" / "transfer_summary.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({d: {k: res[d][k] for k in ("n", "trained", "reranker")} for d in DATASETS}, indent=1,
                     default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
