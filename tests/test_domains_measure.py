"""The other-collection stage measurements on a synthetic collection."""

from study import cqa
from study.domains import Collection, DQuestion
from study.domains import measure


def _col() -> Collection:
    long = " ".join(["word"] * 100)
    d0 = cqa.Doc(0, "u0", "Doc zero", (f"<p>The answer is yes. {long}</p>", f"<p>{long}</p>",
                                       f"<p>Only if you are over 18. {long}</p>"))
    d1 = cqa.Doc(1, "u1", "Doc one", ("<p>Short answer here.</p>", "<li>unless it rains</li>"))
    qs = (DQuestion("q1", "is it yes", answer=((0, 0),), conditions=((0, 2),)),   # apart: separated
          DQuestion("q2", "short", answer=((1, 0),), conditions=((1, 1),)),       # one chunk
          DQuestion("q3", "plain", answer=((1, 0),)))
    return Collection("synthetic", "test", (d0, d1), qs)


def test_chunking_counts(monkeypatch):
    monkeypatch.setattr(measure, "load", lambda name: _col())
    measure._chunks.cache_clear()
    out = measure.chunking("synthetic")
    fixed = out["fixed"]
    assert fixed["conditional"]["n"] == 2
    assert fixed["conditional"]["separated"] == 0.5          # q1 separated, q2 not
    assert fixed["conditional"]["condition_only"] == 0.5     # q1's condition chunk has no answer
    assert fixed["unconditional"]["separated"] == 0.0
    measure._chunks.cache_clear()


def test_check_rejects_bad_element():
    col = _col()
    bad = Collection("bad", "test", col.docs, (DQuestion("x", "q", answer=((0, 9),)),))
    try:
        bad.check()
    except ValueError:
        return
    raise AssertionError("an element outside the document must be rejected")


def test_condition_only_excludes_shared_elements():
    q = DQuestion("q", "x", answer=((0, 1),), conditions=((0, 1), (0, 2)))
    assert q.condition_only == ((0, 2),)
    assert q.kind == "conditional"
