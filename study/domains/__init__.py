"""Other collections for the model-free stage measurements (journal revision, R1.2; exploratory).

Each collection is loaded into the study's own structures so that the same chunker, retriever and
evidence-reducing operators run on it unchanged:

* documents are ``cqa.Doc`` objects whose elements are the units the collection's human labels refer
  to (a statute subsection, a criterion line, a span of a web page), tagged like ConditionalQA's
  (``<h2>..</h2>``, ``<li>..</li>``, ``<p>..</p>``) where the source gives that structure;
* questions are ``DQuestion`` objects that name, by (document index, element index), the elements
  that state the answer and the elements that state a condition on it.

The mapping from each collection's labels to "answer" and "condition" elements is a fixed rule over
its existing human annotation, written in the collection's module; nothing is annotated anew and no
language model is used.

Modules: ``housingqa`` (U.S. housing statutes), ``trials`` (clinical-trial eligibility), ``doc2dial``
(U.S. government service pages). Measurements: ``study.domains.measure``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import settings

DATA_ROOT = settings.REPO_ROOT / "data" / "external"

ElementId = tuple[int, int]          # (document index, element index)


@dataclass(frozen=True)
class DQuestion:
    id: str
    query: str                       # what a retriever is given (question, with scenario if any)
    answer: tuple[ElementId, ...]    # elements that state the answer
    conditions: tuple[ElementId, ...] = ()   # elements that state a condition on it
    scenario: str = ""
    scope: tuple[int, ...] = ()      # documents a retriever searches; () means the whole collection
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def kind(self) -> str:
        return "conditional" if self.conditions else "unconditional"

    @property
    def condition_only(self) -> tuple[ElementId, ...]:
        """Condition elements that are not also answer elements."""
        a = set(self.answer)
        return tuple(e for e in self.conditions if e not in a)


@dataclass(frozen=True)
class Collection:
    name: str
    domain: str
    docs: tuple                      # tuple[cqa.Doc, ...], indexed by Doc.index == position
    questions: tuple[DQuestion, ...]
    notes: dict = field(default_factory=dict, compare=False, hash=False)

    def check(self) -> dict:
        """Structural checks every loader must pass; returns counts for the record."""
        for i, d in enumerate(self.docs):
            if d.index != i:
                raise ValueError(f"{self.name}: document {i} has index {d.index}")
        n_el = {d.index: len(d.elements) for d in self.docs}
        ids = set()
        for q in self.questions:
            if q.id in ids:
                raise ValueError(f"{self.name}: duplicate question id {q.id}")
            ids.add(q.id)
            if not q.answer:
                raise ValueError(f"{self.name}: {q.id} has no answer element")
            for d, i in (*q.answer, *q.conditions):
                if d not in n_el or not 0 <= i < n_el[d]:
                    raise ValueError(f"{self.name}: {q.id} names element ({d}, {i}) that does not exist")
            for d in q.scope:
                if d not in n_el:
                    raise ValueError(f"{self.name}: {q.id} scope names document {d} that does not exist")
        kinds = [q.kind for q in self.questions]
        return {"docs": len(self.docs), "elements": sum(n_el.values()), "questions": len(self.questions),
                "conditional": kinds.count("conditional"), "unconditional": kinds.count("unconditional"),
                "with_condition_only": sum(bool(q.condition_only) for q in self.questions)}
