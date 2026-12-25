"""Render the response to reviewers from its template, with every number taken from numbers.tex.

The template (paper/response_template.md) writes a number as ``{{macroName}}``, the same macro the
manuscript uses, so the letter cannot disagree with the paper. Rendering fails on a macro that is
missing or still unfilled (``??``) unless ``--allow-pending`` is given, which marks it [pending].
``{{include:NAME}}`` inserts a Markdown table the report wrote to ``paper/tables/NAME.md``.

    python paper/make_response.py                 # paper/response_TCSST-26-797.md and the .docx
    python paper/make_response.py --allow-pending
    python paper/make_response.py --round 2       # the second round's letter (response_template_r2.md)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "response_template.md"
OUT_MD = HERE / "response_TCSST-26-797.md"
OUT_DOCX = HERE / "submission" / "Response_to_Reviewers_TCSST-26-797.docx"
#: round -> (template, rendered Markdown, Word letter)
ROUNDS = {1: (TEMPLATE, OUT_MD, OUT_DOCX),
          2: (HERE / "response_template_r2.md", HERE / "response_TCSST-26-797_R2.md",
              HERE / "submission" / "Response_to_Reviewers_TCSST-26-797_R2.docx")}


def _balanced(s: str, i: int) -> tuple[str, int]:
    """The brace group opening at s[i]; returns its content and the index after it."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces in numbers.tex")


def macros(path: Path = HERE / "numbers.tex") -> dict[str, str]:
    text, out, i = path.read_text(encoding="utf-8"), {}, 0
    while (m := re.compile(r"\\newcommand\{\\([A-Za-z]+)\}").search(text, i)):
        body, i = _balanced(text, m.end())
        out[m.group(1)] = body
    return out


def plain(tex: str) -> str:
    """A macro value as plain text."""
    s = tex
    s = s.replace("$-$", "\u2212").replace("{,}", ",").replace("\\%", "%").replace("\\,", "\u2009")
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = s.replace("\\kappa", "\u03ba").replace("\\leq", "\u2264").replace("\\geq", "\u2265")
    s = s.replace("\\dagger", "\u2020").replace("\\ddagger", "\u2021")
    s = s.replace("^{\\mathrm{p}}", "\u1d56")
    s = s.replace("$", "")
    s = re.sub(r"\bp=", "p = ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if "\\" in s:
        raise ValueError(f"unhandled LaTeX in {tex!r}")
    return s


def render(allow_pending: bool, template: Path = TEMPLATE) -> tuple[str, list[str]]:
    vals, missing = macros(), []
    unknown = sorted(set(re.findall(r"\{\{([A-Za-z]+)\}\}", template.read_text(encoding="utf-8"))) - set(vals))
    if unknown:                                   # a misspelt name, never a value still to come
        raise SystemExit(f"not macros of numbers.tex: {', '.join(unknown)}")

    def sub(m: re.Match) -> str:
        name = m.group(1)
        raw = vals[name]
        if "??" in raw:
            missing.append(name)
            return "[pending]"
        return plain(raw)

    text = re.sub(r"\{\{([A-Za-z]+)\}\}", sub, template.read_text(encoding="utf-8"))
    # {{include:NAME}}: a Markdown table the report generated (paper/tables/NAME.md), never typed by hand
    text = re.sub(r"\{\{include:([A-Za-z0-9_]+)\}\}",
                  lambda m: (HERE / "tables" / f"{m.group(1)}.md").read_text(encoding="utf-8").strip(), text)
    if missing and not allow_pending:
        raise SystemExit(f"unfilled values: {', '.join(sorted(set(missing)))}")
    return text, missing


# --------------------------------------------------------------------------- #
# Markdown -> Word (the subset the letter uses)
# --------------------------------------------------------------------------- #


def _runs(par, text: str) -> None:
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("*"):
            par.add_run(part[1:-1]).italic = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1])
            r.font.name = "Consolas"
        else:
            par.add_run(part)


def to_docx(md: str, path: Path) -> None:
    from docx import Document
    from docx.shared import Cm, Pt

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(11)
    lines = md.splitlines()
    if lines and lines[0].strip() == "---":                     # YAML title block
        end = lines.index("---", 1)
        title = next((ln.split(":", 1)[1].strip().strip('"') for ln in lines[1:end] if ln.startswith("title:")), "")
        doc.add_heading(title, level=0)
        lines = lines[end + 1:]
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):                                    # a pipe table
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"
            for r, cells in enumerate(rows):
                for c, cell in enumerate(cells):
                    p = t.cell(r, c).paragraphs[0]
                    _runs(p, f"**{cell}**" if r == 0 else cell)
            continue
        if ln.startswith("### "):
            doc.add_heading(ln[4:], level=2)
        elif ln.startswith("## "):
            doc.add_heading(ln[3:], level=1)
        elif ln.startswith("# "):
            doc.add_heading(ln[2:], level=0)
        elif ln.strip() == "---":
            pass
        elif re.match(r"\s*- ", ln):
            _runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*- ", "", ln))
        elif re.match(r"\s*\d+\. ", ln):
            # literal numbers with a hanging indent: Word's "List Number" style continues one
            # numbering across the whole letter, so each response's list would not restart at 1
            num, text = re.match(r"\s*(\d+)\. (.*)", ln).groups()
            par = doc.add_paragraph()
            par.paragraph_format.left_indent, par.paragraph_format.first_line_indent = Cm(0.9), Cm(-0.6)
            par.add_run(f"{num}.\t")
            _runs(par, text)
        elif ln.strip():
            _runs(doc.add_paragraph(), ln.strip())
        i += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-pending", action="store_true")
    ap.add_argument("--round", type=int, default=1, choices=sorted(ROUNDS))
    args = ap.parse_args(argv)
    template, out_md, out_docx = ROUNDS[args.round]
    text, missing = render(args.allow_pending, template)
    out_md.write_text(text, encoding="utf-8", newline="\n")
    to_docx(text, out_docx)
    print(f"wrote {out_md.name} and {out_docx.name}" + (f"; pending: {', '.join(sorted(set(missing)))}" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
