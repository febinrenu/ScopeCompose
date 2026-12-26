"""Build the highlighted copy the journal asks for: every sentence revised since the submitted version
(git tag ``submitted-v2``, the first resubmission) is set on a yellow background.

    python paper/make_highlight.py          # writes paper/highlighted/ and compiles main_highlighted.pdf

The comparison is by sentence: a sentence of the revised text that does not occur, after whitespace is
normalised, in the submitted text is highlighted whole. Captions of figures and tables are compared the same
way. Headings, equations and table bodies are not highlighted; a new or rebuilt table is marked by its
highlighted caption. Table numbers are ignored in the comparison, so a sentence or caption whose only change
is a renumbered table is not marked. The clean sources stay canonical, so the highlighting cannot drift
from the text.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
OUT = PAPER / "highlighted"
BASE_TAG = "submitted-v2"
SECTIONS = ["abstract", "introduction", "related", "method", "results", "conclusion", "statements"]
TABLES = ["systems", "prompts", "demos", "endtoend", "confirm", "decomposition", "hosted", "ramdocs", "agreement", "confirmed"]

#: environments whose body is never highlighted (only a caption line inside them is)
BLOCKS = ("table", "figure", "equation", "tabular", "thebibliography")


def base_text(rel: str) -> str:
    r = subprocess.run(["git", "show", f"{BASE_TAG}:paper/{rel}"], cwd=REPO, capture_output=True, text=True,
                       encoding="utf-8")
    return r.stdout if r.returncode == 0 else ""


def norm(s: str) -> str:
    """Whitespace normalised, and table numbers blanked (renumbering alone is not a revision)."""
    return re.sub(r"(Tables?[~ ])\d+", r"\1#", re.sub(r"\s+", " ", s)).strip()


_SPLIT = re.compile(r"(?<=[.?!:;])(?<!al\.)(?<!e\.g\.)(?<!i\.e\.)(?<!\\ )\s+(?=[A-Z(\\])")


def split(par: str) -> list[str]:
    """Sentences of a paragraph, split only outside brace groups (a \\pending{...} block stays whole)."""
    depth, d_at = 0, []
    for i, ch in enumerate(par):
        if ch == "{" and (i == 0 or par[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or par[i - 1] != "\\"):
            depth -= 1
        d_at.append(depth)
    out, start = [], 0
    for m in _SPLIT.finditer(par):
        if d_at[m.start()] == 0:
            out.append(par[start:m.start()])
            start = m.end()
    out.append(par[start:])
    return out


def sentences(par: str) -> list[str]:
    return [s for s in split(par) if s.strip()]


def base_sentences(texts: list[str]) -> set[str]:
    out: set[str] = set()
    for t in texts:
        t = re.sub(r"(?<!\\)%.*", "", t)
        for par in re.split(r"\n\s*\n", t):
            out.update(norm(s) for s in sentences(par))
    return out


def _highlightable(s: str) -> bool:
    return bool(re.search(r"[A-Za-z]{3}", s)) and not s.lstrip().startswith(("\\section", "\\subsection", "\\label",
                                                                              "\\begin", "\\end", "\\input", "\\item ["))


def mark(sentence: str) -> str:
    """Wrap a sentence in \\hl, keeping leading commands such as \\item or \\textbf{...} titles inside."""
    lead = re.match(r"\s*(\\item\s*)?", sentence).group(0)
    body = sentence[len(lead):]
    trail = sentence[len(sentence.rstrip()):]
    # soul cannot typeset \url inside \hl: the URL is left unhighlighted and the text around it highlighted
    parts = re.split(r"(\\url\{[^}]*\})", body.rstrip())
    if len(parts) > 1 and all(_balanced(p) for p in parts):
        return lead + "".join(p if p.startswith("\\url{") or not p.strip() else f"\\hl{{{p}}}" for p in parts) + trail
    return f"{lead}\\hl{{{body.rstrip()}}}" + trail


def _balanced(s: str) -> bool:
    depth = 0
    for i, ch in enumerate(s):
        if ch in "{}" and (i == 0 or s[i - 1] != "\\"):
            depth += 1 if ch == "{" else -1
            if depth < 0:
                return False
    return depth == 0


_HEAD_LINE = re.compile(r"\s*\\(section|subsection|label|noindent|vspace)")


def highlight_par(par: str, base: set[str]) -> str:
    # a heading or label on the paragraph's first lines is kept as it is; the text after it is prose
    lines = par.split("\n")
    k = 0
    while k < len(lines) - 1 and _HEAD_LINE.match(lines[k]):
        k += 1
    if k:
        return "\n".join(lines[:k]) + "\n" + highlight_par("\n".join(lines[k:]), base)
    if not _highlightable(par):
        return par
    out = []
    for s in split(par):
        out.append(mark(s) if s.strip() and _highlightable(s) and norm(s) not in base else s)
    # re-join with the whitespace the split removed
    pieces, rest, k = [], par, 0
    for s in split(par):
        i = rest.index(s)
        pieces.append(rest[:i])
        pieces.append(out[k])
        rest = rest[i + len(s):]
        k += 1
    return "".join(pieces) + rest


def highlight(tex: str, base: set[str]) -> str:
    """Highlight changed sentences outside block environments, and changed captions inside them."""
    tex = re.sub(r"(?m)^[ \t]*%.*\n", "", tex)          # full-line comments are dropped, never highlighted
    out, depth = [], 0
    for par in re.split(r"(\n\s*\n)", tex):
        if re.fullmatch(r"\n\s*\n", par):
            out.append(par)
            continue
        lines = par.split("\n")
        new_lines = []
        for line in lines:
            opens = len(re.findall(r"\\begin\{(%s)\}" % "|".join(BLOCKS), line))
            closes = len(re.findall(r"\\end\{(%s)\}" % "|".join(BLOCKS), line))
            if not depth and re.fullmatch(r"\s*\\(begin|end)\{(enumerate|itemize)\}(\[[^\]]*\])?\s*", line):
                new_lines.append(line)        # list delimiters are structure, never inside a highlight
            elif depth or opens:
                m = re.match(r"(\s*\\textbf\{(?:Table|Figure) [0-9]+\.\}\s*)(.*?)(\\\\\\vspace\{[^}]*\}|\\\\|\s*$)(.*)", line)
                if m and norm(m.group(2)) and norm(line) not in base and norm(m.group(2)) not in base:
                    line = m.group(1) + "\\hl{" + m.group(2).rstrip() + "}" + m.group(3) + m.group(4)
                new_lines.append(line)
            else:
                new_lines.append(None)        # placeholder: prose, handled as a paragraph below
            depth += opens - closes
        if all(l is None for l in new_lines):
            out.append(highlight_par(par, base))
        else:
            # mixed paragraph: highlight the prose runs between block lines
            buf, res = [], []
            for orig, nl in zip(lines, new_lines):
                if nl is None:
                    buf.append(orig)
                else:
                    if buf:
                        res.append(highlight_par("\n".join(buf), base))
                        buf = []
                    res.append(nl)
            if buf:
                res.append(highlight_par("\n".join(buf), base))
            out.append("\n".join(res))
    return "".join(out)


def number_values() -> dict[str, str]:
    """The generated number macros and their values (paper/numbers.tex)."""
    tex = (PAPER / "numbers.tex").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{", tex):
        depth, i = 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(tex[i], 0)
            i += 1
        out[m.group(1)] = tex[m.end():i - 1]
    return out


def expand_numbers(tex: str, values: dict[str, str]) -> str:
    """Replace number macros by their values, so that soul highlights them with the text around them.
    The comparison with the submitted text is made before this, on the macro names."""
    def sub(m):
        v = values.get(m.group(1))
        return m.group(0) if v is None else v.replace("{,}", ",")
    return re.sub(r"\\([A-Za-z]+)(?:\{\})?(?![A-Za-z])", sub, tex)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    (OUT / "sections").mkdir(exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)
    base = base_sentences([base_text(f"sections/{s}.tex") for s in SECTIONS]
                          + [base_text(f"tables/{t}.tex") for t in TABLES])
    values = number_values()
    for s in SECTIONS:
        tex = (PAPER / "sections" / f"{s}.tex").read_text(encoding="utf-8")
        tex = re.sub(r"\\input\{tables/", r"\\input{highlighted/tables/", tex)
        (OUT / "sections" / f"{s}.tex").write_text(expand_numbers(highlight(tex, base), values), encoding="utf-8")
    for t in TABLES:
        tex = (PAPER / "tables" / f"{t}.tex").read_text(encoding="utf-8")
        (OUT / "tables" / f"{t}.tex").write_text(expand_numbers(highlight(tex, base), values), encoding="utf-8")
    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    macros = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (PAPER / "numbers.tex").read_text(encoding="utf-8"))
    pre = ["% Highlighting of revised text (journal decision, TCSST-26-797)", r"\usepackage{soul}",
           r"\sethlcolor{yellow}", r"\input{numbers}"]
    pre += [rf"\soulregister{{\{m}}}{{0}}" for m in macros]
    pre += [rf"\soulregister{{\{c}}}{{1}}" for c in ("texttt", "emph", "textbf", "url", "label", "pending")]
    pre += [r"\soulregister{\cite}{7}", r"\soulregister{\ref}{7}"]
    pre += [r"\soulregister{\%}{0}", r"\soulregister{\ldots}{0}", r"\soulregister{\dots}{0}"]
    main_tex = main_tex.replace(r"\input{numbers}", "\n".join(pre), 1)
    # the title, if it changed since the submitted version
    old_title = re.search(r"\\selectfont\\textbf\s*\{([^{}]+)\}", base_text("main.tex"))
    new_title = re.search(r"(\\selectfont\\textbf\s*\{)([^{}]+)(\})", main_tex)
    if new_title and (old_title is None or norm(old_title.group(1)) != norm(new_title.group(2))):
        main_tex = (main_tex[:new_title.start()] + new_title.group(1) + r"\hl{" + new_title.group(2) + "}"
                    + new_title.group(3) + main_tex[new_title.end():])
    main_tex = re.sub(r"\\input\{sections/(%s)\}" % "|".join(SECTIONS), r"\\input{highlighted/sections/\1}", main_tex)
    (PAPER / "main_highlighted.tex").write_text(main_tex, encoding="utf-8")
    n = sum(t.count(r"\hl{") for t in (p.read_text(encoding="utf-8") for p in OUT.rglob("*.tex")))
    print(f"{n} highlighted sentences and captions")
    if "--no-compile" not in sys.argv:
        import os
        import shutil

        tectonic = shutil.which("tectonic") or str(Path(os.environ.get("LOCALAPPDATA", "")) / "tectonic" / "tectonic.exe")
        r = subprocess.run([tectonic, "-X", "compile", "main_highlighted.tex"], cwd=PAPER, capture_output=True, text=True)
        print(r.stderr[-3000:] if r.returncode else "compiled main_highlighted.pdf")
        return r.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
