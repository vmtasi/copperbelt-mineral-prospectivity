"""Build the Natural Resources Research upload package from paper_1/manuscript.

Run after compiling main.tex (latexmk -pdf). Produces, in
work/nrr_submission_<date>/:

    flat_source/                     manuscript.tex, manuscript.bbl, references.bib,
                                     sn-jnl.cls, sn-apacite.bst, Fig1.pdf ... Fig7.pdf
    Tasi_NRR_latex_source.zip        the same files, no sub-folders (Editorial Manager)
    Tasi_NRR_manuscript.pdf          the compiled manuscript, for checking

Editorial Manager needs a flat folder and a main file called "manuscript"; the
journal asks for figure files named Fig1, Fig2, ... in order of appearance. Its
LaTeX route offers no item type for supplementary material, so main.tex appends
Online Resource 1 after the references; every \\input (the supplement text and its
generated tables) is written into manuscript.tex here. The flat source is
test-compiled in a scratch copy (pdflatex, bibtex, pdflatex x2) so that a missing
file or a broken path shows up here rather than in Editorial Manager.
"""
import datetime as dt
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "paper_1" / "manuscript"
OUT = ROOT / "work" / f"nrr_submission_{dt.date.today().isoformat()}"
FLAT = OUT / "flat_source"

PREPRINT_SWITCH = re.compile(
    r"\\ifdefined\\preprintmode\s*\n\\documentclass\[[^\]]*\]\{sn-jnl\}\s*\n\\else\s*\n"
    r"(\\documentclass\[[^\]]*\]\{sn-jnl\})\s*\n\\fi\s*\n"
)
INPUT = re.compile(r"\\input\{([^}]+)\}")


def inline_inputs(tex: str) -> str:
    """Replace each \\input{file} with the file's text, recursively."""
    def read(match: re.Match) -> str:
        text = (SRC / match.group(1)).read_text(encoding="utf-8")
        return inline_inputs(text.rstrip("\r\n"))
    return INPUT.sub(read, tex)


def flatten() -> int:
    tex = (SRC / "main.tex").read_text(encoding="utf-8")
    # Keep only the journal class line, so the upload has a plain \documentclass.
    tex, n = PREPRINT_SWITCH.subn(lambda m: m.group(1) + "\n", tex)
    assert n == 1, "documentclass switch not found"
    tex = inline_inputs(tex)
    assert not INPUT.search(tex), "an \\input is left"
    figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    assert len(figures) == len(set(figures)), "a figure is included twice"
    for number, path in enumerate(figures, start=1):
        name = f"Fig{number}{Path(path).suffix}"
        shutil.copy2(SRC / path, FLAT / name)
        tex = tex.replace("{" + path + "}", "{" + name + "}")
        print(f"  {name}  <-  {path}")
    (FLAT / "manuscript.tex").write_text(tex, encoding="utf-8", newline="\n")
    shutil.copy2(SRC / "main.bbl", FLAT / "manuscript.bbl")
    for name in ("references.bib", "sn-jnl.cls", "sn-apacite.bst"):
        shutil.copy2(SRC / name, FLAT / name)
    assert all(p.parent == FLAT and p.is_file() for p in FLAT.iterdir()), "sub-folder found"
    return len(figures)


def test_compile() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for p in FLAT.iterdir():
            shutil.copy2(p, work / p.name)
        (work / "manuscript.bbl").unlink()  # prove the .bib and .bst regenerate it
        steps = [["pdflatex", "-interaction=nonstopmode", "manuscript.tex"],
                 ["bibtex", "manuscript"],
                 ["pdflatex", "-interaction=nonstopmode", "manuscript.tex"],
                 ["pdflatex", "-interaction=nonstopmode", "manuscript.tex"]]
        for cmd in steps:
            subprocess.run(cmd, cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log = (work / "manuscript.log").read_text(encoding="latin-1")
        problems = [line for line in log.splitlines()
                    if line.startswith("!") or "undefined" in line.lower()]
        if problems:
            sys.exit("flat source does not compile cleanly:\n" + "\n".join(problems[:10]))
        regenerated = (work / "manuscript.bbl").read_text(encoding="utf-8")
        if regenerated != (FLAT / "manuscript.bbl").read_text(encoding="utf-8"):
            sys.exit("the regenerated .bbl differs from the shipped one")
        pages = int(re.search(r"Output written on manuscript\.pdf \((\d+) pages", log).group(1))
        return pages


def main() -> None:
    if FLAT.exists():
        shutil.rmtree(FLAT)
    FLAT.mkdir(parents=True)
    print("Figures:")
    n_fig = flatten()
    pages = test_compile()
    zip_path = OUT / "Tasi_NRR_latex_source.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as bundle:
        for p in sorted(FLAT.iterdir()):
            bundle.write(p, p.name)
    shutil.copy2(SRC / "main.pdf", OUT / "Tasi_NRR_manuscript.pdf")
    print(f"\nFlat source compiles on its own: {pages} pages, {n_fig} figures, .bbl reproduced.")
    print(f"Package: {OUT}")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
