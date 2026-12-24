"""Paths named in the configuration and in the guides must exist."""

import re
import subprocess
from pathlib import Path

import pytest

from vauterin_repro.config.data import DataPaths

ROOT = Path(__file__).parents[2]
GUIDES = ("README.md", "docs/DECISIONS.md", "docs/explanation.md")
# folders whose content is generated or kept locally: not present in a fresh clone
LOCAL = ("data/", "results/", "logs/", "docs/", ".venv")
PREFIXES = ("src/", "tests/", "figures/", "reference/", ".github/", "docs/notes/scripts/")


def test_paper_pdf_is_in_docs():
    path = DataPaths().paper_pdf
    assert path.parts[0] == "docs"
    if (ROOT / "docs/sources").is_dir():  # a working copy with the local files
        assert (ROOT / path).is_file()


@pytest.mark.parametrize("guide", GUIDES)
def test_paths_in_guides_exist(guide):
    text = (ROOT / guide).read_text(encoding="utf-8")
    named = {m for m in re.findall(r"`([\w./-]+)`", text) if m.startswith(PREFIXES)}
    named = {m for m in named if m.endswith("/") or Path(m).suffix}  # not name patterns
    links = {m for m in re.findall(r"\]\(([^)#:]+)\)", text) if not m.startswith(LOCAL)}
    # module paths are given relative to the package
    roots = (ROOT, ROOT / "src/vauterin_repro", (ROOT / guide).parent)
    missing = sorted(p for p in named | links if not any((r / p).exists() for r in roots))
    assert missing == []


@pytest.mark.parametrize("guide", GUIDES)
def test_guides_do_not_point_outside_the_repository(guide):
    text = (ROOT / guide).read_text(encoding="utf-8")
    assert re.findall(r"`\.\./[^`]*`", text) == []


def test_only_text_sources_of_the_document_are_tracked():
    def ignored(path: str) -> bool:
        run = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT, check=False)
        return run.returncode == 0

    assert not ignored("docs/comparison/main.tex")
    assert not ignored("docs/comparison/chapters/any.tex")
    assert not ignored("docs/comparison/style/reportstyle.sty")
    assert not ignored("docs/DECISIONS.md")
    assert not ignored("docs/notes/figures/any.png")
    for path in ("docs/comparison/main.pdf", "docs/comparison/main.aux", "docs/letter.tex",
                 "docs/notes/note.tex", "docs/notes/letters/letter.pdf", "docs/sources/x/x.pdf"):  # fmt: skip
        assert ignored(path), path
