import re
from pathlib import Path

import pytest

from vauterin_repro import document
from vauterin_repro.registry.claims import load_register

REGISTER = load_register()


def test_cited_keys_keep_order_and_skip_comments():
    texts = [r"a \cite{b2,a1} % \cite{hidden}", r"100\,\% \cite[p.~3]{c3} \cite{a1}"]
    assert document.cited_keys(texts) == ["b2", "a1", "c3"]


def test_bibliography_lists_each_source_with_its_link():
    text = document.bibliography(["berman1975"], REGISTER)
    assert text.count(r"\bibitem") == 1
    assert "https://doi.org/10.1103/RevModPhys.47.713" in text
    with pytest.raises(ValueError, match="nobody2000"):
        document.bibliography(["nobody2000"], REGISTER)


def test_references_follow_the_order_of_reading(tmp_path):
    (tmp_path / "chapters").mkdir()
    (tmp_path / "main.tex").write_text(
        "\\cite{vauterin2025}\n\\input{chapters/b}\n\\input{chapters/a}\n"
        "\\input{generated/issues}\n% \\input{chapters/unused}\n"
    )
    (tmp_path / "chapters" / "a.tex").write_text(r"\cite{chen2016} \cite{berman1975}")
    (tmp_path / "chapters" / "b.tex").write_text(r"\cite{raissi2019}")
    (tmp_path / "chapters" / "unused.tex").write_text(r"\cite{wang2021}")
    for _ in range(2):  # the second run must not read its own list
        written = document.write_static(tmp_path)
        keys = re.findall(r"\\bibitem\{([^}]*)\}", written[-1].read_text())
        assert keys[:4] == ["vauterin2025", "raissi2019", "chen2016", "berman1975"]
        assert "kawano2020" in keys  # cited in a generated part
        assert "wang2021" not in keys
    assert {p.name for p in written} == {
        "issues.tex",
        "assumptions.tex",
        "protocol.tex",
        "references.tex",
    }


FOLDER = Path(__file__).parents[2] / "docs/comparison"


def test_every_chapter_is_in_the_document_and_every_exercise_has_an_answer():
    main = (FOLDER / "main.tex").read_text(encoding="utf-8")
    for path in FOLDER.glob("chapters/*.tex"):
        assert f"\\input{{chapters/{path.stem}}}" in main, path.name
    text = document.expand(FOLDER)
    asked = re.findall(r"\\begin\{exercise\}\{(?:Check|Apply|What if)\}\{([^}]*)\}", text)
    answered = re.findall(r"\\begin\{answer\}\{([^}]*)\}", text)
    assert asked and asked == answered  # same exercises, same order
    assert text.count(r"\begin{exercise}") == len(asked)
