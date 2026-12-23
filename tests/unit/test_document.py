import re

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


def test_every_citation_gets_an_entry(tmp_path):
    (tmp_path / "sections").mkdir()
    (tmp_path / "main.tex").write_text(r"\cite{vauterin2025}")
    (tmp_path / "sections" / "a.tex").write_text(r"\cite{chen2016} \cite{berman1975}")
    written = document.write_static(tmp_path)
    refs = written[-1].read_text()
    keys = re.findall(r"\\bibitem\{([^}]*)\}", refs)
    assert set(keys) >= {"vauterin2025", "chen2016", "berman1975"}
    assert {p.name for p in written} == {"issues.tex", "assumptions.tex", "references.tex"}
