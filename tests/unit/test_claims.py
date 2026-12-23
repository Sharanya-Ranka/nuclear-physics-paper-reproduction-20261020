from pathlib import Path

import pytest

from vauterin_repro.registry.claims import load_register, parse_register

ROOT = Path(__file__).parents[2]

GOOD = """
[source.a2020]
citation = "A. Author, Journal 1, 1 (2020)"
kind = "journal"
doi = "10.1/x"

[[claim]]
id = "ok"
statement = "s"
kind = "physics"
sources = ["a2020"]
status = "verified"
location = "Sec. 1"
checked = "read"

[[claim]]
id = "open"
statement = "s"
kind = "physics"
sources = ["a2020"]
status = "unverified"
"""


def test_committed_register_is_sound():
    register = load_register()
    assert register.claims
    assert register.problems() == []


def test_document_uses_only_verified_claims_and_registered_sources():
    texts = [p.read_text(encoding="utf-8") for p in (ROOT / "docs/comparison").rglob("*.tex")]
    assert texts
    assert load_register().document_problems(texts) == []


def test_good_register_has_no_problems():
    assert parse_register(GOOD).problems() == []


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('doi = "10.1/x"', "", "needs a DOI"),
        (
            'sources = ["a2020"]\nstatus = "verified"',
            'sources = ["b"]\nstatus = "verified"',
            "not registered",
        ),
        ('location = "Sec. 1"', "", "location or check is missing"),
        ('kind = "journal"', 'kind = "manual"\nurl = "u"', "peer-reviewed"),
        ('status = "unverified"', 'status = "maybe"', "unknown status"),
    ],
)
def test_each_rule_is_enforced(old, new, message):
    assert old in GOOD
    assert any(message in p for p in parse_register(GOOD.replace(old, new, 1)).problems())


@pytest.mark.parametrize(
    ("tex", "message"),
    [
        (r"x \claim{open}", "unverified"),
        (r"x \claim{nope}", "unknown claim"),
        (r"x \cite{a2020,zzz}", "unregistered source 'zzz'"),
    ],
)
def test_document_rules_are_enforced(tex, message):
    assert any(message in p for p in parse_register(GOOD).document_problems([tex]))


def test_document_comments_and_macro_definitions_are_ignored():
    tex = "% \\claim{open}\n\\newcommand{\\claim}[1]{\\cite{#1}} \\claim{ok} \\cite[p.~3]{a2020}"
    assert parse_register(GOOD).document_problems([tex]) == []


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        parse_register(GOOD.replace('id = "open"', 'id = "ok"'))
