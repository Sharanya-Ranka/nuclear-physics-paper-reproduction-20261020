import re
from dataclasses import make_dataclass

import pytest

from vauterin_repro.registry import assumptions as reg

REGISTER = reg.load_assumptions()
TEXT = reg.ASSUMPTIONS_FILE.read_text(encoding="utf-8")


def test_every_setting_is_covered_and_up_to_date():
    assert REGISTER.problems() == []


def test_a_new_setting_without_an_entry_is_reported(monkeypatch):
    extra = make_dataclass("Extra", [("new_knob", int, 3)])
    monkeypatch.setattr(reg, "CONFIG_CLASSES", (*reg.CONFIG_CLASSES, extra))
    assert REGISTER.problems() == ["Extra.new_knob has no entry"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"Scope.a_min" = 6', '"Scope.a_min" = 30', "Scope.a_min is 6"),
        ('"Scope.a_min" = 6', '"Scope.a_mim" = 6', "is not a setting"),
        ('id = "D2"', 'id = "D1"', "duplicate id D1"),
        ('basis = "stated"', 'basis = "guess"', "unknown basis"),
    ],
)
def test_wrong_entries_are_reported(old, new, message):
    assert old in TEXT
    broken = reg.parse_assumptions(TEXT.replace(old, new, 1))
    assert any(message in p for p in broken.problems())


def test_all_questions_to_the_authors_are_linked_to_known_numbers():
    asked = {q for a in REGISTER.items for q in a.questions}
    assert asked <= {f"Q{i}" for i in range(1, 9)} | {f"S{i}" for i in range(1, 17)}


def test_views_contain_every_assumption_and_effect():
    effects = {"no_partial": "peak +5 %"}
    md, tex = reg.to_markdown(REGISTER.items, effects), reg.to_latex(REGISTER.items, effects)
    for a in REGISTER.items:
        assert f"### {a.id}. " in md
        assert re.search(rf"^{a.id} & ", tex, flags=re.M)
    assert "peak +5 %" in md
    assert r"peak +5 \%" in tex


def test_tex_escape():
    assert reg.tex_escape('50 % of "S_n" & (g,np)') == r"50 \% of ``$\Sn$'' \& \gnp{}"
