"""Register of the assumptions behind the reproduction, and its text and LaTeX views."""

import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path

from vauterin_repro.config.data import ExforSelection, Scope
from vauterin_repro.config.models import GbdtConfig, PinnConfig

ASSUMPTIONS_FILE = Path(__file__).with_name("assumptions.toml")
CONFIG_CLASSES = (ExforSelection, Scope, PinnConfig, GbdtConfig)
BASES = ("stated", "inferred", "choice")
BASIS_TEXT = {"stated": "stated", "inferred": "inferred", "choice": "our choice"}
AREAS = {
    "data": "Data",
    "pinn": "PINN",
    "features": "Nuclear features",
    "gbdt": "Boosted trees",
    "figures": "Figures",
}


@dataclass(frozen=True)
class Assumption:
    """One choice; see the header of ``assumptions.toml`` for the fields."""

    id: str
    area: str
    title: str
    paper: str
    choice: str
    basis: str
    evidence: str
    values: dict[str, object]
    alternative: str = ""
    questions: tuple[str, ...] = ()
    sensitivity: str = ""


@dataclass(frozen=True)
class AssumptionRegister:
    """All assumptions, and the settings that are not assumptions."""

    items: tuple[Assumption, ...]
    exempt: dict[str, str] = field(default_factory=dict)

    def problems(self) -> list[str]:
        """Missing, unknown or outdated configuration fields, and malformed entries."""
        out = []
        defaults = default_values()
        seen: dict[str, str] = {}
        ids = [a.id for a in self.items]
        out += [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
        for a in self.items:
            if a.basis not in BASES:
                out.append(f"{a.id}: unknown basis '{a.basis}'")
            if a.area not in AREAS:
                out.append(f"{a.id}: unknown area '{a.area}'")
            for name, value in a.values.items():
                if name in seen:
                    out.append(f"{name} is in {seen[name]} and {a.id}")
                seen[name] = a.id
                if name not in defaults:
                    out.append(f"{a.id}: {name} is not a setting")
                elif defaults[name] != value:
                    out.append(f"{a.id}: {name} is {defaults[name]!r}, register says {value!r}")
        out += [f"exempt {n} is not a setting" for n in self.exempt if n not in defaults]
        covered = seen.keys() | self.exempt.keys()
        out += [f"{n} has no entry" for n in defaults if n not in covered]
        return out


def _plain(value: object) -> object:
    """Configuration value in the form TOML gives it."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return "None" if value is None else value


def default_values() -> dict[str, object]:
    """``Class.field`` -> default value of every setting the register must cover."""
    return {
        f"{cls.__name__}.{f.name}": _plain(getattr(cls(), f.name))
        for cls in CONFIG_CLASSES
        for f in fields(cls)
    }


def parse_assumptions(text: str) -> AssumptionRegister:
    """Register from TOML text."""
    raw = tomllib.loads(text)
    items = tuple(
        Assumption(**{**item, "questions": tuple(item.get("questions", ()))})
        for item in raw["assumption"]
    )
    return AssumptionRegister(items, raw.get("exempt", {}))


def load_assumptions(path: Path = ASSUMPTIONS_FILE) -> AssumptionRegister:
    """The committed register."""
    return parse_assumptions(path.read_text(encoding="utf-8"))


def to_markdown(items: Iterable[Assumption], effects: dict[str, str] | None = None) -> str:
    """Readable listing, grouped by area."""
    effects = effects or {}
    items = tuple(items)
    lines = ["# Assumptions behind the reproduction", ""]
    counts = {b: sum(a.basis == b for a in items) for b in BASES}
    lines += [
        f"{len(items)} assumptions: {counts['stated']} stated in the paper, "
        f"{counts['inferred']} inferred from its figures, {counts['choice']} our choice.",
        "",
    ]
    for area, title in AREAS.items():
        group = [a for a in items if a.area == area]
        if not group:
            continue
        lines += [f"## {title}", ""]
        for a in group:
            lines += [f"### {a.id}. {a.title} ({BASIS_TEXT[a.basis]})", ""]
            lines += [f"- Paper: {a.paper}", f"- Here: {a.choice}", f"- Evidence: {a.evidence}"]
            if a.alternative:
                lines.append(f"- Alternative: {a.alternative}")
            if a.sensitivity in effects:
                lines.append(f"- Effect of the alternative: {effects[a.sensitivity]}")
            if a.values:
                settings = ", ".join(f"`{k} = {v}`" for k, v in a.values.items())
                lines.append(f"- Setting: {settings}")
            if a.questions:
                lines.append(f"- Question to the authors: {', '.join(a.questions)}")
            lines.append("")
    return "\n".join(lines)


_TEX = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}  # fmt: skip


def tex_escape(text: str) -> str:
    """Plain text -> LaTeX, with the reactions and symbols of the register typeset."""
    out = "".join(_TEX.get(c, c) for c in text)
    out = out.replace(">=", r"$\geq$").replace("<=", r"$\leq$").replace(r"S\_n", r"$\Sn$")
    for plain, tex in (("(g,np)", r"\gnp{}"), ("(g,n)", r"\gn{}")):
        out = out.replace(plain, tex)
    parts = out.split('"')
    return (
        "".join(p + ("``" if i % 2 == 0 else "''") for i, p in enumerate(parts[:-1])) + parts[-1]
    )


def to_latex(items: Iterable[Assumption], effects: dict[str, str] | None = None) -> str:
    """Long table: number, paper, our choice and evidence, basis, effect."""
    effects = effects or {}
    items = tuple(items)
    lines = [
        "% generated by `vrepro assumptions`; do not edit",
        r"\begin{longtable}{@{}l>{\raggedright\arraybackslash}p{0.24\textwidth}"
        r">{\raggedright\arraybackslash}p{0.40\textwidth}>{\raggedright\arraybackslash}p{0.19\textwidth}@{}}",
        r"\toprule\tableheadrow & \tablehead{Paper} & \tablehead{Here, and why} & "
        r"\tablehead{Basis / effect} \\ \midrule \endhead",
        r"\bottomrule \endfoot",
    ]
    for area, title in AREAS.items():
        group = [a for a in items if a.area == area]
        if group:
            lines.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textbf{{{title}}}}}\\*")
        for a in group:
            effect = effects.get(a.sensitivity, "")
            last = BASIS_TEXT[a.basis] + (rf"\newline {tex_escape(effect)}" if effect else "")
            lines.append(
                rf"{a.id} & {tex_escape(a.paper)} & \textbf{{{tex_escape(a.title)}.}} "
                rf"{tex_escape(a.choice)} \emph{{{tex_escape(a.evidence)}}} & {last} \\ \addlinespace"
            )
    return "\n".join([*lines, r"\end{longtable}", ""])
