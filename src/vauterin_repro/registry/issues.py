"""The problems of the published analysis and how the corrected version handles them."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from vauterin_repro.registry.claims import ClaimRegister, load_register

ISSUES_FILE = Path(__file__).with_name("issues.toml")
N_ISSUES = 24
STATUS = {"fixed": "solved", "partly": "partly solved", "text": "statement only"}
SEVERITY = ("major", "moderate", "minor")
AREAS = {
    "data": "Data",
    "prior": "Physics of the first stage",
    "fit": "Training and quality of the first stage",
    "evaluation": "Second stage and evaluation",
    "libraries": "Evaluated libraries",
    "text": "Text",
}


@dataclass(frozen=True)
class Issue:
    """One problem; the text fields are LaTeX."""

    number: int
    area: str
    title: str
    severity: str
    paper: str
    why: str
    fix: str
    status: str
    steps: tuple[str, ...]
    claims: tuple[str, ...]


def load_issues(path: Path = ISSUES_FILE) -> list[Issue]:
    """All issues in order."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))["issue"]
    return [Issue(**{**r, "steps": tuple(r["steps"]), "claims": tuple(r["claims"])}) for r in raw]


def to_latex(issues: list[Issue], register: ClaimRegister | None = None) -> str:
    """One block per issue, grouped by area, with the sources of its claims."""
    register = register or load_register()
    out = ["% generated from registry/issues.toml: edit that file, not this one"]
    for area, heading in AREAS.items():
        members = [i for i in issues if i.area == area]
        if not members:
            continue
        out.append(f"\\subsection{{{heading}}}")
        for i in members:
            marks = "".join(f"\\claim{{{c}}}" for c in i.claims)
            keys = dict.fromkeys(k for c in i.claims for k in register.claims[c].sources)
            if keys:
                marks += f"\nSources:~\\cite{{{','.join(keys)}}}."
            out += [
                f"\\begin{{issue}}{{{i.number}}}{{{i.title}}}{{{i.severity}}}{{{STATUS[i.status]}}}",
                f"\\paperdoes {i.paper}",
                f"\\whywrong {i.why}",
                f"\\ourfix {i.fix}{marks}",
                "\\end{issue}",
            ]
    return "\n".join(out) + "\n"
