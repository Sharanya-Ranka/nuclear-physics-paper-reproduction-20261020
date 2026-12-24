"""The fixed analysis protocol (``protocol.toml``): claims, decision rules and checks."""

import hashlib
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from vauterin_repro.evaluation.decisions import CONTRADICTED, HOLDS, OPEN

PROTOCOL_FILE = Path(__file__).with_name("protocol.toml")
RULES = ("better", "no_useful_gain", "ratio")
SCORES = ("peak", "log")
BADGES = {HOLDS: r"\claimholds", OPEN: r"\claimopen", CONTRADICTED: r"\claimfails"}
AMENDMENTS = "\n[[amendment]]"


@dataclass(frozen=True)
class ProtocolClaim:
    """One statement to be tested; ``first`` minus ``second`` below zero: ``first`` is better."""

    id: str
    title: str
    rule: str
    scores: tuple[str, ...]
    first: str
    second: tuple[str, ...]
    decision: str
    always_say: str
    known: str
    threshold: float = 0.0


@dataclass(frozen=True)
class Check:
    """Something that must be done before the claims are decided."""

    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Amendment:
    """A later change; the original text stays."""

    date: str
    text: str
    reason: str
    results_known: bool


@dataclass(frozen=True)
class AnalysisProtocol:
    """Everything that is fixed in advance."""

    version: int
    date: str
    seen: str
    scope: dict[str, int]
    interval: dict
    margin: dict[str, float]
    new_data: dict
    claims: dict[str, ProtocolClaim]
    checks: tuple[Check, ...]
    amendments: tuple[Amendment, ...] = field(default=())

    @property
    def deciding_level(self) -> float:
        """Level of the intervals that decide: the error rate is shared by the family."""
        return 1 - (1 - self.interval["level"]) / len(self.interval["family"])

    def in_main_scope(self, a: int) -> bool:
        """Whether mass number ``a`` is in the main range."""
        return self.scope["a_min"] <= a < self.scope["a_max"]


def load_protocol(path: Path = PROTOCOL_FILE) -> AnalysisProtocol:
    """The committed protocol."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    claims = [
        ProtocolClaim(**{**c, "scores": tuple(c["scores"]), "second": tuple(c["second"])})
        for c in raw.pop("claim")
    ]
    return AnalysisProtocol(
        claims={c.id: c for c in claims},
        checks=tuple(Check(**c) for c in raw.pop("check")),
        amendments=tuple(Amendment(**a) for a in raw.pop("amendment", [])),
        **raw,
    )


def fingerprint(path: Path = PROTOCOL_FILE) -> str:
    """SHA-256 of the protocol without its amendments."""
    text = path.read_text(encoding="utf-8").split(AMENDMENTS)[0]
    return hashlib.sha256(text.rstrip().encode()).hexdigest()


def to_latex(
    protocol: AnalysisProtocol, outcomes: Mapping[str, tuple[str, str]] | None = None
) -> str:
    """Claims as cards, then the checks and any amendments.

    ``outcomes`` gives the result as LaTeX and the verdict of ``evaluation.decisions`` by claim;
    a claim without an entry is shown as not decided.
    """
    outcomes = outcomes or {}
    out = ["% generated from registry/protocol.toml: edit that file, not this one"]
    for c in protocol.claims.values():
        out += [
            f"\\begin{{experiment}}[label=exp:{c.id}]{{{c.id}}}{{{c.title}}}",
            f"\\decisionrule{{{c.decision}}}",
            f"\\alwayssay{{{c.always_say}}}",
            f"\\known{{{c.known[0].upper()}{c.known[1:]}.}}",
            *(
                [
                    f"\\outcome{{{outcomes[c.id][0]}}}",
                    f"\\verdict{{{BADGES[outcomes[c.id][1]]}}}{{}}",
                ]
                if c.id in outcomes
                else ["\\verdict{\\pending}{}"]
            ),
            "\\end{experiment}",
        ]
    out += [r"\subsection{Checks before the claims are decided}", r"\begin{description}"]
    out += [f"\\item[{c.title}] {c.text}" for c in protocol.checks]
    out.append(r"\end{description}")
    if protocol.amendments:
        out += [r"\subsection{Changes since}", r"\begin{itemize}"]
        for a in protocol.amendments:
            known = "known" if a.results_known else "not known"
            out.append(f"\\item {a.date}: {a.text} Reason: {a.reason} Results were {known}.")
        out.append(r"\end{itemize}")
    return "\n".join(out) + "\n"
