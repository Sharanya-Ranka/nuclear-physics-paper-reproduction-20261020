"""Register of literature sources and of the claims that rest on them.

A claim may be used in the comparison document only when its status is ``verified``: the
cited passage was read, and ``location`` says where it is. Physics and machine-learning
claims need a peer-reviewed source; manuals and data files (``kind = "manual"``) may only
support statements about themselves.
"""

import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

CLAIMS_FILE = Path(__file__).with_name("claims.toml")

SOURCE_KINDS = ("journal", "proceedings", "book", "manual")
PEER_REVIEWED = ("journal", "proceedings", "book")
CLAIM_KINDS = ("physics", "ml", "data")
STATUSES = ("verified", "unverified")
_CITE = re.compile(r"\\(?:cite|citep|citet)\*?(?:\[[^\]]*\])*\{([^}]*)\}")


@dataclass(frozen=True)
class Source:
    """One publication."""

    key: str
    citation: str
    kind: str
    doi: str = ""
    url: str = ""


@dataclass(frozen=True)
class Claim:
    """One statement and the passage that supports it."""

    id: str
    statement: str
    kind: str
    sources: tuple[str, ...]
    status: str
    location: str = ""  # where in the source
    checked: str = ""  # how and when it was checked


@dataclass(frozen=True)
class ClaimRegister:
    """All sources and claims."""

    sources: dict[str, Source]
    claims: dict[str, Claim]

    def problems(self) -> list[str]:
        """Every rule violation, as readable sentences (empty when the register is sound)."""
        out = []
        for s in self.sources.values():
            if s.kind not in SOURCE_KINDS:
                out.append(f"source {s.key}: unknown kind '{s.kind}'")
            if s.kind == "journal" and not (s.doi.startswith("10.") or s.url):
                out.append(
                    f"source {s.key}: a journal article needs a DOI (or a URL if it has none)"
                )
            if not (s.doi or s.url or s.kind == "book"):
                out.append(f"source {s.key}: needs a DOI or a URL")
        for c in self.claims.values():
            if c.kind not in CLAIM_KINDS:
                out.append(f"claim {c.id}: unknown kind '{c.kind}'")
            if c.status not in STATUSES:
                out.append(f"claim {c.id}: unknown status '{c.status}'")
            if not c.sources:
                out.append(f"claim {c.id}: no source")
            for key in c.sources:
                if key not in self.sources:
                    out.append(f"claim {c.id}: source '{key}' is not registered")
            if c.status == "verified" and not (c.location and c.checked):
                out.append(f"claim {c.id}: verified, but location or check is missing")
            known = [self.sources[k].kind for k in c.sources if k in self.sources]
            if c.kind != "data" and known and not any(k in PEER_REVIEWED for k in known):
                out.append(f"claim {c.id}: a {c.kind} claim needs a peer-reviewed source")
        return out

    def document_problems(self, texts: Iterable[str]) -> list[str]:
        """Violations in LaTeX sources: claims must be verified, citations registered."""
        out = []
        for text in texts:
            body = re.sub(r"(?<!\\)%.*", "", text)
            for claim_id in re.findall(r"\\claim\{([^}#]+)\}", body):
                claim = self.claims.get(claim_id)
                if claim is None:
                    out.append(f"document uses unknown claim '{claim_id}'")
                elif claim.status != "verified":
                    out.append(f"document uses unverified claim '{claim_id}'")
            for group in _CITE.findall(body):
                for key in (k.strip() for k in group.split(",")):
                    if key and "#" not in key and key not in self.sources:
                        out.append(f"document cites unregistered source '{key}'")
        return out


def parse_register(text: str) -> ClaimRegister:
    """Register from TOML text; duplicate claim ids are an error."""
    raw = tomllib.loads(text)
    sources = {k: Source(key=k, **v) for k, v in raw.get("source", {}).items()}
    claims: dict[str, Claim] = {}
    for item in raw.get("claim", []):
        claim = Claim(**{**item, "sources": tuple(item.get("sources", ()))})
        if claim.id in claims:
            msg = f"duplicate claim id '{claim.id}'"
            raise ValueError(msg)
        claims[claim.id] = claim
    return ClaimRegister(sources, claims)


def load_register(path: Path = CLAIMS_FILE) -> ClaimRegister:
    """The committed register."""
    return parse_register(path.read_text(encoding="utf-8"))
