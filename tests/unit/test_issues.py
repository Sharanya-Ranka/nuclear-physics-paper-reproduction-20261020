from vauterin_repro.registry import issues as iss
from vauterin_repro.registry.claims import load_register

ISSUES = iss.load_issues()


def test_all_issues_are_there_once():
    assert [i.number for i in ISSUES] == list(range(1, iss.N_ISSUES + 1))
    for i in ISSUES:
        assert i.area in iss.AREAS and i.status in iss.STATUS and i.severity in iss.SEVERITY
        assert i.paper and i.why and i.fix


def test_only_verified_claims_support_them():
    claims = load_register().claims
    status = {c.id: c.status for c in (claims.values() if isinstance(claims, dict) else claims)}
    for i in ISSUES:
        for c in i.claims:
            assert status.get(c) == "verified", (i.number, c)


def test_latex_contains_every_issue():
    text = iss.to_latex(ISSUES)
    assert text.count(r"\begin{issue}") == text.count(r"\end{issue}") == iss.N_ISSUES
    assert text.count("{") == text.count("}")
