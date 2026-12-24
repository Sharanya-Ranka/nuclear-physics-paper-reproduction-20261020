import numpy as np
import pytest

from vauterin_repro.evaluation import decisions as d
from vauterin_repro.registry import protocol as pr
from vauterin_repro.registry.claims import load_register

PROTOCOL = pr.load_protocol()
# Changes only together with an amendment in protocol.toml, never to fit a result.
FINGERPRINT = "7c5df4f929eeda40c314dcf9b5426ce234f1f656df41f2068e32f04573ee4977"


def test_protocol_text_is_unchanged():
    assert pr.fingerprint() == FINGERPRINT


def test_amendments_do_not_change_the_fingerprint_but_edits_do(tmp_path):
    text = pr.PROTOCOL_FILE.read_text(encoding="utf-8")
    added = '\n[[amendment]]\ndate = "x"\ntext = "t"\nreason = "r"\nresults_known = true\n'
    path = tmp_path / "p.toml"
    path.write_text(text + added, encoding="utf-8")
    assert pr.fingerprint(path) == pr.fingerprint()
    changed = pr.load_protocol(path)
    assert changed.amendments[0].results_known
    assert "Results were known" in pr.to_latex(changed)
    path.write_text(text.replace("peak = 0.01", "peak = 0.02"), encoding="utf-8")
    assert pr.fingerprint(path) != pr.fingerprint()


def test_protocol_is_complete():
    assert list(PROTOCOL.claims) == ["C1", "C2", "C3", "C4", "C5"]
    for c in PROTOCOL.claims.values():
        assert c.rule in pr.RULES and set(c.scores) <= set(pr.SCORES)
        assert bool(c.scores and c.second) == (c.rule != "ratio")
        assert (c.threshold > 0) == (c.rule == "ratio")
        assert c.decision and c.always_say and c.known
    decided = [c.id for c in PROTOCOL.claims.values() if c.rule != "ratio"]
    assert PROTOCOL.interval["family"] == decided
    assert PROTOCOL.deciding_level == pytest.approx(1 - 0.05 / 3)
    assert PROTOCOL.in_main_scope(70) and not PROTOCOL.in_main_scope(220)


def test_latex_names_every_claim_and_check_and_uses_verified_sources():
    text = pr.to_latex(PROTOCOL)
    assert all(f"{{{c}}}{{" in text for c in PROTOCOL.claims)
    assert all(c.title in text for c in PROTOCOL.checks)
    assert load_register().document_problems([text]) == []


@pytest.mark.parametrize(
    ("rule", "low", "high", "verdict"),
    [
        ("better", -0.02, -0.001, d.HOLDS),
        ("better", -0.02, 0.0, d.OPEN),
        ("better", 0.001, 0.02, d.CONTRADICTED),
        ("no_useful_gain", -0.009, 0.05, d.HOLDS),
        ("no_useful_gain", -0.009, -0.001, d.HOLDS),  # a gain, but too small to matter
        ("no_useful_gain", -0.05, 0.05, d.OPEN),  # noisy data prove nothing
        ("no_useful_gain", -0.05, -0.011, d.CONTRADICTED),
    ],
)
def test_decision_rules(rule, low, high, verdict):
    assert d.decide(rule, low, high, margin=0.01) == verdict


def test_unknown_rule_and_empty_claim_are_errors():
    with pytest.raises(ValueError, match="ratio"):
        d.decide("ratio", 0, 1)
    with pytest.raises(ValueError, match="at least one"):
        d.combine([])


def test_a_claim_needs_all_its_parts():
    assert d.combine([d.HOLDS, d.HOLDS]) == d.HOLDS
    assert d.combine([d.HOLDS, d.OPEN]) == d.OPEN
    assert d.combine([d.HOLDS, d.OPEN, d.CONTRADICTED]) == d.CONTRADICTED


def test_interval_equals_a_plain_bootstrap_of_elements():
    rng = np.random.default_rng(3)
    labels = [
        f"{e}-{i}" for e, n in zip("ABCDEFG", (1, 2, 3, 1, 5, 2, 4), strict=True) for i in range(n)
    ]
    v = rng.normal(size=len(labels))
    names = sorted({x[0] for x in labels})
    counts = np.random.default_rng(0).multinomial(7, np.full(7, 1 / 7), size=300)
    slow = [
        np.median(np.concatenate([np.repeat(v[[x[0] == e for x in labels]], k) for e, k in zip(names, row, strict=True)]))
        for row in counts
    ]  # fmt: skip
    middle, low, high = d.element_interval(v, labels, 0.9, 300, 0)
    assert middle == np.median(v)
    assert (low, high) == pytest.approx(tuple(np.quantile(slow, [0.05, 0.95])))


def test_missing_scores_are_an_error():
    with pytest.raises(ValueError, match="missing"):
        d.element_interval([0.1, np.nan], ["A-1", "B-1"], 0.95, 10, 0)


def test_interval_covers_the_truth_when_isotopes_of_an_element_agree():
    """35 elements as in the main range; resampling isotopes instead covers far too rarely."""
    rng = np.random.default_rng(1)
    sizes = np.tile([1, 1, 2, 3, 5], 7)
    elements = np.repeat(np.arange(35), sizes)
    labels = [f"E{e}-{i}" for i, e in enumerate(elements)]
    single = [f"I{i}-0" for i in range(len(labels))]
    hits = np.zeros(2)
    trials = 400
    for t in range(trials):
        v = rng.normal(size=35)[elements] + 0.3 * rng.normal(size=len(elements))
        for k, names in enumerate((labels, single)):
            _, low, high = d.element_interval(v, names, 0.95, 400, t)
            hits[k] += low <= 0 <= high
    by_element, by_isotope = hits / trials
    assert by_element > 0.90
    assert by_isotope < 0.85


def test_a_decided_claim_shows_its_outcome_and_the_others_stay_open():
    text = pr.to_latex(PROTOCOL, {"C2": ("Result.", d.CONTRADICTED)})
    assert text.count(r"\outcome{Result.}") == 1
    assert text.count(r"\claimfails") == 1
    assert text.count(r"\pending") == len(PROTOCOL.claims) - 1
