"""EXFOR classification and extraction; AME2020 / NUBASE2020 field parsing."""

import math
from typing import Any

import pytest

from vauterin_repro.config.data import DataConfig
from vauterin_repro.physics.nuclide import Nuclide, parse_label
from vauterin_repro.sources.amdc import _half_life_s, _number, _spin_parity
from vauterin_repro.sources.exfor_json import Quantity, classify_reaction, iter_entry_points


def leaf(
    target: str,
    process: str,
    sf4: str,
    sf5: str | None = None,
    sf6: str = "SIG",
    sf8: str | None = None,
    sf9: str | None = None,
) -> dict[str, Any]:
    return {
        "target": target,
        "process": process,
        "sf4": sf4,
        "sf5": sf5,
        "sf6": sf6,
        "sf8": sf8,
        "sf9": sf9,
    }


def reaction(*children: dict[str, Any], operator: str | None = None) -> dict[str, Any]:
    return {"x4_code": "x", "children": list(children), "operator": operator}


@pytest.mark.parametrize(
    ("record", "quantity"),
    [
        (reaction(leaf("28-NI-60", "G,N", "28-NI-59")), Quantity.GN),
        (reaction(leaf("82-PB-208", "G,N", "82-PB-207", sf5="PAR")), Quantity.GN_PAR),
        (reaction(leaf("47-AG-107", "G,N", "47-AG-106-M")), Quantity.GN_ISOMER),
        (reaction(leaf("23-V-51", "G,N", "23-V-50", sf8="BRS")), Quantity.GN),
        (
            reaction(
                leaf("28-NI-60", "G,N", "28-NI-59"),
                leaf("28-NI-60", "G,N+P", "27-CO-58"),
                operator="Add",
            ),
            Quantity.GN_NP,
        ),
        (reaction(leaf("82-PB-208", "G,N", "82-PB-207", sf5="EP")), None),  # polarised
        (reaction(leaf("28-NI-60", "G,N", "28-NI-59", sf6="INT")), None),  # integral
        (reaction(leaf("28-NI-60", "G,2N", "28-NI-58")), None),
        (reaction(leaf("82-PB-0", "G,N", "82-PB-0")), None),  # natural target
    ],
)
def test_classify_reaction(record: dict[str, Any], quantity: Quantity | None) -> None:
    assert classify_reaction(record).quantity == quantity


def test_iter_entry_points_units_and_energy() -> None:
    entry = {
        "entry": "X0001",
        "reactions": {"002": {"0": reaction(leaf("28-NI-60", "G,N", "28-NI-59"))}},
        "data_tables": {
            "002": {
                "data": {
                    "heads": ["EN", "DATA", "DATA-ERR"],
                    "units": ["KEV", "B", "PER-CENT"],
                    "data": [[15000.0, 16000.0], [0.05, 0.06], [10.0, 10.0]],
                }
            }
        },
    }
    points = list(iter_entry_points(entry, DataConfig()))
    assert [p["energy_mev"] for p in points] == [15.0, 16.0]
    assert points[0]["sigma_mb"] == pytest.approx(50.0)
    assert points[0]["d_sigma_mb"] == pytest.approx(5.0)
    assert points[0]["dataset_id"] == "X0001-002-0"
    assert points[0]["energy_heading"] == "EN"


def test_ame_number_with_estimate_marker() -> None:
    assert _number(" 28667#  ") == (28667.0, True)
    assert _number("-61413.174") == (-61413.174, False)
    assert _number("    *  ") == (None, False)


@pytest.mark.parametrize(
    ("text", "spin", "parity"),
    [("0+", 0.0, 1.0), ("(3/2-)#", 1.5, -1.0), ("1/2+,3/2+", 0.5, 1.0), ("   ", None, None)],
)
def test_spin_parity(text: str, spin: float | None, parity: float | None) -> None:
    assert _spin_parity(text) == (spin, parity)


def test_half_life() -> None:
    assert math.isinf(_half_life_s("stbl", ""))
    assert _half_life_s("609.8", " s") == pytest.approx(609.8)
    assert _half_life_s("12.32", " y") == pytest.approx(12.32 * 365.2422 * 86400)
    assert _half_life_s("p-unst", "") is None


@pytest.mark.parametrize("label", ["Ni-60", "Ni60", "60Ni", "ni-60"])
def test_parse_label(label: str) -> None:
    assert parse_label(label) == Nuclide(28, 60)
