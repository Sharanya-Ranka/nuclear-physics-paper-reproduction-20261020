import pandas as pd

from vauterin_repro.verification import followup


def test_listed_tables_are_valid_and_unique():
    listed = pd.read_csv(followup.LIST, comment="#")
    assert listed["dataset"].is_unique
    assert listed["dataset"].str.fullmatch(r"[GKLM]\d{7}").all()


def test_tables_are_counted_by_side_and_kind():
    listed = pd.DataFrame({"z": 8, "a": 16, "dataset": ["L0001002", "L0002002"]})
    points = pd.DataFrame(
        [("L0001-002-0", "gn-par", "", ""), ("L0003-002-0", "gn+gnp", "EVAL", ""),
         ("L0004-002-0", "gn", "", "relative data")],
        columns=["dataset_id", "quantity", "sf9", "drop_reason"],
    ).assign(z=8, a=16)  # fmt: skip
    census = pd.DataFrame(
        {"dataset_id": ["L0002-002-0"], "reject_reason": ["process G,X is not (G,N)"]}
    )
    n = followup.numbers(listed, points, census)
    assert (n["next-tables"], n["next-shared"], n["next-shared-partial"]) == ("2", "1", "1")
    assert (n["next-other-reaction"], n["next-only-ours"]) == ("1", "1")
    assert (n["next-evaluated-ours"], n["next-evaluated-theirs"]) == ("1", "0")
