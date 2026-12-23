"""Pandera schemas: invariants every written table must satisfy.

A violated invariant stops the pipeline at the step that produced it, instead of
surfacing later as a strange fit.
"""

import pandera.pandas as pa

from vauterin_repro.config.data import DataConfig
from vauterin_repro.sources.exfor_json import Quantity

# no photonuclear cross section comes near 10 b
MAX_ABS_SIGMA_MB = 1.0e4


def kept_points_schema(config: DataConfig) -> pa.DataFrameSchema:
    """Kept EXFOR points (input of the PINN stage)."""
    scope = config.scope
    return pa.DataFrameSchema(
        {
            "dataset_id": pa.Column(str),
            "z": pa.Column(int, pa.Check.gt(0)),
            "a": pa.Column(int, pa.Check.in_range(scope.a_min, scope.a_max)),
            "quantity": pa.Column(str, pa.Check.isin([q.value for q in Quantity])),
            "energy_mev": pa.Column(
                float, pa.Check.in_range(0.0, scope.e_max_mev, include_min=False)
            ),
            "sigma_mb": pa.Column(float, pa.Check(lambda s: s.abs() < MAX_ABS_SIGMA_MB)),
            "drop_reason": pa.Column(str, pa.Check.eq("")),
        },
        strict=False,
        coerce=True,
    )


def pinn_curves_schema() -> pa.DataFrameSchema:
    """PINN predictions on the 0-30 MeV grid (input of the GBDT stage)."""
    return pa.DataFrameSchema(
        {
            "z": pa.Column(int),
            "a": pa.Column(int),
            "energy_mev": pa.Column(float, pa.Check.in_range(0.0, 30.0 + 1e-9)),
            "sigma_mb": pa.Column(float, pa.Check.ge(0.0)),
        },
        checks=[
            # with the output mask on, nothing below S_n
            pa.Check(
                lambda df: (
                    (df["s_n"].isna()) | (df["energy_mev"] >= df["s_n"]) | (df["sigma_mb"] == 0)
                ),
                name="zero_below_threshold",
            )
        ],
        strict=False,
        coerce=True,
    )
