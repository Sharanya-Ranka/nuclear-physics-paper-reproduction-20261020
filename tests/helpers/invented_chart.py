"""An invented chart of nuclei with a known correction to the physics baseline."""

import numpy as np
import pandas as pd

from vauterin_repro.config.corrected import CorrectedGbdtConfig
from vauterin_repro.physics.baseline import sigma_phys
from vauterin_repro.physics.nuclide import Nuclide

CONFIG = CorrectedGbdtConfig(
    candidates=((2, 1.0, 0.1), (3, 1.0, 0.1)), max_trees=100, tree_step=50, members=4,
    inner_folds=3, workers=2, target_step_mev=1.0,
)  # fmt: skip


def world(seed=0, truth=True):
    """24 isotopes; the real cross section is the baseline times a factor linear in A."""
    rng = np.random.default_rng(seed)
    nuclides, points, ensemble = [], [], []
    for z in range(40, 64, 2):
        for a in (int(2.2 * z) + 2, int(2.2 * z) + 6):
            nuclide = {"z": z, "a": a, "beta2": 0.1, "s_n": 8 + rng.normal(0, 0.3), "s_p": 8.0}
            nuclide["s_2n"] = nuclide["s_n"] + 7
            nuclides.append(nuclide)
            label = Nuclide(z, a).label
            log_factor = (a - 113) / 60 if truth else rng.normal(0, 0.4)
            args = (z, a, 0.1, nuclide["s_n"], nuclide["s_2n"])
            e = np.linspace(9, 20, 40)
            sigma = sigma_phys(e, *args) * np.exp(log_factor)
            points.append(
                pd.DataFrame(
                    {"dataset_id": label, "z": z, "a": a, "label": label, "source_class": "LCS",
                     "energy_mev": e, "sigma_mb": sigma * rng.normal(1, 0.03, 40),
                     "d_sigma_mb": 0.03 * sigma + 0.5}
                )
            )  # fmt: skip
            grid = np.round(np.arange(8.6, 30.01, 0.1), 6)
            grid = grid[grid > nuclide["s_n"]]
            for m in range(4):
                phys = sigma_phys(grid, *args)
                factor = np.exp(log_factor + rng.normal(0, 0.03))
                ensemble.append(
                    pd.DataFrame({"z": z, "a": a, "label": label, "member": m,
                                  "energy_mev": grid, "sigma_mb": phys * factor, "phys_mb": phys})
                )  # fmt: skip
    return pd.DataFrame(nuclides), pd.concat(points), pd.concat(ensemble)
