"""How far a nucleus lies from the measured ones.

Dissimilarity index of a nucleus: distance to the closest training nucleus in standardised
nuclide properties, divided by the mean distance between training nuclei. The limit is the
upper whisker (third quartile + 1.5 x interquartile range) of the same index between the
training nuclei, computed with all isotopes of the same element set aside. A nucleus above
the limit is flagged: the scores of the cross-validation say nothing about it.
"""

import numpy as np
import pandas as pd

PROPERTIES = ("z", "n", "s_n", "s_2n", "s_p", "beta2")


def dissimilarity(training: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.Series, float]:
    """Index of each row of ``new`` (index: label) and the limit from ``training``."""
    columns = list(PROPERTIES)
    centre, scale = training[columns].mean(), training[columns].std().replace(0.0, 1.0)
    a = ((training[columns] - centre) / scale).to_numpy(float)
    b = ((new[columns] - centre) / scale).to_numpy(float)

    def distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sqrt(((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=2))

    among = distances(a, a)
    typical = among[~np.eye(len(a), dtype=bool)].mean()
    z = training["z"].to_numpy()
    other_element = np.where(z[:, None] == z[None, :], np.inf, among).min(axis=1) / typical
    q1, q3 = np.quantile(other_element, [0.25, 0.75])
    index = pd.Series(distances(b, a).min(axis=1) / typical, index=new.index)
    return index, float(q3 + 1.5 * (q3 - q1))
