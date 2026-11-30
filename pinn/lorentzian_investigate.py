# A script to plot the data against the lorentzian defined by the RIPL parameters.
# We want to see what the loss function targets really are
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

import numpy as np
from sklearn.metrics import mean_squared_error
from scipy.interpolate import make_splrep  # or any regression model


def standard_lorentzian(
    energies: np.ndarray, E1: float, W1: float, CS1: float
) -> np.ndarray:
    """
    Computes standard Lorentzian (SLO) cross sections scaled by peak cross section CS1.
    Formula:
        sigma(E) = CS1 * [ (E^2 * W1^2) / ((E^2 - E1^2)^2 + E^2 * W1^2) ]
    """
    E2 = energies**2
    E1_2 = E1**2
    W1_2 = W1**2

    denom = (E2 - E1_2) ** 2 + E2 * W1_2
    num = E2 * W1_2

    # denom_paper = (energies - E1) ** 2 + W1_2
    # num_paper = W1_2

    normalized = np.where(denom > 0, num / denom, np.zeros_like(energies, dtype=float))
    # normalized = np.where(
    #     denom_paper > 0, num_paper / denom_paper, np.zeros_like(energies, dtype=float)
    # )
    return CS1 * normalized


def get_data(path: str, target_a: int, target_z: int) -> pd.DataFrame:
    """Reads CSV and filters rows matching target_a (A) and target_z (Z)."""
    df = pd.read_csv(path)
    # breakpoint()  # Debugging point to inspect the DataFrame after reading
    filtered_df = df[(df["TargetA"] == target_a) & (df["TargetZ"] == target_z)].copy()
    return filtered_df


def compare_functions_mse(data1, data2):

    def sanitize_data(df):
        return (
            df.sort_values(by="x")
            .reset_index(drop=True)
            .dropna(subset=["x", "y"])
            .drop_duplicates(subset="x", keep="first")
        )

    data1 = sanitize_data(data1)
    data2 = sanitize_data(data2)

    if len(data1) == 0 or len(data2) == 0:
        print("One of the datasets is empty after sanitization. Cannot compute MSE.")
        return float("nan")

    # 2. Fit regressions (using smoothing splines here as an example)
    f1_model = make_splrep(data1["x"], data1["y"])
    f2_model = make_splrep(data2["x"], data2["y"])

    # 3. Determine overlapping domain to avoid extrapolation
    x_min = max(data1["x"].min(), data2["x"].min())
    x_max = min(data1["x"].max(), data2["x"].max())

    # 4. Evaluate on a dense shared grid
    x_grid = np.linspace(x_min, x_max, 100)
    y1_pred = f1_model(x_grid)
    y2_pred = f2_model(x_grid)

    # 5. Compute MSE
    mse = mean_squared_error(y1_pred, y2_pred)
    if mse > 100:
        breakpoint()

    print(f"MSE on overlap {mse:.5f}")
    return mse


def main(
    target_a: int = 237,
    target_z: int = 93,
    path: str = "data.csv",
    figpathfunc: callable = None,  # type: ignore
):
    df = get_data(path, target_a, target_z)
    element = df["Element"].iloc[0]

    if df.empty:
        raise ValueError(
            f"No records found for TargetA={target_a}, TargetZ={target_z} in {path}"
        )

    # Resolve column names dynamically to handle CSV tuple-string headers
    energy_col = next((c for c in df.columns if "Energy" in c), "('Energy', 'MeV')")
    data_col = next((c for c in df.columns if "Data" in c), "('Data', 'barns')")

    # Extract experimental coordinates and RIPL parameters
    exp_energy = df[energy_col].to_numpy(dtype=float)
    exp_cs = df[data_col].to_numpy(dtype=float) * 1000  # Convert barns to millibarns

    E1 = float(df["E1"].iloc[0])
    W1 = float(df["W1"].iloc[0])
    CS1 = float(df["CS1"].iloc[0])
    element = df["Element"].iloc[0] if "Element" in df.columns else f"Z={target_z}"

    # Generate k = 100 evaluation points spanning the experimental energy range
    k = 100
    energy_grid = np.linspace(0.0, 30.0, k)
    model_cs = standard_lorentzian(energy_grid, E1=E1, W1=W1, CS1=CS1)

    common_max = max(np.max(exp_cs), np.max(model_cs))
    compare_functions_mse(
        data1=pd.DataFrame({"x": exp_energy, "y": exp_cs / common_max}),
        data2=pd.DataFrame({"x": energy_grid, "y": model_cs / common_max}),
    )

    # Plot data vs. Lorentzian curve
    plt.figure(figsize=(8, 5))
    plt.scatter(
        exp_energy,
        exp_cs,
        color="black",
        s=25,
        label=f"Data ({element}-{target_a})",
        zorder=3,
    )
    plt.plot(
        energy_grid,
        model_cs,
        color="crimson",
        linewidth=2,
        label="Standard Lorentzian (RIPL)",
        zorder=2,
    )

    plt.xlabel("Energy (MeV)", fontsize=11)
    plt.ylabel("Cross Section (millibarns)", fontsize=11)
    plt.title(
        f"Photoneutron Cross Section: $^{{{target_a}}}\mathrm{{{element}}}$ ($Z={target_z}$)",
        fontsize=12,
    )
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True)
    plt.tight_layout()
    # plt.show()
    # if figpathfunc:
    #     figpath = figpathfunc(target_a, target_z, element)
    #     os.makedirs(os.path.dirname(figpath), exist_ok=True)
    #     plt.savefig(figpath, dpi=300, bbox_inches="tight")
    #     plt.close()
    # else:
    #     plt.show()


if __name__ == "__main__":
    main(target_a=237, target_z=93)
