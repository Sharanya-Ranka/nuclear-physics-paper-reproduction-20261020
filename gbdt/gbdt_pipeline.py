from pathlib import Path
from typing import Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

TARGET_COL = "CrossSection (mb)"
ENERGY_COL = "Energy (MeV)"
NON_FEATURE_COLS = ["Element"]


# train_nucleids = [
#     (208, 82),  # 208Pb
#     # (30, 14),   # 30Si (Not available)
#     (233, 92),  # 233U (Very little data)
#     # (51, 23),   # 51V (Not available)
#     # Interesting based on first PINN fit
#     (107, 47),  # 107Ag
#     (27, 13),  # 27Al
#     (160, 64),  # 160Gd
#     (48, 20),  # 48Ca
#     # (129, 53),  # 129I (Not there - investigate)
#     # (127, 53),  # 127I (Interesting - GeV scales)
# ]

# test_nucleids = [
#     (63, 29),  # 63Cu
#     (94, 42),  # 94Mo
#     (60, 28),  # 60Ni
# ]


def prepare_data(data_df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the dataset and prepares numeric feature columns dynamically so
    additional features added to the CSV are automatically picked up.
    """
    df = data_df.copy()

    # Drop rows missing the target value or essential coordinates
    df = df.dropna(subset=[TARGET_COL, ENERGY_COL, "TargetA", "TargetZ"])

    # Drop non-numeric string identifiers (e.g., 'Element', already encoded by TargetZ)
    cols_to_drop = [col for col in NON_FEATURE_COLS if col in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Ensure all remaining columns are numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna().reset_index(drop=True)
    return df


def train_test_split(
    data: pd.DataFrame,
    train_nucleids: Iterable[Tuple[int, int]],
    test_nucleids: Optional[Iterable[Tuple[int, int]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits data by (TargetA, TargetZ) nuclide pairs.
    If test_nucleids is None, all nuclides not in train_nucleids form the test set.
    """
    train_set = set(train_nucleids)
    nuclide_pairs = list(zip(data["TargetA"].astype(int), data["TargetZ"].astype(int)))

    train_mask = [pair in train_set for pair in nuclide_pairs]
    train_data = data[train_mask].reset_index(drop=True)

    if test_nucleids is not None:
        test_set = set(test_nucleids)
        test_mask = [pair in test_set for pair in nuclide_pairs]
    else:
        test_mask = [pair not in train_set for pair in nuclide_pairs]

    test_data = data[test_mask].reset_index(drop=True)
    return train_data, test_data


def _extract_features(
    df: pd.DataFrame, trained_model: Optional[XGBRegressor] = None
) -> pd.DataFrame:
    """
    Extracts feature columns dynamically and aligns column order with the trained model.
    """
    drop_cols = [col for col in [TARGET_COL, *NON_FEATURE_COLS] if col in df.columns]
    X = df.drop(columns=drop_cols)

    if trained_model is not None and hasattr(trained_model, "feature_names_in_"):
        X = X[list(trained_model.feature_names_in_)]

    return X


def fit_model(train_data: pd.DataFrame, **xgb_params) -> XGBRegressor:
    """
    Trains an XGBoost regressor on all available features in train_data.
    """
    X_train = _extract_features(train_data)
    y_train = train_data[TARGET_COL]

    default_params = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": -1,
    }
    default_params.update(xgb_params)

    model = XGBRegressor(**default_params)
    model.fit(X_train, y_train)
    return model


def get_predictions(trained_model: XGBRegressor, X: pd.DataFrame) -> np.ndarray:
    """
    Generates cross-section predictions for feature matrix X.
    """
    X_features = _extract_features(X, trained_model=trained_model)
    y_pred = trained_model.predict(X_features)
    # breakpoint()
    return y_pred


def get_loss(Y_pred: np.ndarray, Y_true: np.ndarray) -> dict:
    """
    Computes regression evaluation metrics (RMSE, MAE, R2).
    """
    y_true_arr = np.asarray(Y_true)
    y_pred_arr = np.asarray(Y_pred)

    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = (
        float(r2_score(y_true_arr, y_pred_arr)) if len(y_true_arr) > 1 else float("nan")
    )

    return {"rmse": rmse, "mae": mae, "r2": r2}


def plot_predictions(
    trained_model: XGBRegressor,
    X: pd.DataFrame,
    Y_true: Optional[pd.Series | np.ndarray] = None,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Orders X by incident photon energy, generates model predictions, and plots
    Predicted Cross Section vs. Energy (alongside Ground Truth if provided).
    """
    sort_order = np.argsort(X[ENERGY_COL].to_numpy())
    X_sorted = X.iloc[sort_order].reset_index(drop=True)
    y_pred_sorted = get_predictions(trained_model, X_sorted)

    energies = X_sorted[ENERGY_COL].to_numpy()

    plt.figure(figsize=(8, 5))
    plt.plot(energies, y_pred_sorted, label="Predicted Cross Section", linewidth=2)

    if Y_true is not None:
        y_true_sorted = np.asarray(Y_true)[sort_order]
        plt.plot(
            energies,
            y_true_sorted,
            label="Ground Truth Cross Section",
            linestyle="--",
            alpha=0.85,
        )

    if title is None and {"TargetA", "TargetZ"}.issubset(X_sorted.columns):
        unique_nuclides = X_sorted[["TargetA", "TargetZ"]].drop_duplicates()
        if len(unique_nuclides) == 1:
            a_val = int(unique_nuclides.iloc[0]["TargetA"])
            z_val = int(unique_nuclides.iloc[0]["TargetZ"])
            title = f"Predicted vs. True (γ, n) Cross Section (A={a_val}, Z={z_val})"

    plt.title(title or "Predicted (γ, n) Cross Section vs. Energy")
    plt.xlabel("Incident Photon Energy (MeV)")
    plt.ylabel("Cross Section (mb)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    # plt.show()
    
def get_train_test_nucleids(
    clean_df: pd.DataFrame,
    train_pct: float = 0.8,
    random_state: int = 42,
) -> Tuple[list[Tuple[int, int]], list[Tuple[int, int]]]:
    """
    Splits unique (TargetA, TargetZ) nuclide pairs from `clean_df` into
    disjoint `train_nucleids` and `test_nucleids` lists according to `train_pct`.
    """
    if not 0 < train_pct < 1:
        raise ValueError("train_pct must be strictly between 0 and 1.")

    unique_pairs = (
        clean_df[["TargetA", "TargetZ"]]
        .drop_duplicates()
        .assign(
            TargetA=lambda d: d["TargetA"].astype(int),
            TargetZ=lambda d: d["TargetZ"].astype(int),
        )
    )

    nucleids = [
        (int(row.TargetA), int(row.TargetZ))
        for row in unique_pairs.itertuples(index=False)
    ]

    if not nucleids:
        return [], []

    rng = np.random.default_rng(random_state)
    shuffled_indices = rng.permutation(len(nucleids))

    n_train = int(round(len(nucleids) * train_pct))
    n_train = max(1, min(n_train, len(nucleids) - 1)) if len(nucleids) > 1 else 1

    train_idx_set = set(shuffled_indices[:n_train])
    train_nucleids = [nucleids[i] for i in shuffled_indices[:n_train]]
    test_nucleids = [
        nucleids[i] for i in range(len(nucleids)) if i not in train_idx_set
    ]

    return train_nucleids, test_nucleids

def get_nucleide_to_element_map(raw_df: pd.DataFrame) -> dict:
    return (
        raw_df.dropna(subset=["TargetA", "TargetZ", "Element"])
        .drop_duplicates(subset=["TargetA", "TargetZ"])
        .assign(
            TargetA=lambda d: d["TargetA"].astype(int),
            TargetZ=lambda d: d["TargetZ"].astype(int),
        )
        .set_index(["TargetA", "TargetZ"])["Element"]
        .to_dict()
    )


def run_pipeline() -> Tuple[XGBRegressor, dict]:
    """
    Executes the full training, evaluation, and plotting workflow.
    """
    this_filepath = Path(__file__).resolve()
    data_path = this_filepath.parent / "data" / "prepared_data.csv"
    raw_df = pd.read_csv(data_path)
    nucleide_to_element_map = get_nucleide_to_element_map(raw_df)

    clean_df = prepare_data(raw_df)
    train_nucleids, test_nucleids = get_train_test_nucleids(clean_df, train_pct=0.8)
    train_df, test_df = train_test_split(clean_df, train_nucleids, test_nucleids)

    model = fit_model(train_df)

    # Evaluate overall train and test performance
    X_train = _extract_features(train_df, trained_model=model)
    train_loss = get_loss(
        get_predictions(model, X_train), train_df[TARGET_COL].to_numpy()
    )

    X_test = _extract_features(test_df, trained_model=model)
    test_loss = get_loss(get_predictions(model, X_test), test_df[TARGET_COL].to_numpy())

    print(f"Train Metrics: {train_loss}")
    print(f"Test Metrics:  {test_loss}")

    # Plot predictions per train and test nuclide
    for target_a, target_z in train_nucleids:
        element = nucleide_to_element_map.get((target_a, target_z), "Unknown")
        nuclide_df = train_df[
            (train_df["TargetA"] == target_a) & (train_df["TargetZ"] == target_z)
        ]
        if nuclide_df.empty:
            continue

        X_nuc = _extract_features(nuclide_df, trained_model=model)
        y_nuc = nuclide_df[TARGET_COL]
        nuc_loss = get_loss(get_predictions(model, X_nuc), y_nuc.to_numpy())
        print(f"Nuclide (A={target_a}, Z={target_z}) Metrics: {nuc_loss}")

        plot_savepath = (
            this_filepath.parent
            / "data"
            / "plots"
            / f"gbdt_pred_train_{target_a}{element}{target_z}"
        )
        plot_predictions(model, X_nuc, Y_true=y_nuc, save_path=plot_savepath)

    for target_a, target_z in test_nucleids:
        element = nucleide_to_element_map.get((target_a, target_z), "Unknown")
        nuclide_df = test_df[
            (test_df["TargetA"] == target_a) & (test_df["TargetZ"] == target_z)
        ]
        if nuclide_df.empty:
            continue

        X_nuc = _extract_features(nuclide_df, trained_model=model)
        y_nuc = nuclide_df[TARGET_COL]
        nuc_loss = get_loss(get_predictions(model, X_nuc), y_nuc.to_numpy())
        print(f"Nuclide (A={target_a}, Z={target_z}) Metrics: {nuc_loss}")

        plot_savepath = (
            this_filepath.parent
            / "data"
            / "plots"
            / f"gbdt_pred_test_{target_a}{element}{target_z}"
        )
        plot_predictions(model, X_nuc, Y_true=y_nuc, save_path=plot_savepath)

    return model, {"train": train_loss, "test": test_loss}


if __name__ == "__main__":
    run_pipeline()
