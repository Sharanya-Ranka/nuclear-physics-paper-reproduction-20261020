import matplotlib

matplotlib.use("Agg")  # Must be called before importing pyplot
import matplotlib.pyplot as plt
import io
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import lightning as pl
import os
from pinn_model import (
    SingleNuclideDataset,
    NuclearPINN,
    plot_predictions,
    get_predictions_df,
)


def get_valid_nucleids(data_df: pd.DataFrame) -> list[tuple[int, int]]:
    """Returns unique (TargetA, TargetZ) pairs that have complete required columns."""
    required_cols = [
        "TargetA",
        "TargetZ",
        "Element",
        "('Energy', 'MeV')",
        "('Data', 'barns')",
        "Sn",
        "E1",
        "CS1",
        "W1",
    ]
    clean_df = data_df.dropna(subset=required_cols)
    unique_pairs = clean_df[["TargetA", "TargetZ"]].drop_duplicates()

    return [
        (int(row.TargetA), int(row.TargetZ))
        for row in unique_pairs.itertuples(index=False)
    ]

    # # Format: (targetA, targetZ)
    # target_nuclides = [
    #     # Featured in paper
    #     (208, 82),  # 208Pb
    #     (60, 28),  # 60Ni
    #     # (30, 14),   # 30Si (Not available)
    #     (233, 92),  # 233U (Very little data)
    #     # (51, 23),   # 51V (Not available)
    #     # Interesting based on first PINN fit
    #     (107, 47),  # 107Ag
    #     (27, 13),  # 27Al
    #     (160, 64),  # 160Gd
    #     (63, 29),  # 63Cu
    #     (48, 20),  # 48Ca
    #     # (129, 53),  # 129I (Not there - investigate)
    #     # (127, 53),  # 127I (Interesting - GeV scales)
    #     (94, 42),  # 94Mo
    # ]

    # return target_nuclides


def run_one_nucleide(
    data_df: pd.DataFrame,
    target_a: int,
    target_z: int,
    el: str,
    plot_dir: str = "pinn/plots",
) -> pd.DataFrame:
    """Trains a NuclearPINN for one nuclide, saves its diagnostic plot, and returns predictions."""
    dataset = SingleNuclideDataset(data_df, target_a=target_a, target_z=target_z)
    train_loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)

    model = NuclearPINN(
        A=target_a,
        Z=target_z,
        Sn=dataset.Sn,
        E1=dataset.E1,
        CS1=dataset.CS1,
        W1=dataset.W1,
        e_min=0.0,
        e_max=30.0,
        cs_min=0.0,
        cs_max=dataset.max_cross_section,
        lambda_threshold=1,
        lambda_slo=0.1,
        hidden_dim=64,
        num_layers=5,
        lr=5e-3,
    )

    trainer = pl.Trainer(
        max_epochs=400,
        accelerator="auto",
        devices=1,
        enable_checkpointing=False,
        logger=False,
    )
    trainer.fit(model, train_loader)

    test_grid = np.arange(0.0, 30.1, 0.1)
    groundtruth_data = (
        dataset.energies.cpu().numpy(),
        dataset.cross_sections.cpu().numpy(),
    )

    label = f"Model fit vs Lorentzian vs Data ({el}-{target_a}, Z={target_z})"
    figpath = os.path.join(
        plot_dir,
        f"model_fit_pipeline_quick_{target_a}_{target_z}_{el}.png",
    )

    ax = plot_predictions(
        label=label,
        groundtruth_data=groundtruth_data,
        trained_model=model,
        test_grid=test_grid,
    )
    os.makedirs(plot_dir, exist_ok=True)
    ax.figure.savefig(figpath, dpi=300, bbox_inches="tight")
    plt.close(ax.figure)

    predictions_df = get_predictions_df(test_grid=test_grid, trained_model=model, el=el)

    predictions_filepath = (
        f"pinn/data/predictions_quick/predictions_{target_a}{el}{target_z}.csv"
    )
    output_dir = os.path.dirname(predictions_filepath)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    predictions_df.to_csv(predictions_filepath)

    return predictions_df


def run_pipeline(
    data_filepath: str,
    output_csv: str = "pinn/data/predictions.csv",
    plot_dir: str = "pinn/plots",
) -> pd.DataFrame:
    """Runs PINN training and evaluation across all valid nuclides in data_filepath."""
    df = pd.read_csv(data_filepath)
    valid_nucleids = get_valid_nucleids(df)

    # breakpoint()

    if not valid_nucleids:
        raise ValueError(f"No valid nuclides found in {data_filepath}.")

    all_predictions = []
    for target_a, target_z in valid_nucleids:
        element = df.loc[
            (df["TargetA"] == target_a) & (df["TargetZ"] == target_z), "Element"
        ].iloc[0]

        print(f"Training PINN for {element}-{target_a} (Z={target_z})...")
        pred_df = run_one_nucleide(
            df,
            target_a=target_a,
            target_z=target_z,
            el=element,
            plot_dir=plot_dir,
        )
        all_predictions.append(pred_df)

    all_predictions_df = pd.concat(all_predictions, ignore_index=True)

    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    all_predictions_df.to_csv(output_csv, index=False)

    return all_predictions_df


if __name__ == "__main__":
    filepath = "pinn/data/prepared_data_v3.csv"
    run_pipeline(filepath, output_csv="pinn/data/predictions_quick.csv")
