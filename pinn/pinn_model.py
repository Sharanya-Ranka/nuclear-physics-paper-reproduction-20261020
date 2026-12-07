import matplotlib

matplotlib.use("Agg")  # Must be called before importing pyplot
import matplotlib.pyplot as plt
from ctypes.util import test
import io
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import lightning as pl
import os


# -----------------------------------------------------------------------------
# 1. Dataset & Collocation Generator
# -----------------------------------------------------------------------------
class SingleNuclideDataset(Dataset):
    """Holds empirical data points and samples unsupervised collocation points."""

    def __init__(self, df: pd.DataFrame, target_a=208, target_z=82):
        # Extract energy (MeV) and cross-section (barns -> mb)
        energy_col = "('Energy', 'MeV')"
        org_data_col = "('Data', 'barns')"
        data_col = "CS (mb)"

        df = df[(df["TargetA"] == target_a) & (df["TargetZ"] == target_z)].copy()
        df[data_col] = df[org_data_col] * 1000

        self.max_energy = df[energy_col].max()
        self.min_energy = df[energy_col].min()
        # Should you use this or the CS1 field?
        self.max_cross_section = df[data_col].max()
        self.min_cross_section = df[data_col].min()
        self.Sn = df["Sn"].iloc[0] / 1000.0  # keV -> MeV
        self.E1 = df["E1"].iloc[0]
        self.CS1 = df["CS1"].iloc[0]
        self.W1 = df["W1"].iloc[0]
        

        # df["Energy Normalized"] = df[energy_col] / self.max_energy
        # df["CS Normalized"] = df["CS (mb)"] / self.max_cross_section

        # breakpoint()

        self.energies = torch.tensor(df[energy_col].values, dtype=torch.float32).view(
            -1, 1
        )
        self.cross_sections = torch.tensor(
            df[data_col].values, dtype=torch.float32
        ).view(
            -1, 1
        )  # barns to mb

        # breakpoint()

    def __len__(self):
        return len(self.energies)

    def __getitem__(self, idx):
        return self.energies[idx], self.cross_sections[idx]


# -----------------------------------------------------------------------------
# 2. PINN Lightning Module
# -----------------------------------------------------------------------------
class NuclearPINN(pl.LightningModule):

    def __init__(
        self,
        A: int,
        Z: int,
        Sn: float,
        E1: float,
        CS1: float,
        W1: float,
        e_min: float = 0.0,
        e_max: float = 30.0,
        cs_min: float = 0.0,
        cs_max: float = 100.0,
        hidden_dim: int = 64,
        num_layers: int = 4,
        lr: float = 1e-3,
        lambda_slo: float = 0.05,
        lambda_smlo: float = 1.0,
        lambda_threshold: float = 0.05,
        lambda_mono: float = 0.06,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.A = A
        self.Z = Z
        self.N = A - Z
        self.Sn = Sn
        self.E1 = E1
        self.CS1 = CS1
        self.W1 = W1
        self.e_min = e_min
        self.e_max = e_max
        self.cs_min = cs_min
        self.cs_max = cs_max
        self.lr = lr

        # Scaling: Max expected height is bounded by roughly ~1.5x of peak Lorentzian CS1
        self.sigma_scale = max(self.CS1 * 1.5, 100.0)

        # Physics loss weights
        self.lambda_slo = lambda_slo
        #Faraaz Addition
        self.lambda_smlo = lambda_smlo
        self.lambda_threshold = lambda_threshold
        #Faraaz Addition : Monotonicity loss
        self.lambda_mono = lambda_mono

        # Simple MLP architecture
        layers = []
        layers.append(nn.Linear(1, hidden_dim))
        layers.append(nn.Tanh())
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_dim, 1))
        layers.append(nn.Sigmoid())

        self.net = nn.Sequential(*layers)

    def standard_lorentzian(self, E: torch.Tensor) -> torch.Tensor:
        """
        Computes reference SLO cross section normalized between 0 and 1.

        """
        E2 = E**2
        E1_2 = self.E1**2
        W1_2 = self.W1**2
        denom = (E2 - E1_2) ** 2 + E2 * W1_2
        num = E2 * W1_2
        return torch.where(denom > 0, num / denom, torch.zeros_like(E))

    def standard_modified_lorentzian(self, E: torch.Tensor) -> torch.Tensor:
        """SMLO shape (peak = 1 at E = E1). Width is linear in energy: G(E) = W1 * E / E1."""
        E2 = E**2
        gamma = self.W1 * E / self.E1
        #check if the multiplier to gamma in numerator gives correct results
        num =  self.W1 * E2 * gamma
        den = (E2 - self.E1**2) ** 2 + E2 * gamma**2
        return torch.where(den > 0, num / den, torch.zeros_like(E))


    def forward(self, E: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
        Arguments expect E (a single dimensional tensor) in MeV.

        1. E is normalized to [0, 1] via min-max scaling.
        """
        # Normalize input domain [e_min, e_max] -> [0, 1]
        E_norm = (E - self.e_min) / (self.e_max - self.e_min)

        raw_out = self.net(E_norm)
        return raw_out

    def loss_function(self, batch_energy, batch_cs):
        num_steps = int((self.e_max - self.e_min) / 0.1)  # (300 for e_min=0, e_max=30)
        coll_energy = torch.linspace(
            self.e_min, self.e_max, num_steps, device=self.device
        ).view(-1, 1)
        coll_energy.requires_grad_(True)

        loss_data = self.loss_mse(batch_energy, batch_cs)

        #loss_slo = self.loss_lorentzian(coll_energy)

        loss_smlo = self.loss_sm_lorentzian(coll_energy)

        loss_threshold = self.loss_threshold()
        
        loss_mono = self.loss_monotonic(coll_energy)

        total_loss = (
            loss_data
            #+ self.lambda_slo * loss_slo
            + self.lambda_smlo * loss_smlo
            + self.lambda_threshold * loss_threshold
            + self.lambda_mono* loss_mono # Faraaz Addition: monotonicity loss
        )

        self.log_dict(
            {
                "loss/total": total_loss,
                "loss/data": loss_data,
                #"loss/slo": loss_slo,
                #"loss/smlo": loss_smlo,
                "loss/threshold": loss_threshold,
                "loss/monotonicity": loss_mono,
                # "loss/trk": loss_trk,
            },
            prog_bar=True,
        )

        return total_loss

    def loss_lorentzian(self, coll_energy):

        pred_cs_coll = self.forward(coll_energy)
        lorentzian_cs_coll = self.standard_lorentzian(coll_energy)

        # breakpoint()

        return nn.functional.mse_loss(pred_cs_coll, lorentzian_cs_coll)

    def loss_sm_lorentzian(self, coll_energy):
        pred_cs_coll = self.forward(coll_energy)
        smlo_cs_coll = self.standard_modified_lorentzian(coll_energy)
    
        # breakpoint()
    
        return nn.functional.mse_loss(pred_cs_coll, smlo_cs_coll)
    
    def loss_mse(self, batch_energy, batch_cs):
        batch_pred_cs = self.forward(batch_energy)
        batch_cs_norm = (batch_cs - self.cs_min) / (
            self.cs_max - self.cs_min
        )  # Normalize to [0, 1]
        return nn.functional.mse_loss(batch_pred_cs, batch_cs_norm)

    def loss_threshold(self):
        below_sn_energies = self.Sn * torch.rand(100,1, device = self.device) #Faraaz Addition
        # breakpoint()
        predicted_cs = self.forward(below_sn_energies)
        return torch.mean(predicted_cs**2)
    
    def loss_monotonic(self, coll_energy):
        """
        Penalises positive slope of predicted cross-section for E > E1 (after GDR peak).
        coll_energy: sorted, uniformly spaced grid of shape (N, 1) in MeV.
        """
        mask = coll_energy.squeeze(-1) > self.E1
        E_post = coll_energy[mask].view(-1, 1)

        if E_post.shape[0] < 2:
            return torch.zeros((), device=self.device)

        pred = self.forward(E_post)                  # normalised output in [0, 1]
        step = E_post[1:] - E_post[:-1]              # grid spacing (MeV)
        slope = (pred[1:] - pred[:-1]) / step        # approx d(sigma)/dE

        # penalise only positive slopes (increase after the peak)
        return torch.mean(torch.relu(slope) ** 2)
    
    def training_step(self, batch, batch_idx):
        batch_energy, batch_cs = batch
        total_loss = self.loss_function(batch_energy, batch_cs)

        return total_loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)  # type: ignore
        # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        #     optimizer, T_max=500, eta_min=1e-5
        # )
        return {
            "optimizer": optimizer,
            # "lr_scheduler": {"scheduler": scheduler, "monitor": "loss/total"},
        }

    # -------------------------------------------------------------------------
    # 3. Clean Predict Function
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def predict_cross_section(
        self,
        energies: np.ndarray,
    ) -> np.ndarray:
        """
        Inference function.
        :param energies: 1D numpy array of photon energies in MeV.
        :return: Predicted cross sections in mb as numpy array.
        """
        self.eval()
        e_tensor = torch.tensor(energies, dtype=torch.float32, device=self.device).view(
            -1, 1
        )
        pred_cs_normalized = self.forward(e_tensor).cpu().numpy().flatten()

        # print(f"Normalized Predictions: {pred_cs_normalized}")

        pred_mb = (
            pred_cs_normalized * (self.cs_max - self.cs_min) + self.cs_min
        )  # Rescale to mb

        return pred_mb


@torch.no_grad()
def get_predictions_df(
    test_grid: np.ndarray,
    trained_model: NuclearPINN,
    el: str | None = None,
) -> pd.DataFrame:
    """Evaluates a trained NuclearPINN on test_grid and returns a labeled DataFrame."""
    predictions_mb = trained_model.predict_cross_section(test_grid)

    data = {
        "TargetA": trained_model.A,
        "TargetZ": trained_model.Z,
    }
    if el is not None:
        data["Element"] = el

    data["Energy (MeV)"] = test_grid
    data["CrossSection (mb)"] = predictions_mb

    return pd.DataFrame(data)


def plot_predictions(
    label: str,
    groundtruth_data: tuple[np.ndarray, np.ndarray],
    trained_model: NuclearPINN,
    test_grid: np.ndarray,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plots experimental points, the RIPL Standard Lorentzian, and PINN predictions."""
    exp_energy, exp_cs = groundtruth_data
    exp_energy = np.asarray(exp_energy).flatten()
    exp_cs = np.asarray(exp_cs).flatten()

    predictions_mb = trained_model.predict_cross_section(test_grid)

    with torch.no_grad():
        grid_tensor = torch.tensor(
            test_grid, dtype=torch.float32, device=trained_model.device
        ).view(-1, 1)
        lorentzian_st = (
            trained_model.standard_lorentzian(grid_tensor).cpu().numpy().flatten()
        )
        lorentzian_mb = (
            lorentzian_st * (trained_model.cs_max - trained_model.cs_min)
            + trained_model.cs_min
        )

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        exp_energy,
        exp_cs,
        color="black",
        s=25,
        alpha=0.5,
        label="Experimental data",
        zorder=3,
    )
    ax.plot(
        test_grid,
        lorentzian_mb,
        color="crimson",
        linewidth=2,
        label="Standard Lorentzian (RIPL)",
        zorder=2,
    )
    ax.plot(
        test_grid,
        predictions_mb,
        color="royalblue",
        linewidth=2,
        label="PINN - SMLO",
        zorder=2,
    )

    ax.set_xlabel("Energy (MeV)", fontsize=11)
    ax.set_ylabel("Cross Section (millibarns)", fontsize=11)
    ax.set_title(label, fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True)
    ax.figure.tight_layout()

    return ax


def plot_results(
    label, train_loader, test_grid, predictions_mb, lorentzian_mb, figpath
):
    exp_energy, exp_cs = next(iter(train_loader))
    exp_energy = exp_energy.cpu().numpy().flatten()
    exp_cs = exp_cs.cpu().numpy().flatten()

    plt.figure(figsize=(8, 5))
    plt.scatter(
        exp_energy,
        exp_cs,
        color="black",
        s=25,
        alpha=0.5,
        label= "Experimental data",
        zorder=3,
    )
    plt.plot(
        test_grid,
        lorentzian_mb,
        color="crimson",
        linewidth=2,
        label="Standard Lorentzian (RIPL)",
        zorder=2,
    )
    plt.plot(
        test_grid,
        predictions_mb,
        color="royalblue",
        linewidth=2,
        label="PINN - SMLO",
        zorder=2,
    )

    plt.xlabel("Energy (MeV)", fontsize=11)
    plt.ylabel("Cross Section (millibarns)", fontsize=11)
    plt.title(
        label,
        fontsize=12,
    )
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True)
    plt.tight_layout()
    # plt.show()
    if figpath:
        os.makedirs(os.path.dirname(figpath), exist_ok=True)
        plt.savefig(figpath, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


# -----------------------------------------------------------------------------
# 4. Training Pipeline Demonstration
# -----------------------------------------------------------------------------
def run_pinn_training(filepath: str, target_a=208, target_z=82):
    # Load raw data snippet
    df = pd.read_csv(filepath)
    element = df[(df["TargetA"] == target_a) & (df["TargetZ"] == target_z)][
        "Element"
    ].iloc[0]

    # Initialize Dataset and Model
    dataset = SingleNuclideDataset(df, target_a=target_a, target_z=target_z)
    train_loader = DataLoader(
        dataset, batch_size=len(dataset), shuffle=False
    )  # Small dataset: full-batch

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
        #lambda_slo=0.1,
        lambda_smlo=1.0,#Faraaz Addition
        lambda_mono=0.05, #Faraaz Addition
        hidden_dim=8,
        num_layers=3,
        lr=2e-2,
    )

    # Train with PyTorch Lightning
    trainer = pl.Trainer(
        max_epochs=300,
        accelerator="auto",
        devices=1,
        enable_checkpointing=False,
        logger=False,
    )
    trainer.fit(model, train_loader)

    # Evaluate on full uniform [0, 30] MeV grid at 0.1 MeV steps
    test_grid = np.arange(0.0, 30.1, 0.1)
    predictions_mb = model.predict_cross_section(test_grid)
    lorentzian_mb = (
        (model.standard_lorentzian(torch.tensor(test_grid).view(-1, 1)) * dataset.CS1)
        .cpu()
        .numpy()
        .flatten()
    )

    print(
        f"\n--- Predictions for (gamma, n) cross sections for (A,Z)=({target_a},{target_z}) ---"
    )
    print(f"Reaction Threshold (Sn): {dataset.Sn:.3f} MeV")

    label = "Model fit vs Lorentzian vs Data"
    figpath = f"pinn/plots/model_fit_lorentzian_0_1_numneurons_8_{target_a}_{target_z}_{element}.png"
    plot_results(label, train_loader, test_grid, predictions_mb, lorentzian_mb, figpath)
    # print(predictions_mb)
    # breakpoint()
    # print("hello")
    # print(
    #     f"E = 5.0 MeV (Below Sn) -> Cross Section: {predictions_mb[test_grid == 5.0][0]:.4f} mb"
    # )
    # print(
    #     f"E = 6.6 MeV (At Threshold) -> Cross Section: {predictions_mb[np.isclose(test_grid, 6.6)][0]:.4f} mb"
    # )
    # print(
    #     f"E = 11.0 MeV (Resonance Peak) -> Cross Section: {predictions_mb[np.isclose(test_grid, 11.0)][0]:.2f} mb ({predictions_barns[np.isclose(test_grid, 11.0)][0]:.4f} barns)"
    # )


def main(filepath, target_a, target_z):
    run_pinn_training(filepath=filepath, target_a=target_a, target_z=target_z)
    # run_pinn_training(filepath="pinn/data/prepared_data.csv", target_a=237, target_z=93)


if __name__ == "__main__":
    # main()
    main(filepath="pinn/data/prepared_data_v3.csv", target_a=237, target_z=93)
