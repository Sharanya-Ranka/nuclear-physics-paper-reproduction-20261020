import sys, numpy as np, pandas as pd
df = pd.read_csv(sys.argv[1])
for (z, a, nm) in [(23, 51, "V-51"), (28, 60, "Ni-60"), (82, 208, "Pb-208")]:
    d = df[(df.z == z) & (df.a == a) & df.quantity.isin(["gn", "gn+gnp"]) & (df.sigma_mb > 0)].sort_values("energy_mev")
    e, s = d.energy_mev.values, d.sigma_mb.values
    en = (e - e.min()) / (e.max() - e.min()); sn = (s - s.min()) / (s.max() - s.min())
    # smoothed proxy for the fitted curve: rolling median
    sm = pd.Series(sn).rolling(15, center=True, min_periods=1).median().values
    e0_data = en[np.argmax(sm)]
    span = e.max() - e.min()
    print(f"{nm}: N={len(d)}, E span {e.min():.1f}-{e.max():.1f} MeV ({span:.1f}); peak at {e.min()+e0_data*span:.2f} MeV; mean(sn^2)={np.mean(sn**2):.3f}")
    for label, g in [("Gamma=0.1 (normalised units)", 0.1), ("Gamma=0.1 MeV (physical)", 0.1 / span), ("Gamma=0.15 norm", 0.15), ("Gamma=0.05 norm", 0.05)]:
        L = g**2 / ((en - e0_data) ** 2 + g**2)
        print(f"   {label:30s} -> Gamma_phys={g*span:5.2f} MeV (FWHM {2*g*span:5.2f}); MSE(data,L)={np.mean((sn-L)**2):.4f}  MSE(smooth,L)={np.mean((sm-L)**2):.4f}")
    # best-fit gamma in normalised units
    gs = np.linspace(0.01, 0.5, 200); m = [np.mean((sm - g**2/((en-e0_data)**2+g**2))**2) for g in gs]
    print(f"   best Gamma_norm={gs[int(np.argmin(m))]:.3f} (={gs[int(np.argmin(m))]*span:.2f} MeV), MSE={min(m):.4f}")
