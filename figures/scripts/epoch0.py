import sys, numpy as np, pandas as pd
df = pd.read_csv(sys.argv[1])
d = df[(df.z == 23) & (df.a == 51) & df.quantity.isin(["gn", "gn+gnp"]) & (df.sigma_mb > 0)].sort_values("energy_mev")
e, s = d.energy_mev.values, d.sigma_mb.values
en = (e - e.min()) / (e.max() - e.min()); sn = s / s.max()
sm = pd.Series(sn).rolling(15, center=True, min_periods=1).median().values
e0 = en[np.argmax(sm)]
grid = np.linspace(0, 1, 300)
for g, lab in [(0.1, "Gamma=0.1 norm"), (0.1 / 17.6, "Gamma=0.1 MeV")]:
    Ld = g**2 / ((en - e0) ** 2 + g**2); Lg = g**2 / ((grid - e0) ** 2 + g**2)
    print(f"{lab}: epoch-0 Lorentz loss with output~0: mean(L^2) data pts={np.mean(Ld**2):.3f}, uniform grid={np.mean(Lg**2):.3f}")
print(f"epoch-0 data loss with output~0: mean(sn^2)={np.mean(sn**2):.3f}  (Fig 5 shows ~0.245 for data, ~0.18 for physics)")
