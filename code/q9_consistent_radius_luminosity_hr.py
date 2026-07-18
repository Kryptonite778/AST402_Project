"""Q9: radius, luminosity, and H-R diagram from the Q7 grid minimum."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV = Path("/content/Q7_chi2_results.csv")
row = pd.read_csv(CSV).sort_values("chi2").iloc[0]
teff, logg, feh = float(row.Teff_K), float(row.logg_dex), float(row.FeH_dex)

LOGG_SUN, TEFF_SUN = 4.438, 5778.0
radius = np.sqrt(10**(LOGG_SUN-logg))       # M = 1 M_sun
lum = radius**2*(teff/TEFF_SUN)**4
log_lum = np.log10(lum)

zams_t = np.array([7200, 6000, 5778, 5300, 5000], float)
zams_l = np.array([0.8, 0.2, 0.0, -0.3, -0.5], float)
labels = ["F2 V", "G0 V", "G2 V (Sun)", "K1 V", "K5 V"]

fig, ax = plt.subplots(figsize=(8, 5.6))
ax.plot(np.log10(zams_t), zams_l, marker="o", label="Approximate ZAMS")
for x, y, label in zip(np.log10(zams_t), zams_l, labels):
    ax.annotate(label, (x,y), xytext=(5,5),
                textcoords="offset points", fontsize=8)
ax.scatter(np.log10(teff), log_lum, marker="*", s=130,
           label="18 Sco: available-grid fit", zorder=5)
ax.invert_xaxis()
ax.set_xlabel(r"$\log_{10}(T_{\rm eff}/{\rm K})$")
ax.set_ylabel(r"$\log_{10}(L/L_\odot)$")
ax.set_title("H-R diagram position of 18 Sco")
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig("/content/Q9_HR_diagram_consistent.png",
            dpi=300, bbox_inches="tight")

with open("/content/Q9_consistent_results.txt", "w") as f:
    f.write(f"Teff={teff:.0f} K\nlogg={logg:.2f}\nFeH={feh:+.2f}\n")
    f.write(f"R={radius:.4f} R_sun\nL={lum:.4f} L_sun\n")
    f.write(f"logL={log_lum:.4f}\n")
print(f"R={radius:.4f} R_sun, L={lum:.4f} L_sun")
