"""Q1(c): plot the full HARPS spectrum of 18 Sco."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

FITS_FILE = Path("/content/ADP.2014-10-07T08_35_47.250.fits")
OUTPUT = Path("/content/Q1_full_observed_spectrum.png")

with fits.open(FITS_FILE) as hdul:
    wave = np.asarray(hdul[1].data["WAVE"][0], dtype=float)
    flux = np.asarray(hdul[1].data["FLUX"][0], dtype=float)

valid = np.isfinite(wave) & np.isfinite(flux) & (flux > 0)
wave, flux = wave[valid], flux[valid]

# Median binning is used only to make the full-range display manageable.
edges = np.linspace(0, len(wave), 5001, dtype=int)
w_plot = np.array([np.median(wave[edges[i]:edges[i+1]]) for i in range(5000)])
f_plot = np.array([np.median(flux[edges[i]:edges[i+1]]) for i in range(5000)])

fig, ax = plt.subplots(figsize=(10.5, 4.2))
ax.plot(w_plot, f_plot, linewidth=0.45)
ax.axvline(4861.33, linestyle="--", linewidth=1.2,
           label=r"H$\beta$ 4861.33 $\AA$")
ax.set_xlabel(r"Wavelength ($\AA$)")
ax.set_ylabel("Pipeline flux (arbitrary units)")
ax.set_title("Full HARPS spectrum of 18 Sco (HD 146233)")
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
print(f"Saved {OUTPUT}")
