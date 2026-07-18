"""
Regenerate the air-wavelength-corrected Q3(b) and Q4(a-c) PHOENIX figures.

PHOENIX HiRes wavelengths are vacuum wavelengths. The comparison with the
HARPS spectrum and the adopted H-beta wavelength 4861.33 A is performed in air.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d

ROOT = Path("/content/phoenix_models")
WAVE_FILE = ROOT / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
R_OBS = 115000.0
H_BETA = 4861.33

def vacuum_to_air(wave):
    wave = np.asarray(wave, dtype=float)
    sigma2 = (1.0e4 / wave) ** 2
    n = (1.0 + 0.0000834254
         + 0.02406147 / (130.0 - sigma2)
         + 0.00015998 / (38.9 - sigma2))
    return wave / n

def path_for(teff, logg, feh):
    if np.isclose(feh, 0.0):
        folder, field = "Z-0.0", "-0.0"
    elif feh > 0:
        folder, field = f"Z+{feh:.1f}", f"+{feh:.1f}"
    else:
        folder, field = f"Z{feh:.1f}", f"{feh:.1f}"
    return ROOT / folder / (
        f"lte{teff:05d}-{logg:.2f}{field}"
        ".PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
    )

def load(teff, logg, feh):
    return np.asarray(fits.getdata(path_for(teff, logg, feh)),
                      dtype=float).squeeze()

def prepare(wave_air, flux, lo=4820.0, hi=4900.0):
    region = (wave_air >= 4700.0) & (wave_air <= 5000.0)
    w, f = wave_air[region], flux[region]
    sigma_pix = (H_BETA / (2.355 * R_OBS)) / np.median(np.diff(w))
    f = gaussian_filter1d(f, sigma=sigma_pix, mode="nearest")
    cm = (((w >= 4750.0) & (w <= 4810.0))
          | ((w >= 4920.0) & (w <= 4950.0)))
    coeff = np.polyfit(w[cm], f[cm], 2)
    f = f / np.polyval(coeff, w)
    keep = (w >= lo) & (w <= hi)
    return w[keep], f[keep]

wave_air = vacuum_to_air(np.asarray(fits.getdata(WAVE_FILE), dtype=float))

# Q3(b)
f5750 = 0.5 * (load(5700, 4.5, 0.0) + load(5800, 4.5, 0.0))
w, f = prepare(wave_air, f5750)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(w, f, linewidth=0.8,
        label=r"PHOENIX: $T_{\rm eff}=5750$ K, $\log g=4.5$, [Fe/H]=0.0")
ax.axvline(H_BETA, ls="--", label=r"H$\beta$ = 4861.33 $\AA$")
ax.axhline(1.0, ls=":")
ax.set(xlabel=r"Air wavelength ($\AA$)",
       ylabel=r"Normalized flux $F_\lambda/F_c$",
       title="Representative PHOENIX model convolved to HARPS resolution")
ax.legend()
fig.tight_layout()
fig.savefig("/content/Q3b_representative_model_air.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)

# Q4(a)
fig, ax = plt.subplots(figsize=(10, 5.5))
for teff in (5500, 6000, 6500):
    w, f = prepare(wave_air, load(teff, 4.5, 0.0))
    ax.plot(w, f, linewidth=0.8, label=fr"$T_{{\rm eff}}={teff}$ K")
ax.axvline(H_BETA, ls="--")
ax.axhline(1.0, ls=":")
ax.set(xlabel=r"Air wavelength ($\AA$)",
       ylabel=r"Normalized flux $F_\lambda/F_c$",
       title=r"Temperature dependence of H$\beta$ ($\log g=4.5$, [Fe/H]=0.0)")
ax.legend()
fig.tight_layout()
fig.savefig("/content/Q4a_temperature_air.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)

# Q4(b)
fig, ax = plt.subplots(figsize=(10, 5.5))
for logg in (3.5, 4.0, 4.5):
    w, f = prepare(wave_air, load(6000, logg, 0.0))
    ax.plot(w, f, linewidth=0.8, label=fr"$\log g={logg:.1f}$")
ax.axvline(H_BETA, ls="--")
ax.axhline(1.0, ls=":")
ax.set(xlabel=r"Air wavelength ($\AA$)",
       ylabel=r"Normalized flux $F_\lambda/F_c$",
       title=r"Surface-gravity dependence of H$\beta$ "
             r"($T_{\rm eff}=6000$ K, [Fe/H]=0.0)")
ax.legend()
fig.tight_layout()
fig.savefig("/content/Q4b_gravity_air.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)

# Q4(c)
fig, ax = plt.subplots(figsize=(10, 5.5))
for feh in (-0.5, 0.0, 0.5):
    flux = 0.5 * (load(5700, 4.5, feh) + load(5800, 4.5, feh))
    w, f = prepare(wave_air, flux, lo=4800.0)
    ax.plot(w, f, linewidth=0.8, label=fr"[Fe/H] = {feh:+.1f}")
ax.axvline(H_BETA, ls="--")
ax.axhline(1.0, ls=":")
ax.set(xlabel=r"Air wavelength ($\AA$)",
       ylabel=r"Normalized flux $F_\lambda/F_c$",
       title=r"Metallicity dependence of H$\beta$ "
             r"($T_{\rm eff}=5750$ K, $\log g=4.5$)")
ax.legend()
fig.tight_layout()
fig.savefig("/content/Q4c_metallicity_air.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)

print("Saved Q3(b) and Q4(a-c) air-corrected figures.")
