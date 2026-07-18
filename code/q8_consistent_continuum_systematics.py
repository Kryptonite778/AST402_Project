"""
Q8: repeat the available-grid fit for continuum windows shifted by -10, 0,
and +10 A. The same iterative sigma-clipped normalization used in Q2 is used,
so the zero-shift result is consistent with Q7.
"""
from pathlib import Path
import csv, re
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.stats import sigma_clip
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

OBS = Path("/content/ADP.2014-10-07T08_35_47.250.fits")
ROOT = Path("/content/phoenix_models")
WAVE_FILE = ROOT / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
C, RV, R, HB = 299792.458, 11.764, 115000.0, 4861.33
PATTERN = re.compile(r"lte(?P<t>\d{5})-(?P<g>\d\.\d{2})(?P<m>[+-]\d\.\d)")

def vac_to_air(w):
    s2 = (1.0e4 / w) ** 2
    n = 1 + 0.0000834254 + 0.02406147/(130-s2) + 0.00015998/(38.9-s2)
    return w/n

with fits.open(OBS) as h:
    wo = np.asarray(h[1].data["WAVE"][0], float)
    fo = np.asarray(h[1].data["FLUX"][0], float)
ok = np.isfinite(wo) & np.isfinite(fo) & (fo > 0)
wo, fo = wo[ok]/(1+RV/C), fo[ok]
wm = vac_to_air(np.asarray(fits.getdata(WAVE_FILE), float))

native = {}
for p in ROOT.rglob("lte*.fits"):
    match = PATTERN.search(p.name)
    if match:
        native[(int(match["t"]), float(match["g"]), float(match["m"]))] = p

def target_flux(t, g, m):
    if (t, g, m) in native:
        return np.asarray(fits.getdata(native[(t,g,m)]), float), "exact"
    lo, hi = (t//100)*100, (t//100)*100+100
    if (lo,g,m) not in native or (hi,g,m) not in native:
        return None, "missing"
    a = np.asarray(fits.getdata(native[(lo,g,m)]), float)
    b = np.asarray(fits.getdata(native[(hi,g,m)]), float)
    return a + (t-lo)/(hi-lo)*(b-a), f"interpolated_{lo}_{hi}"

def normalize_observed(shift):
    region = (wo >= 4730) & (wo <= 4970)
    w, f = wo[region], fo[region]
    cm = (((w >= 4750+shift) & (w <= 4810+shift))
          | ((w >= 4920+shift) & (w <= 4950+shift)))
    keep = cm.copy()
    for _ in range(5):
        c = np.polyfit(w[keep], f[keep], 2)
        ratio = f/np.polyval(c,w)
        clipped = sigma_clip(ratio[cm], sigma_lower=1.5,
                             sigma_upper=3.0, maxiters=1)
        new = np.zeros_like(cm)
        idx = np.where(cm)[0]
        new[idx[~clipped.mask]] = True
        keep = new
    c = np.polyfit(w[keep], f[keep], 2)
    fn = f/np.polyval(c,w)
    residual = fn[keep]-1
    sigma = 1.4826*np.median(np.abs(residual-np.median(residual)))
    fit = (w >= 4820) & (w <= 4900)
    return w[fit], fn[fit], np.full(fit.sum(), sigma)

def prepare_model(flux, shift):
    region = (wm >= 4700) & (wm <= 5000)
    w, f = wm[region], flux[region]
    sigpix = (HB/(2.355*R))/np.median(np.diff(w))
    f = gaussian_filter1d(f, sigpix, mode="nearest")
    cm = (((w >= 4750+shift) & (w <= 4810+shift))
          | ((w >= 4920+shift) & (w <= 4950+shift)))
    c = np.polyfit(w[cm], f[cm], 2)
    f = f/np.polyval(c,w)
    fit = (w >= 4820) & (w <= 4900)
    return w[fit], f[fit]

rows, best = [], {}
for shift in (-10.0, 0.0, 10.0):
    ow, of, sig = normalize_observed(shift)
    local = []
    for t in range(5000, 7001, 250):
        for g in np.arange(3.5, 5.01, 0.5):
            for m in (-0.5, 0.0, 0.5):
                flux, source = target_flux(t, float(g), float(m))
                if flux is None:
                    continue
                mw, mf = prepare_model(flux, shift)
                model = interp1d(mw, mf, bounds_error=False,
                                 fill_value=np.nan)(ow)
                valid = np.isfinite(model)
                chi2 = np.sum(((of[valid]-model[valid])/sig[valid])**2)
                row = dict(shift_A=shift, Teff_K=t, logg_dex=float(g),
                           FeH_dex=float(m), source=source,
                           chi2=float(chi2), n_points=int(valid.sum()))
                rows.append(row); local.append(row)
    best[shift] = min(local, key=lambda x: x["chi2"])

with open("/content/Q8_consistent_continuum_systematics.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader(); writer.writerows(rows)

shifts = np.array([-10.0, 0.0, 10.0])
temps = np.array([best[s]["Teff_K"] for s in shifts])
fig, ax = plt.subplots(figsize=(8, 4.7))
ax.plot(shifts, temps, marker="o")
ax.set_xlabel(r"Continuum-window shift ($\AA$)")
ax.set_ylabel(r"Best-fit $T_{\rm eff}$ (K)")
ax.set_title("Continuum-normalization systematic test")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("/content/Q8_continuum_systematics_consistent.png",
            dpi=300, bbox_inches="tight")

for s in shifts:
    b = best[s]
    print(f"{s:+.0f} A: Teff={b['Teff_K']} K, logg={b['logg_dex']:.1f}, "
          f"FeH={b['FeH_dex']:+.1f}")
