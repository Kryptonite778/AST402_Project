"""
AST402 Mid-Term Project — Question 8

This script performs:
Q8(a) Formal 1-sigma intervals from the Q7 marginalized Delta-chi^2 = 1 curves.
Q8(b) Continuum-normalization systematics by repeating the grid search after
       shifting both continuum windows by -10 A and +10 A.
Q8(c) Literature comparison for 18 Sco (HD 146233).

IMPORTANT:
A scientifically final Q8 result requires the complete 108-point PHOENIX target
grid. With an incomplete grid, formal intervals may be unresolved and the best
fit may lie on a boundary. The script reports this honestly instead of inventing
uncertainties.

Inputs
------
/content/HD146233_Hbeta_normalized.txt
/content/ADP.2014-10-07T08_35_47.250.fits
/content/phoenix_models/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits
/content/phoenix_models/**/lte*.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits

Outputs
-------
/content/Q8_results.txt
/content/Q8_continuum_systematics.csv
/content/Q8_continuum_systematics.png
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d


OBSERVED_FITS = Path("/content/ADP.2014-10-07T08_35_47.250.fits")
MODEL_ROOT = Path("/content/phoenix_models")
WAVE_FILE = MODEL_ROOT / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"

C_KMS = 299792.458
RV_KMS = 11.764
R_OBS = 115000.0
H_BETA = 4861.33

FIT_MIN = 4820.0
FIT_MAX = 4900.0

TARGET_TEFF = np.arange(5000, 7000 + 250, 250, dtype=int)
TARGET_LOGG = np.arange(3.5, 5.0 + 0.5, 0.5)
TARGET_FEH = np.arange(-0.5, 0.5 + 0.5, 0.5)

# Literature values from Melendez et al. (2014), high-resolution differential analysis.
LIT_TEFF = 5823.0
LIT_LOGG = 4.45
LIT_FEH = 0.054

MODEL_PATTERN = re.compile(
    r"lte(?P<teff>\d{5})-(?P<logg>\d\.\d{2})(?P<feh>[+-]\d\.\d)"
    r"\.PHOENIX-ACES-AGSS-COND-2011-HiRes\.fits$"
)


def vacuum_to_air(wavelength_vacuum):
    wave = np.asarray(wavelength_vacuum, dtype=float)
    sigma2 = (1.0e4 / wave) ** 2
    n = (
        1.0
        + 0.0000834254
        + 0.02406147 / (130.0 - sigma2)
        + 0.00015998 / (38.9 - sigma2)
    )
    return wave / n


def parse_model_metadata(path):
    match = MODEL_PATTERN.search(path.name)
    if match is None:
        return None
    return (
        int(match.group("teff")),
        float(match.group("logg")),
        float(match.group("feh")),
    )


def discover_native_models():
    models = {}
    for path in MODEL_ROOT.rglob(
        "lte*.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
    ):
        metadata = parse_model_metadata(path)
        if metadata is not None:
            models[metadata] = path
    return models


def load_fits_1d(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return np.asarray(fits.getdata(path), dtype=float).squeeze()


def get_target_flux(native_models, target_teff, logg, feh):
    exact_key = (int(target_teff), float(logg), float(feh))
    if exact_key in native_models:
        return load_fits_1d(native_models[exact_key]), "exact"

    lower = (int(target_teff) // 100) * 100
    upper = lower + 100
    low_key = (lower, float(logg), float(feh))
    high_key = (upper, float(logg), float(feh))

    if low_key not in native_models or high_key not in native_models:
        return None, "missing"

    f_low = load_fits_1d(native_models[low_key])
    f_high = load_fits_1d(native_models[high_key])
    weight = (target_teff - lower) / (upper - lower)
    return f_low + weight * (f_high - f_low), f"interpolated_{lower}_{upper}"


def load_observed_raw():
    if not OBSERVED_FITS.exists():
        raise FileNotFoundError(f"Missing observed FITS file: {OBSERVED_FITS}")

    with fits.open(OBSERVED_FITS) as hdul:
        wave_obs = np.asarray(hdul[1].data["WAVE"][0], dtype=float)
        flux = np.asarray(hdul[1].data["FLUX"][0], dtype=float)

    valid = np.isfinite(wave_obs) & np.isfinite(flux) & (flux > 0)
    wave_obs = wave_obs[valid]
    flux = flux[valid]
    wave_rest = wave_obs / (1.0 + RV_KMS / C_KMS)
    return wave_rest, flux


def normalize_observed(wave_rest, flux, shift):
    region = (wave_rest >= 4730.0) & (wave_rest <= 4970.0)
    w = wave_rest[region]
    f = flux[region]

    left = (4750.0 + shift, 4810.0 + shift)
    right = (4920.0 + shift, 4950.0 + shift)

    cont_mask = (
        ((w >= left[0]) & (w <= left[1]))
        | ((w >= right[0]) & (w <= right[1]))
    )

    coeff = np.polyfit(w[cont_mask], f[cont_mask], deg=2)
    continuum = np.polyval(coeff, w)
    norm = f / continuum

    residuals = norm[cont_mask] - 1.0
    median = np.median(residuals)
    mad = np.median(np.abs(residuals - median))
    sigma = 1.4826 * mad
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = np.std(residuals, ddof=1)

    fit_mask = (w >= FIT_MIN) & (w <= FIT_MAX)
    return w[fit_mask], norm[fit_mask], np.full(np.sum(fit_mask), sigma)


def normalize_model(wave_vac, flux, shift):
    wave_air = vacuum_to_air(wave_vac)

    region = (wave_air >= 4700.0) & (wave_air <= 5000.0)
    w = wave_air[region]
    f = flux[region]

    delta_lambda = np.median(np.diff(w))
    sigma_lambda = H_BETA / (2.355 * R_OBS)
    sigma_pixels = sigma_lambda / delta_lambda
    f_conv = gaussian_filter1d(f, sigma=sigma_pixels, mode="nearest")

    left = (4750.0 + shift, 4810.0 + shift)
    right = (4920.0 + shift, 4950.0 + shift)

    cont_mask = (
        ((w >= left[0]) & (w <= left[1]))
        | ((w >= right[0]) & (w <= right[1]))
    )

    coeff = np.polyfit(w[cont_mask], f_conv[cont_mask], deg=2)
    continuum = np.polyval(coeff, w)
    norm = f_conv / continuum

    fit_mask = (w >= FIT_MIN) & (w <= FIT_MAX)
    return w[fit_mask], norm[fit_mask]


def chi2_grid(shift, native_models, wave_model, wave_obs_raw, flux_obs_raw):
    obs_wave, obs_flux, obs_sigma = normalize_observed(
        wave_obs_raw, flux_obs_raw, shift
    )

    rows = []

    for teff in TARGET_TEFF:
        for logg in TARGET_LOGG:
            for feh in TARGET_FEH:
                flux, source = get_target_flux(
                    native_models, int(teff), float(logg), float(feh)
                )
                if flux is None:
                    continue

                mw, mf = normalize_model(wave_model, flux, shift)
                interp = interp1d(
                    mw, mf, kind="linear", bounds_error=False, fill_value=np.nan
                )
                model_on_obs = interp(obs_wave)
                valid = np.isfinite(model_on_obs)

                residual = obs_flux[valid] - model_on_obs[valid]
                chi2 = np.sum((residual / obs_sigma[valid]) ** 2)

                rows.append(
                    {
                        "shift_A": shift,
                        "Teff_K": int(teff),
                        "logg_dex": float(logg),
                        "FeH_dex": float(feh),
                        "source": source,
                        "chi2": float(chi2),
                        "n_points": int(valid.sum()),
                    }
                )

    if not rows:
        raise RuntimeError(f"No models evaluated for shift {shift:+.0f} A.")

    best = min(rows, key=lambda row: row["chi2"])
    return rows, best


def marginalized_projection(rows, parameter):
    values = sorted({row[parameter] for row in rows})
    chi2_min = min(row["chi2"] for row in rows)

    projection = []
    for value in values:
        subset = [row for row in rows if np.isclose(row[parameter], value)]
        projection.append((value, min(row["chi2"] for row in subset) - chi2_min))

    return np.asarray(projection, dtype=float)


def crossing_interval(projection, level=1.0):
    """
    Find left/right linear-interpolated crossings of Delta-chi2 = level.

    Returns None if the projection does not bracket both crossings.
    """
    x = projection[:, 0]
    y = projection[:, 1]
    i_min = int(np.argmin(y))

    left_cross = None
    for i in range(i_min - 1, -1, -1):
        y1, y2 = y[i], y[i + 1]
        if (y1 - level) * (y2 - level) <= 0 and y1 != y2:
            left_cross = x[i] + (level - y1) * (x[i + 1] - x[i]) / (y2 - y1)
            break

    right_cross = None
    for i in range(i_min, len(x) - 1):
        y1, y2 = y[i], y[i + 1]
        if (y1 - level) * (y2 - level) <= 0 and y1 != y2:
            right_cross = x[i] + (level - y1) * (x[i + 1] - x[i]) / (y2 - y1)
            break

    if left_cross is None or right_cross is None:
        return None

    best_x = x[i_min]
    return best_x, best_x - left_cross, right_cross - best_x


def main():
    wave_obs_raw, flux_obs_raw = load_observed_raw()
    wave_model = load_fits_1d(WAVE_FILE)
    native_models = discover_native_models()

    print(f"Native PHOENIX files found: {len(native_models)}")

    all_rows = []
    best_by_shift = {}

    for shift in (-10.0, 0.0, 10.0):
        rows, best = chi2_grid(
            shift,
            native_models,
            wave_model,
            wave_obs_raw,
            flux_obs_raw,
        )
        all_rows.extend(rows)
        best_by_shift[shift] = best

        print()
        print(f"Continuum shift {shift:+.0f} A")
        print(f"Best Teff   = {best['Teff_K']} K")
        print(f"Best log g  = {best['logg_dex']:.1f}")
        print(f"Best [Fe/H] = {best['FeH_dex']:+.1f}")
        print(f"chi2        = {best['chi2']:.3f}")

    output_csv = Path("/content/Q8_continuum_systematics.csv")
    fields = [
        "shift_A",
        "Teff_K",
        "logg_dex",
        "FeH_dex",
        "source",
        "chi2",
        "n_points",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    baseline_rows = [row for row in all_rows if np.isclose(row["shift_A"], 0.0)]
    baseline_best = best_by_shift[0.0]

    intervals = {}
    for parameter in ("Teff_K", "logg_dex", "FeH_dex"):
        projection = marginalized_projection(baseline_rows, parameter)
        intervals[parameter] = crossing_interval(projection, level=1.0)

    minus = best_by_shift[-10.0]
    plus = best_by_shift[10.0]

    delta_teff_minus = minus["Teff_K"] - baseline_best["Teff_K"]
    delta_teff_plus = plus["Teff_K"] - baseline_best["Teff_K"]
    delta_logg_minus = minus["logg_dex"] - baseline_best["logg_dex"]
    delta_logg_plus = plus["logg_dex"] - baseline_best["logg_dex"]

    systematic_teff = max(abs(delta_teff_minus), abs(delta_teff_plus))
    systematic_logg = max(abs(delta_logg_minus), abs(delta_logg_plus))

    discrepancy_teff = (
        abs(baseline_best["Teff_K"] - LIT_TEFF) / LIT_TEFF * 100.0
    )

    result_file = Path("/content/Q8_results.txt")
    with result_file.open("w", encoding="utf-8") as handle:
        handle.write("AST402 Question 8 Results\n")
        handle.write("==========================\n\n")

        handle.write("Q8(a) Formal Delta-chi2 = 1 intervals\n")
        handle.write("------------------------------------\n")
        for parameter, interval in intervals.items():
            if interval is None:
                handle.write(
                    f"{parameter}: unresolved with the currently available grid\n"
                )
            else:
                best, minus_err, plus_err = interval
                handle.write(
                    f"{parameter}: {best:.6f} -{minus_err:.6f} +{plus_err:.6f}\n"
                )

        handle.write("\nQ8(b) Continuum normalization systematics\n")
        handle.write("------------------------------------------\n")
        for shift in (-10.0, 0.0, 10.0):
            best = best_by_shift[shift]
            handle.write(
                f"shift {shift:+.0f} A: Teff={best['Teff_K']} K, "
                f"logg={best['logg_dex']:.1f}, "
                f"FeH={best['FeH_dex']:+.1f}\n"
            )
        handle.write(
            f"Maximum |Delta Teff| = {systematic_teff:.1f} K\n"
        )
        handle.write(
            f"Maximum |Delta log g| = {systematic_logg:.3f} dex\n"
        )

        handle.write("\nQ8(c) Literature comparison\n")
        handle.write("---------------------------\n")
        handle.write(
            f"Literature: Teff={LIT_TEFF:.0f} K, "
            f"logg={LIT_LOGG:.2f}, FeH={LIT_FEH:+.3f}\n"
        )
        handle.write(
            f"This work (baseline grid point): "
            f"Teff={baseline_best['Teff_K']} K, "
            f"logg={baseline_best['logg_dex']:.1f}, "
            f"FeH={baseline_best['FeH_dex']:+.1f}\n"
        )
        handle.write(
            f"Fractional Teff discrepancy = {discrepancy_teff:.3f}%\n"
        )
        handle.write(
            "\nWARNING: results are preliminary unless all 108 target-grid "
            "models are available.\n"
        )

    # Plot the effect of continuum choice on best-fit parameters.
    shifts = np.array([-10.0, 0.0, 10.0])
    teffs = np.array([best_by_shift[s]["Teff_K"] for s in shifts])
    loggs = np.array([best_by_shift[s]["logg_dex"] for s in shifts])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(shifts, teffs, marker="o", label=r"$T_{\rm eff}$ (K)")
    ax.set_xlabel(r"Continuum-window shift ($\AA$)")
    ax.set_ylabel(r"Best-fit $T_{\rm eff}$ (K)")
    ax.set_title("Continuum-normalization systematic test")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    output_plot = Path("/content/Q8_continuum_systematics.png")
    fig.savefig(output_plot, dpi=300, bbox_inches="tight")
    plt.show()

    print()
    print(f"Saved: {output_csv}")
    print(f"Saved: {result_file}")
    print(f"Saved: {output_plot}")
    print()
    print(
        "Formal intervals may remain unresolved until the complete 108-point "
        "PHOENIX target grid is available."
    )


if __name__ == "__main__":
    main()
