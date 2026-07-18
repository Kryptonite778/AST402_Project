"""
AST402 Mid-Term Project — Question 6
Fit the Sérsic profile to every available PHOENIX spectrum in the model grid.

This script:
1. Searches /content/phoenix_models recursively for PHOENIX HiRes FITS files.
2. Reads the common wavelength array.
3. Interpolates requested 250-K target temperatures when native 100-K models
   bracket the target (e.g. 5750 K from 5700 K and 5800 K).
4. Convolves each model to the observed HARPS resolution R = 115000.
5. Normalizes using the same continuum windows as Q2.
6. Fits the Sérsic profile over 4820–4900 A.
7. Stores A, lambda0, b, n, uncertainties, equivalent width, and reduced chi^2.
8. Creates the Q6(b) equivalent-width heat map at [Fe/H] = 0.0 when the
   available grid contains enough points.

Required:
    /content/phoenix_models/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits

Outputs:
    /content/Q6_model_sersic_fits.csv
    /content/Q6b_equivalent_width_heatmap.png   (when enough solar-metallicity models exist)
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.special import gamma
from scipy.interpolate import griddata


MODEL_ROOT = Path("/content/phoenix_models")
WAVE_FILE = MODEL_ROOT / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"

R_OBS = 115000.0
H_BETA = 4861.33

FIT_MIN = 4820.0
FIT_MAX = 4900.0

TARGET_TEFF = np.arange(5000, 7000 + 250, 250, dtype=int)
TARGET_LOGG = np.arange(3.5, 5.0 + 0.5, 0.5)
TARGET_FEH = np.arange(-0.5, 0.5 + 0.5, 0.5)

OBSERVED_EW = 13.5655  # Q5 numerical EW; update if your final Q5 value changes.


MODEL_PATTERN = re.compile(
    r"lte(?P<teff>\d{5})-(?P<logg>\d\.\d{2})(?P<feh>[+-]\d\.\d)"
    r"\.PHOENIX-ACES-AGSS-COND-2011-HiRes\.fits$"
)


def sersic_profile(wave, A, lambda0, b, n):
    """Sérsic-type absorption profile from the assignment."""
    return 1.0 - A * np.exp(-np.abs((wave - lambda0) / b) ** n)


def parse_model_metadata(path: Path):
    """Extract Teff, log g, and [Fe/H] from a PHOENIX filename."""
    match = MODEL_PATTERN.search(path.name)
    if match is None:
        return None

    return (
        int(match.group("teff")),
        float(match.group("logg")),
        float(match.group("feh")),
    )


def discover_native_models():
    """Return a mapping {(Teff, logg, FeH): path} for all available FITS models."""
    models = {}

    for path in MODEL_ROOT.rglob(
        "lte*.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
    ):
        metadata = parse_model_metadata(path)
        if metadata is not None:
            models[metadata] = path

    return models


def load_fits_1d(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return np.asarray(fits.getdata(path), dtype=float).squeeze()


def get_target_flux(
    native_models,
    target_teff,
    logg,
    feh,
):
    """
    Return a target-grid model.

    Exact native temperatures are used directly. A target midpoint such as
    5750 K is linearly interpolated from 5700 and 5800 K if both are available.
    """
    exact_key = (int(target_teff), float(logg), float(feh))
    if exact_key in native_models:
        return load_fits_1d(native_models[exact_key]), "exact"

    lower = (int(target_teff) // 100) * 100
    upper = lower + 100

    lower_key = (lower, float(logg), float(feh))
    upper_key = (upper, float(logg), float(feh))

    if lower_key not in native_models or upper_key not in native_models:
        return None, "missing"

    flux_low = load_fits_1d(native_models[lower_key])
    flux_high = load_fits_1d(native_models[upper_key])

    weight = (target_teff - lower) / (upper - lower)
    flux_target = flux_low + weight * (flux_high - flux_low)
    return flux_target, f"interpolated_{lower}_{upper}"


def prepare_normalized_profile(wave, flux):
    """Convolve, normalize, and return the 4820–4900 A fitting region."""
    region = (wave >= 4700.0) & (wave <= 5000.0)
    w = wave[region]
    f = flux[region]

    if w.size == 0:
        raise RuntimeError("No points found in 4700–5000 A.")

    delta_lambda = np.median(np.diff(w))
    sigma_lambda = H_BETA / (2.355 * R_OBS)
    sigma_pixels = sigma_lambda / delta_lambda
    f_convolved = gaussian_filter1d(
        f,
        sigma=sigma_pixels,
        mode="nearest",
    )

    continuum_mask = (
        ((w >= 4750.0) & (w <= 4810.0))
        | ((w >= 4920.0) & (w <= 4950.0))
    )

    coefficients = np.polyfit(
        w[continuum_mask],
        f_convolved[continuum_mask],
        deg=2,
    )
    continuum = np.polyval(coefficients, w)
    f_normalized = f_convolved / continuum

    fit_mask = (w >= FIT_MIN) & (w <= FIT_MAX)
    return w[fit_mask], f_normalized[fit_mask]


def fit_one_profile(wave, flux):
    """Fit the four Sérsic parameters and calculate derived quantities."""
    initial = [0.45, H_BETA, 7.0, 1.0]
    lower_bounds = [0.0, 4859.0, 0.2, 0.3]
    upper_bounds = [1.0, 4863.0, 30.0, 10.0]

    # Models are effectively noise-free. Use uniform sigma for fitting and
    # report residual RMS separately.
    sigma = np.ones_like(flux)

    popt, pcov = curve_fit(
        sersic_profile,
        wave,
        flux,
        p0=initial,
        sigma=sigma,
        absolute_sigma=False,
        bounds=(lower_bounds, upper_bounds),
        maxfev=50000,
    )

    perr = np.sqrt(np.diag(pcov))
    model = sersic_profile(wave, *popt)
    residual = flux - model

    A, lambda0, b, n = popt
    ew_analytic = 2.0 * A * b * gamma(1.0 + 1.0 / n)
    ew_numeric = np.trapezoid(1.0 - flux, wave)

    dof = len(wave) - 4
    chi2 = np.sum(residual**2)
    reduced_chi2 = chi2 / dof
    residual_rms = np.sqrt(np.mean(residual**2))

    return {
        "A": A,
        "lambda0_A": lambda0,
        "b_A": b,
        "n": n,
        "sigma_A": perr[0],
        "sigma_lambda0_A": perr[1],
        "sigma_b_A": perr[2],
        "sigma_n": perr[3],
        "EW_numeric_A": ew_numeric,
        "EW_analytic_A": ew_analytic,
        "reduced_chi2_unweighted": reduced_chi2,
        "residual_rms": residual_rms,
    }


def write_results_csv(rows, output_path):
    fieldnames = [
        "Teff_K",
        "logg_dex",
        "FeH_dex",
        "source",
        "A",
        "sigma_A",
        "lambda0_A",
        "sigma_lambda0_A",
        "b_A",
        "sigma_b_A",
        "n",
        "sigma_n",
        "EW_numeric_A",
        "EW_analytic_A",
        "reduced_chi2_unweighted",
        "residual_rms",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_heatmap(rows):
    """
    Make Q6(b) heat map at solar metallicity.

    The assignment asks for W_lambda as a function of Teff and log g and an
    overplotted observed equivalent-width contour.
    """
    solar_rows = [
        row for row in rows if np.isclose(row["FeH_dex"], 0.0)
    ]

    unique_teff = sorted({row["Teff_K"] for row in solar_rows})
    unique_logg = sorted({row["logg_dex"] for row in solar_rows})

    if len(unique_teff) < 2 or len(unique_logg) < 2:
        print(
            "Heat map not created: at least two temperatures and two gravities "
            "are required at [Fe/H] = 0.0."
        )
        return

    points = np.array(
        [[row["Teff_K"], row["logg_dex"]] for row in solar_rows],
        dtype=float,
    )
    values = np.array(
        [row["EW_numeric_A"] for row in solar_rows],
        dtype=float,
    )

    teff_grid = np.linspace(min(unique_teff), max(unique_teff), 250)
    logg_grid = np.linspace(min(unique_logg), max(unique_logg), 200)
    T, G = np.meshgrid(teff_grid, logg_grid)

    # Linear interpolation is appropriate only inside the convex hull.
    EW = griddata(points, values, (T, G), method="linear")

    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.pcolormesh(
        T,
        G,
        EW,
        shading="auto",
    )
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label(r"Numerical equivalent width $W_\lambda$ ($\AA$)")

    # The assignment says "overplot a horizontal line at the observed EW";
    # on a 2D Teff-log g map, the physically meaningful equivalent is the
    # iso-EW contour corresponding to the observed value.
    finite_ew = EW[np.isfinite(EW)]
    if finite_ew.size and finite_ew.min() <= OBSERVED_EW <= finite_ew.max():
        contour = ax.contour(
            T,
            G,
            EW,
            levels=[OBSERVED_EW],
            linewidths=2.0,
        )
        ax.clabel(
            contour,
            fmt={OBSERVED_EW: f"Observed EW = {OBSERVED_EW:.2f} A"},
        )
    else:
        print(
            "Observed EW lies outside the range represented by the currently "
            "available solar-metallicity grid; no iso-EW contour was drawn."
        )

    ax.scatter(
        points[:, 0],
        points[:, 1],
        marker="o",
        label="Available fitted models",
    )

    ax.set_xlabel(r"$T_{\rm eff}$ (K)")
    ax.set_ylabel(r"$\log g$ (dex)")
    ax.set_title(
        r"PHOENIX H$\beta$ Equivalent Width at [Fe/H] = 0.0"
    )
    ax.legend()

    fig.tight_layout()
    output = Path("/content/Q6b_equivalent_width_heatmap.png")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved heat map: {output}")


def main():
    if not WAVE_FILE.exists():
        raise FileNotFoundError(f"Missing wavelength file: {WAVE_FILE}")

    wave = load_fits_1d(WAVE_FILE)
    native_models = discover_native_models()

    print(f"Discovered {len(native_models)} native PHOENIX FITS models.")

    rows = []
    missing_count = 0

    for teff in TARGET_TEFF:
        for logg in TARGET_LOGG:
            for feh in TARGET_FEH:
                flux, source = get_target_flux(
                    native_models,
                    int(teff),
                    float(logg),
                    float(feh),
                )

                if flux is None:
                    missing_count += 1
                    continue

                if flux.shape != wave.shape:
                    print(
                        f"SKIP array mismatch: Teff={teff}, "
                        f"logg={logg:.1f}, FeH={feh:+.1f}"
                    )
                    continue

                w_fit, f_fit = prepare_normalized_profile(wave, flux)

                try:
                    fit = fit_one_profile(w_fit, f_fit)
                except Exception as exc:
                    print(
                        f"FIT FAILED: Teff={teff}, logg={logg:.1f}, "
                        f"FeH={feh:+.1f}: {exc}"
                    )
                    continue

                row = {
                    "Teff_K": int(teff),
                    "logg_dex": float(logg),
                    "FeH_dex": float(feh),
                    "source": source,
                    **fit,
                }
                rows.append(row)

                print(
                    f"FIT Teff={teff}, logg={logg:.1f}, FeH={feh:+.1f} "
                    f"EW={fit['EW_numeric_A']:.4f} A"
                )

    if not rows:
        raise RuntimeError(
            "No target-grid spectra could be constructed from the available files."
        )

    output_csv = Path("/content/Q6_model_sersic_fits.csv")
    write_results_csv(rows, output_csv)

    print()
    print(f"Successfully fitted {len(rows)} target-grid models.")
    print(f"Missing target-grid combinations: {missing_count}")
    print(f"Saved results table: {output_csv}")

    make_heatmap(rows)


if __name__ == "__main__":
    main()
