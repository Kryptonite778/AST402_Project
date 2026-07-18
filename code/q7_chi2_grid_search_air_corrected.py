"""
AST402 Mid-Term Project — Question 7
Direct chi-squared comparison between the observed normalized H-beta profile
and every available PHOENIX target-grid spectrum.

Inputs
------
/content/HD146233_Hbeta_normalized.txt
/content/phoenix_models/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits
/content/phoenix_models/**/lte*.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits

Outputs
-------
/content/Q7_chi2_results.csv
/content/Q7_best_fit_overlay.png
/content/Q7_Teff_chi2.png
/content/Q7_logg_chi2.png
/content/Q7_feh_chi2.png
/content/Q7_refined_parameters.txt

Important
---------
This script works with every target-grid model that can be built from the files
currently available in /content/phoenix_models. A complete assignment result
requires the full 108-point grid.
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


OBSERVED_FILE = Path("/content/HD146233_Hbeta_normalized.txt")
MODEL_ROOT = Path("/content/phoenix_models")
WAVE_FILE = MODEL_ROOT / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"

R_OBS = 115000.0
H_BETA = 4861.33
FIT_MIN = 4820.0
FIT_MAX = 4900.0

TARGET_TEFF = np.arange(5000, 7000 + 250, 250, dtype=int)
TARGET_LOGG = np.arange(3.5, 5.0 + 0.5, 0.5)
TARGET_FEH = np.arange(-0.5, 0.5 + 0.5, 0.5)

MODEL_PATTERN = re.compile(
    r"lte(?P<teff>\d{5})-(?P<logg>\d\.\d{2})(?P<feh>[+-]\d\.\d)"
    r"\.PHOENIX-ACES-AGSS-COND-2011-HiRes\.fits$"
)



def vacuum_to_air(wavelength_vacuum):
    """
    Convert vacuum wavelengths in Angstrom to standard dry-air wavelengths.

    PHOENIX HiResFITS wavelengths are vacuum wavelengths, while the assignment
    and the HARPS H-beta wavelength scale use the air value 4861.33 A.
    Formula valid in the optical (Morton/Edlen-style refractive index).
    """
    wave = np.asarray(wavelength_vacuum, dtype=float)
    sigma2 = (1.0e4 / wave) ** 2
    refractive_index = (
        1.0
        + 0.0000834254
        + 0.02406147 / (130.0 - sigma2)
        + 0.00015998 / (38.9 - sigma2)
    )
    return wave / refractive_index

def parse_model_metadata(path: Path):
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


def load_fits_1d(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return np.asarray(fits.getdata(path), dtype=float).squeeze()


def get_target_flux(native_models, target_teff, logg, feh):
    exact_key = (int(target_teff), float(logg), float(feh))
    if exact_key in native_models:
        return load_fits_1d(native_models[exact_key]), "exact"

    lower = (int(target_teff) // 100) * 100
    upper = lower + 100

    lower_key = (lower, float(logg), float(feh))
    upper_key = (upper, float(logg), float(feh))

    if lower_key not in native_models or upper_key not in native_models:
        return None, "missing"

    f_low = load_fits_1d(native_models[lower_key])
    f_high = load_fits_1d(native_models[upper_key])
    weight = (target_teff - lower) / (upper - lower)

    return f_low + weight * (f_high - f_low), f"interpolated_{lower}_{upper}"


def prepare_model_profile(wave, flux):
    # PHOENIX wavelengths are in vacuum. Convert them to air wavelengths
    # before comparing with the HARPS spectrum and the assignment's
    # H-beta reference wavelength of 4861.33 A.
    wave_air = vacuum_to_air(wave)

    region = (wave_air >= 4700.0) & (wave_air <= 5000.0)
    w = wave_air[region]
    f = flux[region]

    delta_lambda = np.median(np.diff(w))
    sigma_lambda = H_BETA / (2.355 * R_OBS)
    sigma_pixels = sigma_lambda / delta_lambda

    f_conv = gaussian_filter1d(f, sigma=sigma_pixels, mode="nearest")

    continuum_mask = (
        ((w >= 4750.0) & (w <= 4810.0))
        | ((w >= 4920.0) & (w <= 4950.0))
    )
    coeff = np.polyfit(w[continuum_mask], f_conv[continuum_mask], deg=2)
    continuum = np.polyval(coeff, w)
    f_norm = f_conv / continuum

    fit_mask = (w >= FIT_MIN) & (w <= FIT_MAX)
    return w[fit_mask], f_norm[fit_mask]


def load_observed_profile():
    if not OBSERVED_FILE.exists():
        raise FileNotFoundError(f"Missing observed file: {OBSERVED_FILE}")

    data = np.loadtxt(OBSERVED_FILE)
    wave = data[:, 0]
    flux = data[:, 1]
    sigma = data[:, 2]

    mask = (
        (wave >= FIT_MIN)
        & (wave <= FIT_MAX)
        & np.isfinite(wave)
        & np.isfinite(flux)
        & np.isfinite(sigma)
        & (sigma > 0)
    )
    return wave[mask], flux[mask], sigma[mask]


def compute_chi2(obs_wave, obs_flux, obs_sigma, model_wave, model_flux):
    interpolator = interp1d(
        model_wave,
        model_flux,
        kind="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    model_on_obs = interpolator(obs_wave)

    valid = np.isfinite(model_on_obs)
    if valid.sum() < 10:
        raise RuntimeError("Too few overlapping model/observed wavelength points.")

    residual = obs_flux[valid] - model_on_obs[valid]
    chi2 = np.sum((residual / obs_sigma[valid]) ** 2)
    dof = valid.sum()
    reduced_chi2 = chi2 / dof

    return chi2, reduced_chi2, model_on_obs, valid


def write_csv(rows, path):
    fieldnames = [
        "Teff_K",
        "logg_dex",
        "FeH_dex",
        "source",
        "chi2",
        "reduced_chi2",
        "n_points",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_best_fit_plot(obs_wave, obs_flux, obs_sigma, best_model, best_row):
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    ax1.plot(obs_wave, obs_flux, linewidth=0.7, label="Observed 18 Sco")
    ax1.plot(
        obs_wave,
        best_model,
        linewidth=1.2,
        label=(
            f"Best PHOENIX: Teff={best_row['Teff_K']} K, "
            f"log g={best_row['logg_dex']:.1f}, "
            f"[Fe/H]={best_row['FeH_dex']:+.1f}"
        ),
    )
    ax1.axvline(H_BETA, linestyle="--", linewidth=1.0)
    ax1.set_ylabel(r"Normalized flux $F_\lambda/F_c$")
    ax1.legend()

    residual = obs_flux - best_model
    ax2.plot(obs_wave, residual, linewidth=0.7)
    ax2.axhline(0.0, linestyle="--", linewidth=1.0)
    ax2.set_xlabel(r"Wavelength ($\AA$)")
    ax2.set_ylabel("Residual")

    fig.tight_layout()
    output = Path("/content/Q7_best_fit_overlay.png")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved: {output}")


def marginalized_projection(rows, parameter):
    values = sorted({row[parameter] for row in rows})
    projected = []

    for value in values:
        subset = [row for row in rows if np.isclose(row[parameter], value)]
        projected.append((value, min(row["chi2"] for row in subset)))

    projected.sort(key=lambda pair: pair[0])
    return np.array(projected, dtype=float)


def plot_projection(rows, parameter, xlabel, filename):
    projection = marginalized_projection(rows, parameter)
    chi2_min = min(row["chi2"] for row in rows)
    delta = projection[:, 1] - chi2_min

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(projection[:, 0], delta, marker="o")
    ax.axhline(1.0, linestyle="--", linewidth=1.0, label=r"$\Delta\chi^2=1$")
    ax.axhline(4.0, linestyle=":", linewidth=1.0, label=r"$\Delta\chi^2=4$")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\Delta\chi^2$")
    ax.set_title(f"Marginalized chi-squared projection: {xlabel}")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    output = Path(f"/content/{filename}")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved: {output}")

    return projection


def quadratic_refinement(projection, parameter_name):
    """
    Fit a quadratic to up to five points nearest the projected minimum.

    Returns None if fewer than three distinct values are available.
    """
    if len(projection) < 3:
        return None

    min_index = int(np.argmin(projection[:, 1]))
    order = np.argsort(np.abs(np.arange(len(projection)) - min_index))
    selected_indices = np.sort(order[: min(5, len(projection))])

    x = projection[selected_indices, 0]
    y = projection[selected_indices, 1]

    coeff = np.polyfit(x, y, deg=2)
    a, b, _ = coeff

    if a <= 0:
        return None

    minimum = -b / (2.0 * a)

    return {
        "parameter": parameter_name,
        "minimum": minimum,
        "coefficients": coeff,
        "n_points": len(x),
    }


def main():
    obs_wave, obs_flux, obs_sigma = load_observed_profile()
    wave = load_fits_1d(WAVE_FILE)
    native_models = discover_native_models()

    print(f"Observed fitting pixels: {len(obs_wave)}")
    print(f"Native PHOENIX files discovered: {len(native_models)}")

    rows = []
    model_cache = {}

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
                    continue

                model_wave, model_flux = prepare_model_profile(wave, flux)
                chi2, redchi2, model_on_obs, valid = compute_chi2(
                    obs_wave,
                    obs_flux,
                    obs_sigma,
                    model_wave,
                    model_flux,
                )

                row = {
                    "Teff_K": int(teff),
                    "logg_dex": float(logg),
                    "FeH_dex": float(feh),
                    "source": source,
                    "chi2": float(chi2),
                    "reduced_chi2": float(redchi2),
                    "n_points": int(valid.sum()),
                }
                rows.append(row)
                model_cache[(int(teff), float(logg), float(feh))] = model_on_obs

                print(
                    f"Teff={teff}, logg={logg:.1f}, FeH={feh:+.1f}, "
                    f"chi2={chi2:.3f}, redchi2={redchi2:.3f}"
                )

    if not rows:
        raise RuntimeError("No PHOENIX models could be evaluated.")

    output_csv = Path("/content/Q7_chi2_results.csv")
    write_csv(rows, output_csv)

    best_row = min(rows, key=lambda row: row["chi2"])
    best_key = (
        best_row["Teff_K"],
        best_row["logg_dex"],
        best_row["FeH_dex"],
    )
    best_model = model_cache[best_key]

    print()
    print("Best available grid point")
    print("-------------------------")
    print(f"Teff   = {best_row['Teff_K']} K")
    print(f"log g  = {best_row['logg_dex']:.1f} dex")
    print(f"[Fe/H] = {best_row['FeH_dex']:+.1f} dex")
    print(f"chi2   = {best_row['chi2']:.3f}")
    print(f"reduced chi2 = {best_row['reduced_chi2']:.3f}")
    print(f"Saved table: {output_csv}")

    make_best_fit_plot(
        obs_wave,
        obs_flux,
        obs_sigma,
        best_model,
        best_row,
    )

    teff_projection = plot_projection(
        rows,
        "Teff_K",
        r"$T_{\rm eff}$ (K)",
        "Q7_Teff_chi2.png",
    )
    logg_projection = plot_projection(
        rows,
        "logg_dex",
        r"$\log g$ (dex)",
        "Q7_logg_chi2.png",
    )
    feh_projection = plot_projection(
        rows,
        "FeH_dex",
        r"[Fe/H] (dex)",
        "Q7_feh_chi2.png",
    )

    refinements = [
        quadratic_refinement(teff_projection, "Teff_K"),
        quadratic_refinement(logg_projection, "logg_dex"),
        quadratic_refinement(feh_projection, "FeH_dex"),
    ]

    refinement_file = Path("/content/Q7_refined_parameters.txt")
    with refinement_file.open("w", encoding="utf-8") as handle:
        handle.write("Q7(c) quadratic refinements\n")
        handle.write("===========================\n\n")
        for result in refinements:
            if result is None:
                handle.write(
                    "Refinement unavailable: fewer than three distinct "
                    "projected grid values or non-convex quadratic.\n"
                )
            else:
                handle.write(
                    f"{result['parameter']}: {result['minimum']:.6f} "
                    f"(fit using {result['n_points']} projected values)\n"
                )

    print(f"Saved refinement summary: {refinement_file}")
    print()
    print(
        f"Evaluated {len(rows)} of the required 108 target-grid points. "
        "The projections and refinements are preliminary unless the full grid "
        "is available."
    )


if __name__ == "__main__":
    main()
