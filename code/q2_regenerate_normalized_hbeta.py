"""
AST402 Mid-Term Project — Question 2
Regenerate the normalized observed H-beta spectrum of 18 Sco (HD 146233).

Input:
    ADP.2014-10-07T08_35_47.250.fits

Outputs:
    HD146233_Hbeta_normalized.txt
    Q2a_radial_velocity_correction.png
    Q2b_normalized_Hbeta.png

Notes:
- The stellar radial velocity is taken as +11.764 km/s.
- The observed spectrum is never smoothed for fitting.
- Sigma clipping is applied only while identifying continuum pixels inside the
  assignment's continuum windows.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.stats import sigma_clip


FITS_FILE = Path("ADP.2014-10-07T08_35_47.250.fits")
C_KMS = 299792.458
RV_KMS = 11.764
H_BETA = 4861.33


def read_harps_spectrum(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} was not found. Upload it to the Colab /content folder."
        )

    with fits.open(path) as hdul:
        table = hdul[1].data
        wave = np.asarray(table["WAVE"][0], dtype=float)
        flux = np.asarray(table["FLUX"][0], dtype=float)

        err = None
        if "ERR" in hdul[1].columns.names:
            err_candidate = np.asarray(table["ERR"][0], dtype=float)
            if np.isfinite(err_candidate).any():
                err = err_candidate

    valid = np.isfinite(wave) & np.isfinite(flux) & (flux > 0)
    return wave[valid], flux[valid], None if err is None else err[valid]


def iterative_continuum_fit(wave, flux, mask, degree=2, iterations=5):
    """
    Fit a low-order polynomial to the assignment continuum windows while
    rejecting absorption-line pixels below the provisional continuum.
    """
    fit_mask = mask.copy()

    for _ in range(iterations):
        coeff = np.polyfit(wave[fit_mask], flux[fit_mask], degree)
        continuum = np.polyval(coeff, wave)

        ratio = flux / continuum
        clipped = sigma_clip(
            ratio[mask],
            sigma_lower=1.5,
            sigma_upper=3.0,
            maxiters=1,
        )

        new_fit_mask = np.zeros_like(mask)
        continuum_indices = np.where(mask)[0]
        new_fit_mask[continuum_indices[~clipped.mask]] = True

        if new_fit_mask.sum() < degree + 1:
            break
        fit_mask = new_fit_mask

    coeff = np.polyfit(wave[fit_mask], flux[fit_mask], degree)
    continuum = np.polyval(coeff, wave)
    return continuum, fit_mask


def main():
    wave_obs, flux, err = read_harps_spectrum(FITS_FILE)

    # Q2(a): stellar rest-frame correction.
    wave_rest = wave_obs / (1.0 + RV_KMS / C_KMS)

    # Q2(b): H-beta extraction.
    region = (wave_rest >= 4750.0) & (wave_rest <= 4950.0)
    w = wave_rest[region]
    f = flux[region]

    if err is not None:
        e = err[region]
    else:
        e = None

    continuum_windows = (
        ((w >= 4750.0) & (w <= 4810.0))
        | ((w >= 4920.0) & (w <= 4950.0))
    )

    continuum, accepted_continuum = iterative_continuum_fit(
        w, f, continuum_windows, degree=2
    )
    f_norm = f / continuum

    # Q2(c): use archive errors if valid; otherwise estimate from robust
    # continuum residuals after excluding absorption features.
    if e is not None and np.isfinite(e).any():
        sigma_norm = e / continuum
        uncertainty_method = "archive ERR extension"
    else:
        residuals = f_norm[accepted_continuum] - 1.0
        median = np.median(residuals)
        mad = np.median(np.abs(residuals - median))
        robust_sigma = 1.4826 * mad

        if not np.isfinite(robust_sigma) or robust_sigma <= 0:
            robust_sigma = np.std(residuals, ddof=1)

        sigma_norm = np.full_like(f_norm, robust_sigma)
        uncertainty_method = "robust RMS of accepted continuum pixels"

    # Locate the minimum only as a rough verification; fitting later uses
    # the original unsmoothed profile.
    core_window = (w >= 4859.0) & (w <= 4863.5)
    core_wave = w[core_window][np.argmin(f_norm[core_window])]

    # Save processed data.
    np.savetxt(
        "HD146233_Hbeta_normalized.txt",
        np.column_stack([w, f_norm, sigma_norm, continuum]),
        header="wave_rest_A normalized_flux normalized_sigma fitted_continuum",
        fmt="%.10e",
    )

    # Q2(a) figure.
    fig, ax = plt.subplots(figsize=(9, 5))
    before = (wave_obs >= 4859.0) & (wave_obs <= 4864.0)
    after = (wave_rest >= 4859.0) & (wave_rest <= 4864.0)

    ax.plot(
        wave_obs[before],
        flux[before] / np.median(flux[before]),
        linewidth=0.7,
        label="Observed wavelengths",
    )
    ax.plot(
        wave_rest[after],
        flux[after] / np.median(flux[after]),
        linewidth=0.7,
        label="Rest-frame wavelengths",
    )
    ax.axvline(H_BETA, linestyle="--", linewidth=1.1,
               label=r"H$\beta$ = 4861.33 $\AA$")
    ax.set_xlabel(r"Wavelength ($\AA$)")
    ax.set_ylabel("Locally scaled flux")
    ax.set_title("Radial-velocity correction for 18 Sco")
    ax.legend()
    fig.tight_layout()
    fig.savefig("Q2a_radial_velocity_correction.png", dpi=300,
                bbox_inches="tight")
    plt.show()

    # Q2(b) figure.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(w, f_norm, linewidth=0.7)
    ax.axhline(1.0, linestyle=":", linewidth=1.0)
    ax.axvline(H_BETA, linestyle="--", linewidth=1.0)
    ax.set_xlim(4750, 4950)
    ax.set_xlabel(r"Rest wavelength ($\AA$)")
    ax.set_ylabel(r"Normalized flux $F_\lambda/F_c$")
    ax.set_title(r"Continuum-normalized H$\beta$ profile of 18 Sco")
    fig.tight_layout()
    fig.savefig("Q2b_normalized_Hbeta.png", dpi=300,
                bbox_inches="tight")
    plt.show()

    print(f"Radial velocity used: {RV_KMS:.3f} km/s")
    print(f"Approximate corrected core: {core_wave:.3f} A")
    print(f"Uncertainty method: {uncertainty_method}")
    print(f"Estimated continuum SNR: {np.median(1.0 / sigma_norm):.1f}")
    print("Created HD146233_Hbeta_normalized.txt")


if __name__ == "__main__":
    main()
