"""
AST402 Mid-Term Project — Question 3(b)
Prepare one representative PHOENIX model at:
    Teff = 5750 K, log g = 4.5, [Fe/H] = 0.0

Because the PHOENIX archive is sampled at 100 K, this script linearly
interpolates between the 5700 K and 5800 K native spectra.

Input files expected in the current Colab working directory:
    phoenix_models/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits
    phoenix_models/Z-0.0/lte05700-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits
    phoenix_models/Z-0.0/lte05800-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits

Outputs:
    Q3b_representative_model_5750K.png
    PHOENIX_5750_4.5_0.0_Hbeta_prepared.txt
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
MODEL_DIR = Path("phoenix_models")
WAVE_FILE = MODEL_DIR / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"

MODEL_5700 = (
    MODEL_DIR
    / "Z-0.0"
    / "lte05700-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
)
MODEL_5800 = (
    MODEL_DIR
    / "Z-0.0"
    / "lte05800-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
)

R_OBS = 115000.0
LAMBDA_C = 4861.33
TARGET_TEFF = 5750.0


def load_1d_fits(path: Path) -> np.ndarray:
    """Load a one-dimensional FITS array."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return np.asarray(fits.getdata(path), dtype=float).squeeze()


def linear_temperature_interpolation(
    flux_low: np.ndarray,
    flux_high: np.ndarray,
    teff_low: float,
    teff_high: float,
    teff_target: float,
) -> np.ndarray:
    """Linearly interpolate flux between two effective temperatures."""
    weight = (teff_target - teff_low) / (teff_high - teff_low)
    return flux_low + weight * (flux_high - flux_low)


def normalize_local_continuum(
    wave: np.ndarray,
    flux: np.ndarray,
    degree: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit the same continuum windows specified in Q2:
        4750–4810 A and 4920–4950 A
    """
    continuum_mask = (
        ((wave >= 4750.0) & (wave <= 4810.0))
        | ((wave >= 4920.0) & (wave <= 4950.0))
    )

    if continuum_mask.sum() < degree + 1:
        raise RuntimeError("Not enough points in the continuum windows.")

    coefficients = np.polyfit(
        wave[continuum_mask],
        flux[continuum_mask],
        deg=degree,
    )
    continuum = np.polyval(coefficients, wave)
    normalized_flux = flux / continuum
    return normalized_flux, continuum


def main() -> None:
    # 1. Load wavelength array and the two bracketing model spectra.
    wave = load_1d_fits(WAVE_FILE)
    flux_5700 = load_1d_fits(MODEL_5700)
    flux_5800 = load_1d_fits(MODEL_5800)

    if not (wave.shape == flux_5700.shape == flux_5800.shape):
        raise ValueError("Wavelength and flux arrays do not have matching shapes.")

    # 2. Interpolate the requested 5750 K spectrum.
    flux_5750 = linear_temperature_interpolation(
        flux_low=flux_5700,
        flux_high=flux_5800,
        teff_low=5700.0,
        teff_high=5800.0,
        teff_target=TARGET_TEFF,
    )

    # 3. Extract 4700–5000 A before convolution.
    region = (wave >= 4700.0) & (wave <= 5000.0)
    w = wave[region]
    f = flux_5750[region]

    if w.size == 0:
        raise RuntimeError("No wavelengths found in the 4700–5000 A interval.")

    # 4. Convolve from PHOENIX high resolution to HARPS R = 115,000.
    #
    # The assignment specifies:
    #     sigma_lambda = lambda / (2.355 R)
    #
    # Over the narrow H-beta region we use lambda_c = 4861.33 A.
    delta_lambda = np.median(np.diff(w))
    sigma_lambda = LAMBDA_C / (2.355 * R_OBS)
    sigma_pixels = sigma_lambda / delta_lambda

    flux_convolved = gaussian_filter1d(
        f,
        sigma=sigma_pixels,
        mode="nearest",
    )

    # 5. Normalize with the same local continuum windows as Q2.
    flux_normalized, continuum = normalize_local_continuum(
        w,
        flux_convolved,
        degree=2,
    )

    # Save the prepared representative model.
    output_table = Path("PHOENIX_5750_4.5_0.0_Hbeta_prepared.txt")
    np.savetxt(
        output_table,
        np.column_stack(
            [w, f, flux_convolved, continuum, flux_normalized]
        ),
        header=(
            "wavelength_A interpolated_flux convolved_flux "
            "continuum normalized_flux"
        ),
        fmt="%.10e",
    )

    # Plot the normalized H-beta profile.
    plot_mask = (w >= 4820.0) & (w <= 4900.0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        w[plot_mask],
        flux_normalized[plot_mask],
        linewidth=1.0,
        label=(
            r"PHOENIX: $T_{\rm eff}=5750$ K, "
            r"$\log g=4.5$, [Fe/H] = 0.0"
        ),
    )
    ax.axvline(
        LAMBDA_C,
        linestyle="--",
        linewidth=1.0,
        label=r"H$\beta$ = 4861.33 $\AA$",
    )
    ax.axhline(1.0, linestyle=":", linewidth=1.0)

    ax.set_xlabel(r"Wavelength ($\AA$)")
    ax.set_ylabel(r"Normalized flux $F_\lambda/F_c$")
    ax.set_title(
        r"Representative PHOENIX H$\beta$ Model Convolved to HARPS Resolution"
    )
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    output_figure = Path("Q3b_representative_model_5750K.png")
    fig.savefig(output_figure, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Median wavelength step: {delta_lambda:.5f} A")
    print(f"Gaussian sigma_lambda: {sigma_lambda:.6f} A")
    print(f"Gaussian sigma in pixels: {sigma_pixels:.3f}")
    print(f"Saved table: {output_table.resolve()}")
    print(f"Saved figure: {output_figure.resolve()}")


if __name__ == "__main__":
    main()
