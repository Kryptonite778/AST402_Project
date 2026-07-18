"""
AST402 Mid-Term Project — Question 4(c)

Compare PHOENIX H-beta-region spectra for:
    Teff = 5750 K
    log g = 4.5
    [Fe/H] = -0.5, 0.0, +0.5

Because 5750 K is not a native PHOENIX temperature in this archive,
each metallicity profile is linearly interpolated between 5700 K and 5800 K.

Required files:
    /content/phoenix_models/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits

    /content/phoenix_models/Z-0.5/
        lte05700-4.50-0.5.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits
        lte05800-4.50-0.5.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits

    /content/phoenix_models/Z-0.0/
        lte05700-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits
        lte05800-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits

    /content/phoenix_models/Z+0.5/
        lte05700-4.50+0.5.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits
        lte05800-4.50+0.5.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits

Output:
    /content/Q4c_Hbeta_metallicity_comparison.png
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d


MODEL_DIR = Path("/content/phoenix_models")
WAVE_FILE = MODEL_DIR / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"

R_OBS = 115000.0
H_BETA = 4861.33
LOGG = 4.5
TARGET_TEFF = 5750.0

METALLICITIES = [-0.5, 0.0, +0.5]


def load_fits_1d(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return np.asarray(fits.getdata(path), dtype=float).squeeze()


def metallicity_directory(feh: float) -> str:
    return f"Z{feh:+.1f}" if not np.isclose(feh, 0.0) else "Z-0.0"


def metallicity_filename_field(feh: float) -> str:
    if np.isclose(feh, 0.0):
        return "-0.0"
    return f"{feh:+.1f}"


def model_path(teff: int, feh: float) -> Path:
    folder = MODEL_DIR / metallicity_directory(feh)
    filename = (
        f"lte{teff:05d}-{LOGG:.2f}{metallicity_filename_field(feh)}"
        ".PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
    )
    return folder / filename


def interpolate_5750(flux_5700: np.ndarray, flux_5800: np.ndarray) -> np.ndarray:
    return 0.5 * (flux_5700 + flux_5800)


def prepare_profile(wave: np.ndarray, flux: np.ndarray):
    region = (wave >= 4700.0) & (wave <= 5000.0)
    w = wave[region]
    f = flux[region]

    delta_lambda = np.median(np.diff(w))
    sigma_lambda = H_BETA / (2.355 * R_OBS)
    sigma_pixels = sigma_lambda / delta_lambda
    f_convolved = gaussian_filter1d(f, sigma=sigma_pixels, mode="nearest")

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

    plot_mask = (w >= 4800.0) & (w <= 4900.0)
    return w[plot_mask], f_normalized[plot_mask]


def main() -> None:
    wave = load_fits_1d(WAVE_FILE)

    fig, ax = plt.subplots(figsize=(10, 6))

    for feh in METALLICITIES:
        flux_5700 = load_fits_1d(model_path(5700, feh))
        flux_5800 = load_fits_1d(model_path(5800, feh))

        if not (wave.shape == flux_5700.shape == flux_5800.shape):
            raise ValueError(f"Array-size mismatch for [Fe/H] = {feh:+.1f}")

        flux_5750 = interpolate_5750(flux_5700, flux_5800)
        w_plot, f_plot = prepare_profile(wave, flux_5750)

        ax.plot(
            w_plot,
            f_plot,
            linewidth=1.0,
            label=fr"[Fe/H] = {feh:+.1f}",
        )

    ax.axvline(
        H_BETA,
        linestyle="--",
        linewidth=1.0,
        label=r"H$\beta$ = 4861.33 $\AA$",
    )
    ax.axhline(1.0, linestyle=":", linewidth=1.0)

    ax.set_xlabel(r"Wavelength ($\AA$)")
    ax.set_ylabel(r"Normalized flux $F_\lambda/F_c$")
    ax.set_title(
        r"Metallicity Dependence of the PHOENIX H$\beta$ Region "
        r"($T_{\rm eff}=5750$ K, $\log g=4.5$)"
    )
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    output = Path("/content/Q4c_Hbeta_metallicity_comparison.png")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved figure: {output}")


if __name__ == "__main__":
    main()
