"""
AST402 Mid-Term Project — Question 4(b)

Compare normalized PHOENIX H-beta profiles at fixed:
    Teff = 6000 K
    [Fe/H] = 0.0

for:
    log g = 3.5, 4.0, 4.5

Required files:
    /content/phoenix_models/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits

    /content/phoenix_models/Z-0.0/
        lte06000-3.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits
        lte06000-4.00-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits
        lte06000-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits

Output:
    /content/Q4b_Hbeta_gravity_comparison.png
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d


MODEL_DIR = Path("/content/phoenix_models")
WAVE_FILE = MODEL_DIR / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
METALLICITY_DIR = MODEL_DIR / "Z-0.0"

TEFF = 6000
GRAVITIES = [3.5, 4.0, 4.5]
R_OBS = 115000.0
H_BETA = 4861.33


def load_fits_1d(path: Path) -> np.ndarray:
    """Load a one-dimensional FITS array."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return np.asarray(fits.getdata(path), dtype=float).squeeze()


def model_path(logg: float) -> Path:
    """Construct the filename for one solar-metallicity PHOENIX model."""
    filename = (
        f"lte{TEFF:05d}-{logg:.2f}-0.0"
        ".PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
    )
    return METALLICITY_DIR / filename


def prepare_profile(
    wave: np.ndarray,
    flux: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract, convolve, and normalize one PHOENIX H-beta profile.
    """
    region = (wave >= 4700.0) & (wave <= 5000.0)
    w = wave[region]
    f = flux[region]

    if w.size == 0:
        raise RuntimeError("No model samples found between 4700 and 5000 A.")

    # Convolution to the HARPS instrumental resolution.
    delta_lambda = np.median(np.diff(w))
    sigma_lambda = H_BETA / (2.355 * R_OBS)
    sigma_pixels = sigma_lambda / delta_lambda
    f_convolved = gaussian_filter1d(
        f,
        sigma=sigma_pixels,
        mode="nearest",
    )

    # Use the same continuum windows as Question 2.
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

    plot_mask = (w >= 4820.0) & (w <= 4900.0)
    return w[plot_mask], f_normalized[plot_mask]


def main() -> None:
    wave = load_fits_1d(WAVE_FILE)

    fig, ax = plt.subplots(figsize=(10, 6))

    for logg in GRAVITIES:
        flux = load_fits_1d(model_path(logg))

        if flux.shape != wave.shape:
            raise ValueError(
                f"Wavelength/flux array mismatch for log g = {logg:.1f}."
            )

        w_plot, f_plot = prepare_profile(wave, flux)

        ax.plot(
            w_plot,
            f_plot,
            linewidth=1.0,
            label=fr"$\log g={logg:.1f}$",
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
        r"Surface-Gravity Dependence of PHOENIX H$\beta$ Profiles "
        r"($T_{\rm eff}=6000$ K, [Fe/H] = 0.0)"
    )
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    output = Path("/content/Q4b_Hbeta_gravity_comparison.png")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved figure: {output}")


if __name__ == "__main__":
    main()
