"""
AST402 Mid-Term Project — Question 4(a)
Plot normalized PHOENIX H-beta profiles for:
    Teff = 5500, 6000, 6500 K
    log g = 4.5
    [Fe/H] = 0.0

Required files in /content/phoenix_models/Z-0.0/:
    lte05500-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits
    lte06000-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits
    lte06500-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits

Also required:
    /content/phoenix_models/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits

Output:
    Q4a_Hbeta_temperature_comparison.png
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d


MODEL_DIR = Path("/content/phoenix_models")
WAVE_FILE = MODEL_DIR / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
METALLICITY_DIR = MODEL_DIR / "Z-0.0"

R_OBS = 115000.0
LAMBDA_C = 4861.33
TEMPERATURES = [5500, 6000, 6500]
LOGG = 4.5
FEH_FIELD = "-0.0"


def model_filename(teff: int) -> Path:
    return METALLICITY_DIR / (
        f"lte{teff:05d}-{LOGG:.2f}{FEH_FIELD}"
        ".PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
    )


def load_fits_1d(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing file:\n{path}\n"
            "Upload or move this PHOENIX model into the expected folder."
        )
    return np.asarray(fits.getdata(path), dtype=float).squeeze()


def prepare_profile(wave: np.ndarray, flux: np.ndarray):
    # Extract enough wavelength range for convolution and normalization.
    mask = (wave >= 4700.0) & (wave <= 5000.0)
    w = wave[mask]
    f = flux[mask]

    # Convolve PHOENIX model to HARPS resolution.
    delta_lambda = np.median(np.diff(w))
    sigma_lambda = LAMBDA_C / (2.355 * R_OBS)
    sigma_pixels = sigma_lambda / delta_lambda
    f_conv = gaussian_filter1d(f, sigma=sigma_pixels, mode="nearest")

    # Same continuum windows specified in Q2.
    cont_mask = (
        ((w >= 4750.0) & (w <= 4810.0))
        | ((w >= 4920.0) & (w <= 4950.0))
    )
    coeff = np.polyfit(w[cont_mask], f_conv[cont_mask], deg=2)
    continuum = np.polyval(coeff, w)
    f_norm = f_conv / continuum

    plot_mask = (w >= 4820.0) & (w <= 4900.0)
    return w[plot_mask], f_norm[plot_mask]


def main():
    wave = load_fits_1d(WAVE_FILE)

    fig, ax = plt.subplots(figsize=(10, 6))

    for teff in TEMPERATURES:
        flux = load_fits_1d(model_filename(teff))
        if flux.shape != wave.shape:
            raise ValueError(
                f"Array-length mismatch for Teff={teff} K."
            )

        w_plot, f_plot = prepare_profile(wave, flux)
        ax.plot(
            w_plot,
            f_plot,
            linewidth=1.1,
            label=fr"$T_{{\rm eff}}={teff}$ K",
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
        r"Temperature Dependence of PHOENIX H$\beta$ Profiles "
        r"($\log g=4.5$, [Fe/H] = 0.0)"
    )
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    output = Path("/content/Q4a_Hbeta_temperature_comparison.png")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved figure: {output}")


if __name__ == "__main__":
    main()
