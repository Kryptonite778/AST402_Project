"""
AST402 Mid-Term Project — Question 9

Uses the baseline best-fit parameters from Q8 to:
Q9(a) Estimate stellar radius and luminosity assuming M = 1 M_sun.
Q9(b) Plot the star on the approximate ZAMS H-R diagram supplied in the assignment.

Inputs
------
/content/Q8_continuum_systematics.csv

Outputs
-------
/content/Q9_radius_luminosity.txt
/content/Q9_HR_diagram.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


Q8_CSV = Path("/content/Q8_continuum_systematics.csv")

# Solar reference values
LOGG_SUN = 4.438
TEFF_SUN = 5778.0
MASS_SOLAR = 1.0

# Approximate ZAMS locus from the assignment
ZAMS_TEFF = np.array([7200, 6000, 5778, 5300, 5000], dtype=float)
ZAMS_LOG_L = np.array([0.8, 0.2, 0.0, -0.3, -0.5], dtype=float)
ZAMS_TYPES = ["F2 V", "G0 V", "G2 V (Sun)", "K1 V", "K5 V"]


def main():
    if not Q8_CSV.exists():
        raise FileNotFoundError(
            f"Missing {Q8_CSV}. Run q8_uncertainty_and_systematics.py first."
        )

    q8 = pd.read_csv(Q8_CSV)
    baseline = q8[np.isclose(q8["shift_A"], 0.0)].sort_values("chi2").iloc[0]

    teff = float(baseline["Teff_K"])
    logg = float(baseline["logg_dex"])

    # From g = GM/R^2, relative to the Sun:
    # R/Rsun = sqrt[(M/Msun) * (g_sun/g)]
    radius_solar = np.sqrt(
        MASS_SOLAR * 10.0 ** (LOGG_SUN - logg)
    )

    # From Stefan-Boltzmann law:
    # L/Lsun = (R/Rsun)^2 * (Teff/Teff_sun)^4
    luminosity_solar = (
        radius_solar**2 * (teff / TEFF_SUN) ** 4
    )
    log_luminosity = np.log10(luminosity_solar)
    log_teff = np.log10(teff)

    result_file = Path("/content/Q9_radius_luminosity.txt")
    with result_file.open("w", encoding="utf-8") as handle:
        handle.write("AST402 Question 9 Results\n")
        handle.write("==========================\n\n")
        handle.write(f"Adopted mass = {MASS_SOLAR:.2f} M_sun\n")
        handle.write(f"Teff = {teff:.1f} K\n")
        handle.write(f"log g = {logg:.3f} dex\n")
        handle.write(f"Radius = {radius_solar:.4f} R_sun\n")
        handle.write(f"Luminosity = {luminosity_solar:.4f} L_sun\n")
        handle.write(f"log10(L/L_sun) = {log_luminosity:.4f}\n")
        handle.write(f"log10(Teff/K) = {log_teff:.5f}\n")
        handle.write(
            "\nInterpretation should be treated as preliminary if Q8 was based "
            "on an incomplete PHOENIX grid.\n"
        )

    # H-R diagram
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        np.log10(ZAMS_TEFF),
        ZAMS_LOG_L,
        marker="o",
        label="Approximate ZAMS locus",
    )

    for x, y, label in zip(
        np.log10(ZAMS_TEFF), ZAMS_LOG_L, ZAMS_TYPES
    ):
        ax.annotate(
            label,
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    ax.scatter(
        log_teff,
        log_luminosity,
        s=100,
        marker="*",
        label="18 Sco (this work)",
        zorder=5,
    )
    ax.annotate(
        (
            f"18 Sco\n"
            f"Teff={teff:.0f} K\n"
            f"log L/Lsun={log_luminosity:.2f}"
        ),
        (log_teff, log_luminosity),
        xytext=(10, -45),
        textcoords="offset points",
    )

    # Conventional H-R diagrams have temperature decreasing to the right.
    ax.invert_xaxis()
    ax.set_xlabel(r"$\log_{10}(T_{\rm eff}/{\rm K})$")
    ax.set_ylabel(r"$\log_{10}(L/L_\odot)$")
    ax.set_title("H-R Diagram Position of 18 Sco")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    output_plot = Path("/content/Q9_HR_diagram.png")
    fig.savefig(output_plot, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Teff = {teff:.1f} K")
    print(f"log g = {logg:.3f}")
    print(f"Radius = {radius_solar:.4f} R_sun")
    print(f"Luminosity = {luminosity_solar:.4f} L_sun")
    print(f"Saved: {result_file}")
    print(f"Saved: {output_plot}")


if __name__ == "__main__":
    main()
