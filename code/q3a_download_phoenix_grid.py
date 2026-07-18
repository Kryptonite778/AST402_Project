"""
AST402 Mid-Term Project — Question 3(a)
Prepare and download the PHOENIX–ACES high-resolution model grid.

IMPORTANT ARCHIVE DETAIL
------------------------
The official PHOENIX HiResFITS archive is sampled at 100 K in this temperature
range, whereas the assignment requests a 250 K grid. Therefore, temperatures
such as 5250 K and 5750 K do not exist as individual archive FITS files.

This script:
1. Defines the 108 requested target grid points.
2. Downloads exact native models where they exist.
3. Downloads the two neighbouring 100-K native models for every 250-K midpoint.
4. Writes a manifest showing which target spectra must later be linearly
   interpolated in temperature.

Run examples
------------
List the required files without downloading:
    python q3a_download_phoenix_grid.py --dry-run

Download only the models needed for the representative 5750 K, log g=4.5,
[Fe/H]=0.0 spectrum:
    python q3a_download_phoenix_grid.py --representative

Download the complete set of native/bracketing files:
    python q3a_download_phoenix_grid.py --download-all
"""

from __future__ import annotations

import argparse
import csv
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


BASE_URL = (
    "https://phoenix.astro.physik.uni-goettingen.de/data/HiResFITS/"
)
MODEL_ROOT = BASE_URL + "PHOENIX-ACES-AGSS-COND-2011"
WAVE_FILENAME = "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"

TARGET_TEFF = np.arange(5000, 7000 + 250, 250, dtype=int)
TARGET_LOGG = np.arange(3.5, 5.0 + 0.5, 0.5)
TARGET_FEH = np.arange(-0.5, 0.5 + 0.5, 0.5)

# The archive's native temperature spacing in this regime.
NATIVE_TEFF_STEP = 100


def metallicity_directory(feh: float) -> str:
    """Return the archive directory name, e.g. Z-0.5, Z-0.0, or Z+0.5."""
    return f"Z{feh:+.1f}"


def metallicity_filename_field(feh: float) -> str:
    """
    Return the metallicity field used in PHOENIX filenames.

    Examples
    --------
    [Fe/H] = -0.5 -> -0.5
    [Fe/H] =  0.0 -> -0.0   (official archive convention)
    [Fe/H] = +0.5 -> +0.5
    """
    if np.isclose(feh, 0.0):
        return "-0.0"
    return f"{feh:+.1f}"


def model_filename(teff: int, logg: float, feh: float) -> str:
    """Construct an official PHOENIX–ACES HiResFITS filename."""
    return (
        f"lte{teff:05d}-{logg:.2f}{metallicity_filename_field(feh)}"
        ".PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
    )


def model_url(teff: int, logg: float, feh: float) -> str:
    """Construct the full official archive URL for one native model."""
    directory = metallicity_directory(feh)
    return f"{MODEL_ROOT}/{directory}/{model_filename(teff, logg, feh)}"


def bracketing_native_temperatures(target_teff: int) -> tuple[int, int]:
    """
    Return native 100-K temperatures surrounding a requested target value.

    Exact native points return the same temperature twice.
    """
    lower = (target_teff // NATIVE_TEFF_STEP) * NATIVE_TEFF_STEP
    if target_teff % NATIVE_TEFF_STEP == 0:
        return lower, lower
    return lower, lower + NATIVE_TEFF_STEP


def download_file(url: str, destination: Path) -> None:
    """Download one file unless it already exists."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        print(f"SKIP: {destination.name} already exists")
        return

    print(f"GET : {url}")
    try:
        urllib.request.urlretrieve(url, destination)
    except (urllib.error.HTTPError, urllib.error.URLError) as exc:
        if destination.exists():
            destination.unlink()
        raise RuntimeError(f"Download failed for {url}: {exc}") from exc

    print(f"SAVED: {destination}")


def create_manifest(output_csv: Path) -> set[tuple[int, float, float]]:
    """
    Write the requested 108-point target grid and return the unique native
    archive models required to represent it.
    """
    native_models: set[tuple[int, float, float]] = set()

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "target_teff_K",
                "logg_dex",
                "feh_dex",
                "native_teff_low_K",
                "native_teff_high_K",
                "interpolation_required",
            ]
        )

        for teff in TARGET_TEFF:
            low, high = bracketing_native_temperatures(int(teff))
            interpolation_required = low != high

            for logg in TARGET_LOGG:
                for feh in TARGET_FEH:
                    writer.writerow(
                        [
                            int(teff),
                            f"{logg:.1f}",
                            f"{feh:+.1f}",
                            low,
                            high,
                            interpolation_required,
                        ]
                    )
                    native_models.add((low, float(logg), float(feh)))
                    native_models.add((high, float(logg), float(feh)))

    return native_models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("phoenix_models"),
        help="Directory for downloaded FITS files.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Create the manifest and print counts without downloading.",
    )
    mode.add_argument(
        "--representative",
        action="store_true",
        help="Download only the wavelength file and the two models bracketing "
             "5750 K at log g=4.5 and [Fe/H]=0.0.",
    )
    mode.add_argument(
        "--download-all",
        action="store_true",
        help="Download every unique native/bracketing spectrum.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "phoenix_target_grid_manifest.csv"
    native_models = create_manifest(manifest)

    requested_count = (
        len(TARGET_TEFF) * len(TARGET_LOGG) * len(TARGET_FEH)
    )

    print(f"Requested target temperatures: {len(TARGET_TEFF)}")
    print(f"Requested gravities:          {len(TARGET_LOGG)}")
    print(f"Requested metallicities:      {len(TARGET_FEH)}")
    print(f"Requested target grid points: {requested_count}")
    print(f"Unique native FITS spectra needed: {len(native_models)}")
    print(f"Manifest: {manifest}")

    if args.dry_run or not (args.representative or args.download_all):
        return

    wave_url = BASE_URL + WAVE_FILENAME
    download_file(wave_url, args.output_dir / WAVE_FILENAME)

    if args.representative:
        selected = {
            (5700, 4.5, 0.0),
            (5800, 4.5, 0.0),
        }
    else:
        selected = native_models

    for teff, logg, feh in sorted(selected):
        destination = (
            args.output_dir
            / metallicity_directory(feh)
            / model_filename(teff, logg, feh)
        )
        download_file(model_url(teff, logg, feh), destination)


if __name__ == "__main__":
    main()
