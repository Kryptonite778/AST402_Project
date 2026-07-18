# AST402 Mid-Term Project Submission Package

## Final report

- `AST402_Midterm_Report_18Sco.pdf` — compiled 15-page report.
- `main.tex` — main LaTeX source.
- `metadata.tex` — edit **only this file** to enter the student's name, ID, date, or a different Google Colab URL.
- `references.bib` — bibliography.
- `figures/` — all figures used in the report.

The report includes a title-page Google Colab section and a reproducibility section. The current notebook URL is:

`https://colab.research.google.com/drive/1A1FTPH5elxZqnU2K5eQOon3xSAD_aLEpf`

Before submission, open Google Colab, click **Share**, and set the required access (usually **Anyone with the link — Viewer**).

## Compile in Overleaf

1. Upload the complete folder or ZIP to Overleaf.
2. Set `main.tex` as the main document.
3. Use pdfLaTeX. The bibliography backend is Biber; Overleaf runs it automatically.
4. Recompile.

Local compilation:

```bash
pdflatex main.tex
biber main
pdflatex main.tex
pdflatex main.tex
```

## Script execution order in Google Colab

All scripts expect files in `/content` and PHOENIX files under `/content/phoenix_models`.

1. `q1_full_spectrum.py`
2. `q2_regenerate_normalized_hbeta.py`
3. `q3a_download_phoenix_grid.py --download-all`
4. `q3_q4_air_corrected_figures.py`
5. `q5_fit_observed_hbeta.py`
6. `q6_fit_phoenix_grid.py`
7. `q7_chi2_grid_search_air_corrected.py`
8. `q8_consistent_continuum_systematics.py`
9. `q9_consistent_radius_luminosity_hr.py`

The earlier files `q7_chi2_grid_search.py`, `q8_uncertainty_and_systematics.py`, and `q9_radius_luminosity_hr.py` are retained for provenance, but the report uses the air-corrected Q7 script and the **consistent** Q8/Q9 scripts listed above.

## Data included

- HARPS observed FITS spectrum.
- Rest-frame continuum-normalized H-beta ASCII spectrum.
- Common PHOENIX wavelength FITS file.
- Five representative/near-best PHOENIX model FITS files.
- An interpolated 5750 K representative ASCII model.

## Important scientific limitation

The uploaded working directory contained only 11 native PHOENIX spectra, allowing eight of the required 108 target-grid profiles to be constructed. The report answers every question but explicitly labels the grid-search parameters and confidence intervals as preliminary. For a full-grid result, run `q3a_download_phoenix_grid.py --download-all`, then rerun Q6–Q9.

## Final pre-submission checklist

- Replace `YOUR NAME` and `YOUR STUDENT ID` in `metadata.tex`.
- Verify the Colab sharing permission.
- Confirm the PDF opens and remains 20 pages or fewer.
- Submit the PDF plus the `code/`, `results/`, and `data/` directories as required by the course portal.
