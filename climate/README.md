# Bias adjustment of daily mean temperature

Step 01 reads reference and model temperatures from Feather files, adjusts each physical cell in R, and writes the corrected series to Feather. The default is serial. The grid IDs, model names, daily calendar and source-year schedule are shared across the subsequent analyses.

1. Train on the local daily reference and matching historical model temperatures during 2000–2014. Adjust the historical series, the 2000–2020 natural-forcing series and the three 2015–2100 SSP series separately.
2. For each day of year, select its centred 31-day window. The window wraps modulo 366, using only days present in the native calendar.
3. For reference, historical and target temperatures, remove a within-window linear trend if its two-sided slope test gives p < 0.05. Transfer the historical-to-target quantile changes to the reference distribution.
4. Fit normal distributions to the detrended target and the resulting pseudo-observations. Switch to empirical quantile mapping when either KS statistic exceeds 0.15 or a fitted variance is zero. Restore the target trend and retain the centre day.
5. For future natural forcing, reuse complete historical natural-forcing years of the matching length. The bundled schedule is balanced within year length and shared across grids and SSPs. Within-year daily ordering and spatial dependence are preserved.

`01_tas_bias_adjustment.R` contains the correction and `02_calendar.R` handles calendars. `grid_files.R` describes the Feather layout and exposes readers for individual cells and grid blocks. [Input data and examples](../DATA.md).

