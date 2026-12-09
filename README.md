# HICC temperature–mortality analysis

Analysis code for *Global trajectories of net temperature-related excess mortality attributable to human-induced climate change under historical and future climate scenarios*. [Download the synthetic input data for v1.0.0](https://github.com/zhihu3456/HICC_temperature/releases/tag/v1.0.0).

The [Python climate worker](climate/CMIP6_GPU_v6_1_original_whole_year_nat_fullgrid_worker.py) implements the climate bias adjustment used in the study. Its [input and execution instructions](climate/README.md#original-python-workflow) describe the ERA5 and CMIP6 files it requires. The numbered R scripts run the synthetic example from bias adjustment through mortality estimation. All observations, countries, populations and climate-model members supplied here are synthetic. The example was designed to illustrate a historical net decrease, a small late-century global effect under the low pathway, and larger increases under the other two pathways. Its estimates demonstrate the analysis and have no interpretation as empirical mortality estimates.

## Calendars and natural-forcing years

The [hist-nat sampling table](climate/histnat_schedule.csv) records the historical natural-forcing year selected for each of the ten CMIP6 models for every year from 2021 to 2100 (800 model–year records). Each model used the same schedule across grid cells and all three SSPs. Five models used 365 days in every year. The other five matched 365-day years to historical 365-day years and 366-day years to historical 366-day years.

**The synthetic example uses 365 days in every year for all ten simulated models.** It uses the same 80 source-year choices as the five study models with a no-leap calendar. [Column definitions](DATA.md).

## Run an individual analysis

Open `HICC_analysis.Rproj` in RStudio. Select a numbered script in `analysis/` and click **Source**. Each script loads its packages, reads its own inputs and writes its outputs to disk. The header lists these files. Run with the project root as the working directory.

For the full analysis, run scripts 01 to 15 in numerical order. For a single analysis, use the prerequisites in the table. For example, after script 06 has written the area-level draws, script 10 can estimate heat adaptation directly:

```r
source("analysis/10_estimate_heat_adaptation.R")
```

The same script can run in a fresh R process:

```sh
Rscript --vanilla analysis/10_estimate_heat_adaptation.R
```

Scripts 13 and 14 can run immediately from the supplied results. Intermediate model fits and mortality draws are created locally. For example, to fit the city models and inspect their output, run script 02 and read `models/city_coefficients.rds`.

| Script | Requires | Produces |
|---|---|---|
| [01_correct_climate.R](analysis/01_correct_climate.R) | inputs | Daily bias-adjusted temperatures and per-grid correction diagnostics |
| [02_fit_city_curves.R](analysis/02_fit_city_curves.R) | inputs | City-level cumulative coefficients, covariances and observation coverage |
| [03_fit_meta_regression.R](analysis/03_fit_meta_regression.R) | 02 + city meta-predictors | Multivariate meta-regression model |
| [04_predict_grid_curves.R](analysis/04_predict_grid_curves.R) | 03 + grid meta-predictors and reference temperatures | Grid-specific temperature–mortality curves and coefficient draws |
| [05_estimate_excess_deaths.R](analysis/05_estimate_excess_deaths.R) | 01 + 04 + demography | Country mortality draws and grid point estimates for A, B and Cap |
| [06_aggregate_geographies.R](analysis/06_aggregate_geographies.R) | 05 + geography | Geographical aggregates by model and coefficient draw, with an index |
| [07_summarise_mortality.R](analysis/07_summarise_mortality.R) | 06 | Annual and period estimates with uncertainty for the three temperature components |
| [08_compare_sensitivities.R](analysis/08_compare_sensitivities.R) | 06 | Paired differences for the fixed-demography and capped-RR sensitivity analyses |
| [09_estimate_onset.R](analysis/09_estimate_onset.R) | 06 | Onset, reversal and censoring under each SSP |
| [10_estimate_heat_adaptation.R](analysis/10_estimate_heat_adaptation.R) | 06 | Deaths avoided, residual mortality and required heat-adaptation targets |
| [11_estimate_grid_trends.R](analysis/11_estimate_grid_trends.R) | 05 + grid coordinates | Grid trends, model agreement and population coverage |
| [12_check_climate_distributions.R](analysis/12_check_climate_distributions.R) | 01 + reference temperatures | Temperature distributions and annual climate diagnostics |
| [13_export_period_tables.R](analysis/13_export_period_tables.R) | 07 | Global summaries and country rankings for the period estimates |
| [14_plot_diagnostics.R](analysis/14_plot_diagnostics.R) | 07 + 12 | Two basic diagnostic plots |
| [15_verify_results.R](analysis/15_verify_results.R) | model files, settings saved by 05 and completed results | Formula checks, geographic identities, software versions and session information |

## Inputs and daily temperatures

The local project includes its inputs. For a fresh download, extract all eleven input ZIP assets to the project root, alongside this README. The extracted `data/` folder contains separate files for static meta-predictors, city days, annual demography and geography, plus `reference/obs/` and `raw/SimGCM01/` through `raw/SimGCM10/`. Each archive contains its own relative paths. The public analysis starts at step 01; simulation generation is maintained separately. See [the input guide](DATA.md), the per-file index `input_manifest.csv` and [the climate method](climate/README.md).

Install `data.table`, `R.utils`, `dlnm`, `mixmeta`, `MASS`, `foreach`, `doParallel`, `tidyselect` and `arrow` with Zstandard support. Step 01 performs the running-window bias adjustment in R, using the functions in `climate/01_tas_bias_adjustment.R`.

There are 100 cities, 1,000 physical grid cells, 10 synthetic climate models and 50 coefficient draws per model by default. The same draw is paired across the two climates, years and scenarios within each portion. The distributed example pools 500 model–draw estimates. The study used 1,831 locations, 52,457 grid cells and 1,000 coefficient draws per model (10,000 model–draw estimates). Point estimates use fitted coefficients. `HICC_WORKERS` controls parallel model or grid-block jobs (default serial; optional parallel processing on macOS/Linux). Set `HICC_DRAWS` before step 04 to change the draw count. For substantial reconfigurations, use a fresh project copy and run its dependent steps. Allow about 12 GB of local space for the extracted inputs, fits, intermediate draws, daily corrected temperatures and tables.

In the study, grid cells crossing a national border retained country-specific predicted curves. In the example, the portions of each cell share its predictors and fitted curve. Population and mortality are allocated separately to each portion.

The statistical climate zone remains a categorical covariate for predicting risk curves. Each physical grid has a separately generated daily reference and daily temperature series in every model and experiment. Every bias adjustment uses that grid’s own 2000–2014 observed and modelled history. Absolute daily temperatures are stored in degrees Celsius. One city-day Feather file holds all 100 cities. Each grid Feather holds up to 100 physical grids, with columns for the experiment, year, day of year and absolute temperature in each grid. The supplied raw and reference values retain the original input resolution of 0.01 °C. Corrected values use the original float32 precision. Step 05 applies the fitted and simulated curves to each daily value at its stored precision. It sums daily excess risks separately for heat and cold, recalibrates the factual reference for each scheme, and reuses whole natural-forcing years according to the shared schedule.

`Rscript checks/check_analysis_inputs.R` verifies that each city-day record and each annual demographic record has a unique key. It also checks the stored city and grid temperature predictors against their respective daily observations. After step 01, `Rscript checks/check_grid_climate.R` verifies 1,000 distinct weather sequences per model/experiment and compares all daily values in selected cells with the pure R kernel. Step 15 verifies demographic calibration, sensitivity schemes and geographical totals against the saved outputs of the synthetic analysis.

## Design and metrics

- The factual series uses historical simulations for 2000–2014 and the SSP2-4.5 continuation for 2015–2020, then each SSP's own temperatures for 2021–2100. All three SSPs share the same natural year in a given future year.
- Annual all-cause deaths calibrate the daily reference at minimum mortality temperature. In each paired comparison, the reference is annual all-cause deaths divided by the sum of the factual daily relative risks before heat adaptation. Multiplying this reference by each day's excess risk gives excess deaths.
- A uses evolving population and mortality. B fixes projected population and annual all-cause deaths to their 2000–2019 means. Cap holds RR at its historical upper-temperature value on days above the local 2000–2019 maximum in both climates and recalibrates the reference. Supplementary Figs. 27 and 28 compare B and Cap, respectively, with A in 2041–2050 and 2091–2100 without additional heat adaptation. In the example’s period adaptation tables, this comparison uses `target = 0`. The other target levels are additional example outputs.
- Heat adaptation increases linearly from zero in 2021 to the specified target in 2100. The cold contribution is unchanged. The target refers to the reduction in excess heat risk in 2100 needed to offset a period's mean annual net mortality increase.
- ED is the number of excess deaths in the factual climate minus the corresponding number in the natural-forcing climate, expressed per year in period tables. EF is this difference as a percentage of all-cause deaths. EDR is the difference per 100,000 person-years. The HICC/factual share uses factual temperature-related excess deaths for the same component as its denominator. Ratios are computed after aggregation.
- The timing analysis requires five consecutive centre years with a positive five-year centred mean net EDR. The onset is the first such centre year after previously nonpositive values. An initial positive window is left-censored; infinity denotes no confirmed onset by the last confirmable year.

## Results to open first

| File in `results/` | Contents |
|---|---|
| `global_period_summary.csv` | Global net ED, EF and EDR across periods, pathways and analysis schemes. |
| `global_net_EDR.pdf` and `global_temperature_quantiles.pdf` | Annual net EDR trajectories and a historical check of raw and adjusted temperatures against the reference. |
| `annual.csv.gz` and `period.csv.gz` | Heat, cold and net estimates, factual and natural components, and 95% uncertainty intervals. The period table reports `above_max_pct` only for Heat. It is the percentage of factual heat-related excess deaths on days warmer than the local 2000–2019 maximum. |
| `adaptation.csv.gz`, `targets.csv.gz`, `timing.csv.gz` | Deaths remaining and avoided, terminal targets and sustained onset. `paired_difference.csv.gz` compares sensitivity schemes within the same model and coefficient draw. |
| `grid_period.csv.gz`, `grid_trends.csv.gz`, `grid_agreement.csv.gz`, `population_coverage.csv` | Grid estimates, annual-rate slopes, model agreement and population shares. |
| `included_cities.csv`, `rr_percentiles.csv`, `country_rank.csv` | City coverage, cold and heat RR at the 1st and 99th percentiles, and country rankings. |

The daily correction and its input layout are described in [the climate methods](climate/README.md). The numerical checks for the synthetic results are in [checks/validation.txt](checks/validation.txt).
