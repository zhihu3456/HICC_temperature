# Bias adjustment of daily mean temperature

## Original Python workflow

The [Python worker](CMIP6_GPU_v6_1_original_whole_year_nat_fullgrid_worker.py) is a readability revision of the [archived study script](https://github.com/zhihu3456/HICC_temperature/blob/v1.0.1/climate/CMIP6_GPU_v6_1_original_whole_year_nat_fullgrid_worker.py). It reads ERA5 and CMIP6 files already on the common 0.5° grid. Run it from a directory with these inputs:

- `era5_0.5deg/<year>.tif` contains a year of daily ERA5 temperatures for each year from 2000 to 2014.
- `tas_1980_2100/<model>/<experiment>_0.5deg/` holds one NetCDF file per year. Filenames must contain `tas` and a date range of the form `_YYYYMMDD-YYYYMMDD`. The worker reads historical temperatures for 2000–2014, hist-nat for 2000–2020 and ssp126, ssp245 and ssp370 for 2015–2100. CMIP6 input temperatures are in kelvin.

To follow one climate model through the script, start with these functions in order:

| Function | What to follow |
| --- | --- |
| `process_model_whole` | Locates the annual inputs and selects the ERA5-valid cells in each latitude block. |
| `adjust_latitude_block` | Uses ERA5 and historical model temperatures from 2000–2014 to adjust the historical, hist-nat and SSP series. |
| `gpu_apply_window` | Detrends within a seasonal window, transfers modelled quantile changes to the observations, maps target temperatures and restores the target trend. |
| `sampling_schedule` | Selects a whole natural-forcing year of matching length for each future year. |
| `write_pseudo_block` | Writes the selected year's temperatures on the target year's dates. Outside the ERA5 correction domain, the output retains the sampled raw hist-nat temperatures. |

The numerical work uses kelvin. Annual NetCDF outputs are in degrees Celsius. The worker records a checksum of its own source in each output directory. To resume an existing run, use the same script revision that started it. For a new run with this revision, choose a new `BASD_OUTPUT_ROOT` if earlier results are present.

The Python worker uses an NVIDIA GPU with CUDA-compatible CuPy. The study used Python 3.11.14, NumPy 1.26.4, CuPy 12.2.0, netCDF4 1.7.4 and ibicus 1.3.1, together with pandas, rasterio, SciPy and cftime. See the [software and hardware guide](../README_Code_and_Software.md#python-climate-adjustment) for the hardware used and settings that control memory demand.

For example, with this repository cloned as `HICC_temperature` inside the input directory, run one model with:

```sh
BASD_MODELS=ACCESS-CM2 python HICC_temperature/climate/CMIP6_GPU_v6_1_original_whole_year_nat_fullgrid_worker.py
```

By default, the worker processes all ten study models and writes annual NetCDF temperatures in °C under `tas_1980_2100/_BASD_v6_1_whole_year_nat_fullgrid/`. The `_qc/<model>/histnat_year_sampling.csv` files in that output directory record the selected years. The original worker checks several native calendar formats. The ten models in this study contributed only 365- and 366-day years, as shown in the [study schedule](histnat_schedule.csv).

## R workflow for the synthetic data

Step 01 reads reference and model temperatures from Feather files, adjusts each physical cell in R, and writes the corrected series to Feather. The default is serial. The grid IDs, model names, daily calendar and source-year schedule are shared across the subsequent analyses.

1. Train on the local daily reference and matching historical model temperatures during 2000–2014. Adjust the historical series, the 2000–2020 natural-forcing series and the three 2015–2100 SSP series separately.
2. For each day of year, select its centred 31-day window. The window wraps modulo 366, using only days present in the native calendar.
3. For reference, historical and target temperatures, remove a within-window linear trend if its two-sided slope test gives p < 0.05. Transfer the historical-to-target quantile changes to the reference distribution.
4. Fit normal distributions to the detrended target and the resulting pseudo-observations. Switch to empirical quantile mapping when either KS statistic exceeds 0.15 or a fitted variance is zero. Restore the target trend and retain the centre day.
5. For future natural forcing, the study reused complete historical natural-forcing years of the same length as the target year. The [archived schedules](histnat_schedule.csv) list each model's source years. Sampling was balanced within each year length, and the same years were used across grids and SSPs. In the synthetic example, all model years have 365 days and use the common no-leap schedule. Copying each source year as a whole preserves daily ordering and spatial dependence.

`01_tas_bias_adjustment.R` contains the correction and `02_calendar.R` handles calendars. `grid_files.R` describes the Feather layout and exposes readers for individual cells and grid blocks. [Input data and examples](../DATA.md).

