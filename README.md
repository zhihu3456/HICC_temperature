# HICC temperature–mortality analysis

Code for *Global trajectories of net temperature-related excess mortality attributable to human-induced climate change under historical and future climate scenarios*.

## Repository structure

| Module | Contents |
| --- | --- |
| [Climate adjustment](climate/README.md) | R and Python implementations of daily temperature bias adjustment. |
| [Mortality analysis](analysis/) | R scripts 01–15 for climate adjustment, temperature–mortality curves, excess deaths, heat adaptation and sensitivity analyses. |
| [Example data](DATA.md) and [results](results/) | Synthetic data for 100 cities, 1,000 grid cells and ten climate models, with example tables and figures. |

## Getting started

Download the code and synthetic inputs from [v1.0.0](https://github.com/zhihu3456/HICC_temperature/releases/tag/v1.0.0). From the project directory, run the following command to regenerate the global summary and country rankings from the supplied results.

```sh
Rscript --vanilla analysis/13_export_period_tables.R
```

The R example runs on a standard CPU. The study Python worker requires a CUDA-capable NVIDIA GPU. [Installation, tested versions, hardware and demo timings](README_Code_and_Software.md).

## Data availability

Access to the original location-level mortality records is governed by agreements with the respective data custodians. The [calendar table](climate/histnat_schedule.csv) records the natural-forcing years used by the ten study models. All synthetic models use a 365-day calendar.

## Licence

The authors’ original code and accompanying documentation are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
