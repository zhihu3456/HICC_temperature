# Software, hardware and example runs

[HICC temperature–mortality analysis on GitHub](https://github.com/zhihu3456/HICC_temperature)

## R analysis

The full example was tested with R 4.5.3 on macOS 27.2.1 (Apple silicon). It runs on a standard CPU and uses approximately 12 GB of disk space for inputs, intermediate files and outputs. By default, scripts run serially. For supported parallel steps on macOS or Linux, set `HICC_WORKERS` to the desired number of workers. RStudio is optional.

| Packages | Versions used in the archived example |
| --- | --- |
| data.table, R.utils, arrow (Zstandard enabled) | 1.18.2.1, 2.13.0, 23.0.1.2 |
| dlnm, mixmeta, MASS | 2.4.10, 1.2.2, 7.3-65 |
| foreach, doParallel, tidyselect | 1.5.2, 1.0.17, 1.2.1 |

```r
install.packages(c(
  "data.table", "R.utils", "arrow", "dlnm", "mixmeta", "MASS",
  "foreach", "doParallel", "tidyselect"
), repos = "https://cloud.r-project.org")
```

With R already installed, 25 CRAN binary packages and dependencies took **about 1 minute** to download and install in an empty library on an Apple M5 with 32 GB RAM. The original R environment is recorded in [sessionInfo.txt](checks/sessionInfo.txt). The two demos also ran with data.table 1.18.6.1 and arrow 26.0.1.1.

## Run the demos

Run these commands in a terminal from the directory containing `HICC_analysis.Rproj`. Timings below cover three serial runs on the same Mac.

| Demo | Input and command | Expected output | Time |
| --- | --- | --- | --- |
| Fit 100 city curves | Extract `feather_inputs_reference_cities_demography.zip` into the project root. Run `Rscript --vanilla analysis/02_fit_city_curves.R`. | Fitted coefficients and covariances in `models/city_coefficients.rds` and a 100-row city coverage table. | 5.1–5.6 s |
| Rebuild tables and figures | Use the supplied `results/`. Run `Rscript --vanilla analysis/13_export_period_tables.R`, then `Rscript --vanilla analysis/14_plot_diagnostics.R`. | Global period estimates (72 rows), country rankings (1,440 rows) and two diagnostic PDFs in `results/`. | 0.43–0.54 s combined |

For the **full example**, download the 11 input ZIPs and `SHA256SUMS.txt` from [v1.0.0](https://github.com/zhihu3456/HICC_temperature/releases/tag/v1.0.0). Verify them in the download directory with `shasum -a 256 -c SHA256SUMS.txt` on macOS or `sha256sum -c SHA256SUMS.txt` on Linux. Extract the ZIPs into the project root and run scripts 01–15 in numerical order. The example uses 50 coefficient draws per model. Step 15 checks the resulting estimates. To analyse your own data, match the units, identifiers and field layout in [DATA.md](DATA.md) and adapt the calendar, model names and years to your inputs. Reproducing the manuscript estimates requires authorised access to the original mortality records.

## Python climate adjustment

| Component | Study configuration |
| --- | --- |
| Interpreter and libraries | Python 3.11.14, NumPy 1.26.4, CuPy 12.2.0, ibicus 1.3.1 and netCDF4 1.7.4. The worker also uses pandas, rasterio, SciPy and cftime. |
| Hardware | The production run used three NVIDIA A40 GPUs, one per worker, on a host with about 504 GiB RAM. One model can run on one CUDA-capable NVIDIA GPU with a compatible driver and CuPy installation. |
| Memory controls | `BASD_LAT_BLOCK` sets the number of latitude rows per block (default 30). `BASD_GPU_CELL_BATCH` sets the number of cells per GPU batch (default 2,048). |

The archived production records do not specify the operating-system release or the exact versions of pandas, rasterio, SciPy and cftime. Minimum system RAM and GPU memory have not been benchmarked. For the input files, units and one-model run command, see the [climate guide](climate/README.md).

## Licence

The authors’ original code and accompanying documentation are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Third-party software and data retain their respective terms.
