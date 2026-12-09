# Check models, daily calibration, geographic totals, timing and adaptation.
# Reads: original inputs, models/*, work/burden_settings.rds, work/corrected/* and results from the preceding analyses
# Writes: checks/validation.txt, checks/package_versions.csv and checks/sessionInfo.txt

library(data.table)
source("functions/settings.R")
source("climate/grid_files.R")
source("climate/02_calendar.R")
source("functions/mortality.R")
source("functions/onset.R")
source("functions/adaptation_target.R")

dir.create("checks", recursive = TRUE, showWarnings = FALSE)

config <- readRDS("work/burden_settings.rds")
grids <- fread("data/grid.csv")
parts <- fread("data/grid_country_portions.csv")
annual <- as.data.table(arrow::read_feather("data/annual_demography.feather"))
cities <- fread("data/cities.csv")
curves <- readRDS("models/grid_curves.rds")
stopifnot(ncol(curves[[1]]$beta) == config$draws + 1L)
fit <- readRDS("models/meta_reml.rds")
stopifnot(
  nrow(cities) == 100, nrow(grids) == 1000,
  length(unique(grids$grid)) == 1000, nrow(parts) > 1000,
  max(abs(parts[, sum(land_share), by = grid]$V1 - 1)) < 1e-12,
  all(readRDS("models/city_coefficients.rds")$conv), fit$converged
)
source("checks/check_analysis_inputs.R", local = new.env(parent = environment()))
# Compare the calculation in step 05 to independent, direct daily formulae.
stopifnot(identical(config$temperature, "daily_continuous"))
source("checks/check_daily_mortality.R", local = new.env(parent = environment()))
schedule <- natural_schedule("noleap")$source_histnat_year
stopifnot(length(schedule) == 80, all(table(schedule) %in% 3:4))
qc <- fread("results/climate_mapping_qc.csv")
stopifnot(nrow(qc) == 50000L, !anyDuplicated(qc, by = c("grid", "model", "experiment")),
          all(qc$empirical_window_fraction %between% c(0, 1)),
          all(qc[, uniqueN(grid), by = .(model, experiment)]$V1 == 1000L))
periods <- fread("results/period.csv.gz")
above_max <- periods[metric == "above_max_pct"]
stopifnot(
  nrow(above_max) == nrow(periods[component == "Heat" & metric == "factual_ED"]),
  all(above_max$component == "Heat")
)
totals <- periods[component == "Net" & period == "Late" & scenario == SSP[3] & scheme == "A" & metric == "ED"]
stopifnot(abs(totals[level == "global", estimate] - totals[level == "country", sum(estimate)]) < 1e-5)
grid <- fread("results/grid_period.csv.gz")[component == "Net" & scenario == SSP[3] & period == "Late"]
stopifnot(nrow(grid) == 1000, abs(sum(grid$ED) - totals[level == "global", estimate]) < 1e-5)
split <- dcast(periods[metric == "ED"], area + level + scenario + period + scheme ~ component, value.var = "estimate")
stopifnot(max(abs(split$Net - split$Heat - split$Cold)) < 1e-5)
coverage <- fread("results/population_coverage.csv")
stopifnot(all(coverage$eight_model_pct >= 0 & coverage$eight_model_pct <= 100))
# Censoring and reversal have different meanings; check all three outcomes.
y <- 2000:2100
stopifnot(
  is.na(assess_onset(y, rep(1, 101))[1]), is.infinite(assess_onset(y, rep(-1, 101))[1]),
  assess_onset(y, ifelse(y %between% c(2050, 2070), 1, -1))[1] == 2050,
  assess_onset(y, ifelse(y %between% c(2050, 2070), 1, -1))[2] == 2071
)
stopifnot(all(required_target(c(-1, 3, 3), c(1, 0, 2)) == c(0, Inf, 1.5)))
stopifnot(file.exists("results/global_net_EDR.pdf"))
balance <- annual[, .(death = sum(deaths), death_B = sum(deaths_B), pop = sum(pop), pop_B = sum(pop_B)),
  by = .(year, scenario)
]
hist <- balance[scenario == "Historical" & year <= 2019]
stopifnot(
  max(abs(balance$death_B - mean(hist$death))) < 1e-5,
  max(abs(balance$pop_B - mean(hist$pop))) < 1e-4
)
writeLines(c(
  paste("Synthetic burden temperature precision:", config$temperature),
  "PASS: 100 cities, 1000 physical grid cells, fractional border cells.",
  "PASS: all city DLNMs and the full REML meta-regression converged.",
  paste("PASS:", length(GCM), "GCMs x", config$draws, "coefficient draws plus separate fitted estimates."),
  "PASS: each scheme matches an independent daily calculation across sampled years, portions and curves.",
  "PASS: all 1,000 physical grids have a diagnostic for every model and experiment.",
  "PASS: balanced natural years; historical fixed denominators; country/grid/global identities.",
  "PASS: heat + cold = net, timing status, reversal, unattainable targets.",
  "PASS: exported numerical results and basic trajectory plot."
), "checks/validation.txt")
packages <- c("data.table", "R.utils", "dlnm", "mixmeta", "MASS", "foreach", "doParallel", "arrow", "tidyselect")
fwrite(
  data.table(package = packages, version = vapply(packages, function(p) if (requireNamespace(p, quietly = TRUE)) as.character(packageVersion(p)) else NA_character_, "")),
  "checks/package_versions.csv"
)
writeLines(capture.output(sessionInfo()), "checks/sessionInfo.txt")
