# Independently bias-adjust absolute daily temperatures for every model and physical cell.
# Inputs: data/grid.csv, data/reference/obs/ and data/raw/<model>/ (Feather).
# Outputs: matching work/corrected files, per-grid/experiment diagnostics in results/.
library(data.table)
library(foreach)
source("functions/settings.R")
source("functions/parallel.R")
source("climate/grid_files.R")
source("climate/01_tas_bias_adjustment.R")
source("climate/02_calendar.R")
register_workers()

experiments <- c("historical", "hist-nat", SSP)
axes <- lapply(setNames(experiments, experiments), function(e) calendar_axis(experiment_years(e), "noleap"))
plans <- lapply(axes, function(a) window_plan(axes$historical, axes$historical, a))

# Fit the correction on each physical grid independently.
correct_daily_series <- function(observed, raw) {
  adjusted <- lapply(raw, function(v) matrix(NA_real_, nrow(v), ncol(v)))
  fractions <- matrix(0, ncol(observed), length(raw))
  for (k in seq_len(ncol(observed))) {
    for (e in seq_along(raw)) {
      answer <- adjust_tas(observed[, k], raw$historical[, k], raw[[e]][, k],
                           axes$historical, axes$historical, axes[[e]], plans[[e]])
      adjusted[[e]][, k] <- answer$value
      fractions[k, e] <- answer$empirical_fraction
    }
  }
  list(values = adjusted, fractions = fractions)
}

correct_tile <- function(model, ids) {
  observed <- read_reference(ids)[seq_len(15L * 365L), , drop = FALSE]
  raw <- read_block("data/raw", model, ids)
  result <- correct_daily_series(observed, raw)
  write_block("work/corrected", model, ids, result$values, corrected = TRUE)
  data.table(model = model, grid = rep(ids, length(experiments)),
             experiment = rep(experiments, each = length(ids)),
             empirical_window_fraction = as.vector(result$fractions))
}

blocks <- unname(grid_blocks(fread("data/grid.csv")$grid))
tasks <- CJ(model = GCM, block = seq_along(blocks))
qc <- foreach(k = seq_len(nrow(tasks)), .combine = rbind) %dopar% {
  correct_tile(tasks$model[k], blocks[[tasks$block[k]]])
}
stopifnot(nrow(qc) == length(GCM) * sum(lengths(blocks)) * length(experiments))
dir.create("results", showWarnings = FALSE)
fwrite(qc, "results/climate_mapping_qc.csv")
