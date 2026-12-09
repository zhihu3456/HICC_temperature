# From the project root, after step 01. Check actual files against the literal R kernel.
library(data.table)
source("functions/settings.R")
source("climate/grid_files.R")
source("climate/01_tas_bias_adjustment.R")
source("climate/02_calendar.R")
experiments <- c("historical", "hist-nat", SSP)
axes <- lapply(setNames(experiments, experiments), function(e) calendar_axis(experiment_years(e), "noleap"))
plans <- lapply(axes, function(a) window_plan(axes$historical, axes$historical, a))
grid <- fread("data/grid.csv")
blocks <- grid_blocks(grid$grid)
signatures <- function(v) {
  # Standardise each cell's first 31 days: affine copies would have identical signatures.
  t(round(scale(v[1:31, , drop = FALSE]), digits = 6))
}
obs <- do.call(rbind, lapply(blocks, function(ids) signatures(read_reference(ids))))
stopifnot(nrow(unique(obs)) == nrow(grid))
# Read each grid block once and compare standardised signatures across all 1,000 grids.
unique_series <- function(root, model) {
  blocks_by_experiment <- lapply(blocks, function(ids) {
    lapply(read_block(root, model, ids), signatures)
  })
  vapply(experiments, function(e) {
    all_grids <- do.call(rbind, lapply(blocks_by_experiment, "[[", e))
    nrow(unique(all_grids))
  }, integer(1))
}
coverage <- rbindlist(lapply(GCM, function(m) {
  data.table(model = m, experiment = experiments, unique_raw = unique_series("data/raw", m),
             unique_corrected = unique_series("work/corrected", m))
}))
stopifnot(all(coverage$unique_raw == 1000L), all(coverage$unique_corrected == 1000L))
fwrite(coverage, "checks/grid_daily_coverage.csv")
cases <- data.table(model = GCM[c(1, 5, 10)], grid_id = c(1L, 537L, 1000L))
comparison <- rbindlist(lapply(seq_len(nrow(cases)), function(i) {
  id <- cases$grid_id[i]
  m <- cases$model[i]
  ids <- blocks[[which(vapply(blocks, function(v) id %in% v, logical(1)))]]
  k <- match(id, ids)
  reference <- read_reference(ids)[seq_len(365L * 15L), k]
  raw <- read_block("data/raw", m, ids)
  corrected <- read_block("work/corrected", m, ids)
  rbindlist(lapply(experiments, function(e) {
    result <- adjust_tas(reference, raw$historical[, k], raw[[e]][, k], axes$historical,
                         axes$historical, axes[[e]], plans[[e]])
    error <- max(abs(result$value - corrected[[e]][, k]))
    data.table(model = m, grid = id, experiment = e, days = length(result$value),
               max_absolute_error_C = error, empirical_reference = result$empirical_fraction)
  }))
}))
qc <- fread("results/climate_mapping_qc.csv")
comparison <- merge(comparison, qc, by = c("model", "grid", "experiment"))
stopifnot(nrow(comparison) == nrow(cases) * length(experiments),
          all(comparison$max_absolute_error_C < 5e-6),
          all(comparison$empirical_window_fraction == comparison$empirical_reference))
fwrite(comparison, "checks/grid_daily_reference_check.csv")
