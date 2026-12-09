# Feather V2 with Zstandard compression. One file holds up to 100 physical grids.
# Rows correspond to experiment/year/day_of_year; each grid column contains °C.
grid_blocks <- function(ids, size = 100L) {
  ids <- sort(as.integer(ids))
  stopifnot(length(ids) > 0L, !anyNA(ids), !anyDuplicated(ids))
  split(ids, (seq_along(ids) - 1L) %/% size)
}
grid_columns <- function(ids) sprintf("grid_%04d", ids)
grid_path <- function(root, model, ids) {
  file.path(root, model, sprintf("grid_%04d_%04d.feather", min(ids), max(ids)))
}
experiment_years <- function(experiment) {
  switch(experiment, reference = 2000:2020, historical = 2000:2014, `hist-nat` = 2000:2020,
         `SSP1-2.6` = , `SSP2-4.5` = , `SSP3-7.0` = 2015:2100,
         stop("Unknown experiment: ", experiment))
}
grid_calendar <- function(experiments) {
  do.call(rbind, lapply(experiments, function(e) {
    years <- experiment_years(e)
    data.frame(experiment = e, year = rep(years, each = 365L),
               day_of_year = rep(seq_len(365L), length(years)))
  }))
}
file_experiments <- function(model) {
  if (model == "obs") "reference" else c("historical", "hist-nat", "SSP1-2.6", "SSP2-4.5", "SSP3-7.0")
}
write_block <- function(root, model, ids, series, corrected = FALSE) {
  experiments <- file_experiments(model)
  stopifnot(identical(names(series), experiments))
  for (e in experiments) {
    expected <- c(365L * length(experiment_years(e)), length(ids))
    stopifnot(identical(dim(series[[e]]), expected), all(is.finite(series[[e]])))
  }
  calendar <- grid_calendar(experiments)
  columns <- grid_columns(ids)
  temperature <- as.data.frame(do.call(rbind, unname(series)))
  names(temperature) <- columns
  fields <- as.list(cbind(calendar, temperature))
  # The established adjusted archive uses 32-bit floats. Raw/reference fields
  # and city temperatures retain their original double values in degrees Celsius.
  if (corrected) {
    fields[columns] <- lapply(fields[columns], arrow::Array$create, type = arrow::float32())
  }
  path <- grid_path(root, model, ids)
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  tmp <- tempfile(tmpdir = dirname(path), fileext = ".feather")
  on.exit(unlink(tmp))
  arrow::write_feather(do.call(arrow::Table$create, fields), tmp,
                       version = 2, compression = "zstd", compression_level = 3)
  if (!file.rename(tmp, path)) stop("Could not save ", path)
}
read_block <- function(root, model, ids, selected = ids) {
  stopifnot(length(selected) > 0L, !anyDuplicated(selected), all(selected %in% ids))
  experiments <- file_experiments(model)
  calendar <- grid_calendar(experiments)
  columns <- grid_columns(selected)
  file <- grid_path(root, model, ids)
  frame <- as.data.frame(arrow::read_feather(file, col_select = tidyselect::all_of(c(names(calendar), columns))))
  stopifnot(identical(frame[names(calendar)], calendar), identical(names(frame)[-(1:3)], columns))
  temperature <- as.matrix(frame[columns])
  stopifnot(all(is.finite(temperature)))
  setNames(lapply(experiments, function(e) {
    temperature[frame$experiment == e, , drop = FALSE]
  }), experiments)
}
read_reference <- function(ids) {
  read_block("data/reference", "obs", ids)$reference
}
# Match the factual history and the three future branches to the order of YEAR.
cell_weather <- function(block, column) {
  daily <- lapply(block, function(v) matrix(v[, column], nrow = 365L))
  projected <- lapply(daily[SSP], function(v) v[, 7:86, drop = FALSE])
  factual <- do.call(cbind, c(list(daily$historical, daily[[SSP[2]]][, 1:6]), unname(projected)))
  list(factual = factual, natural_hist = daily[["hist-nat"]])
}
# Select one physical grid column. Other grids' temperature columns are never loaded.
read_grid_series <- function(model, grid_id, experiment, root = "data/raw") {
  grid_ids <- data.table::fread("data/grid.csv", select = "grid")$grid
  stopifnot(length(grid_id) == 1L, grid_id %in% grid_ids,
            experiment %in% file_experiments(model))
  blocks <- grid_blocks(grid_ids)
  ids <- blocks[[which(vapply(blocks, function(v) grid_id %in% v, logical(1)))]]
  values <- read_block(root, model, ids, selected = grid_id)[[experiment]]
  calendar <- grid_calendar(experiment)
  data.frame(grid = grid_id, year = calendar$year, day_of_year = calendar$day_of_year,
             tas_C = as.numeric(values))
}

