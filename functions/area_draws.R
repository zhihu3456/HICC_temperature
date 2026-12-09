add_ensemble <- function(x) {
  keys <- setdiff(names(x), c("model", "draw", FIELDS))
  mean_fit <- x[draw == 0L, lapply(.SD, mean), by = keys, .SDcols = FIELDS]
  mean_fit[, c("model", "draw") := .("Ensemble", 0L)]
  rbindlist(list(mean_fit, x[draw > 0]), use.names = TRUE)
}

read_area_draws <- function(area) {
  draws <- rbindlist(lapply(GCM, function(model_name) {
    path <- file.path("work/areas", paste0(area, "_", model_name, ".rds"))
    readRDS(path)[, model := model_name]
  }))
  annual <- add_ensemble(draws)
  annual[, years := 1L]
  annual
}

write_area_result <- function(tables, areas, path) {
  stopifnot(length(tables) == nrow(areas))
  for (i in seq_along(tables)) {
    tables[[i]][, c("area", "level") := .(areas$area[i], areas$level[i])]
  }
  fwrite(rbindlist(tables), path)
}
