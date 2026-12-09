# Calculate A, B and Cap mortality using the adjusted temperatures of each physical cell.
# Inputs: models/grid_curves.rds, data/grid.csv, data/grid_country_portions.csv, data/annual_demography.feather, work/corrected/ and the natural calendar.
# Outputs: model-specific country draws and physical-grid fitted totals in work/.
library(data.table)
library(foreach)
source("functions/settings.R")
source("functions/mortality.R")
source("functions/parallel.R")
source("climate/grid_files.R")
source("climate/02_calendar.R")
register_workers()

grids <- fread("data/grid.csv")
parts <- fread("data/grid_country_portions.csv")
annual <- as.data.table(arrow::read_feather("data/annual_demography.feather"))
curves <- readRDS("models/grid_curves.rds")
draws <- ncol(curves[[1]]$beta) - 1L
stopifnot(draws >= 2L, length(curves) == nrow(parts),
          all(vapply(curves, function(curve) ncol(curve$beta) == draws + 1L, logical(1))))
schedule <- natural_schedule("noleap")$source_histnat_year
source_year <- c(1:21, rep(schedule - 1999L, length(SSP)))
blocks <- grid_blocks(grids$grid)
demo <- split(annual, by = "portion")
portions <- split(parts$portion, parts$grid)
selected_years <- list(A = seq_len(nrow(YEAR)),
                       B = which(YEAR$year %in% c(PERIOD$Mid, PERIOD$Late)))
selected_years$Cap <- selected_years$B

estimate_member <- function(model) {
  countries <- list()
  grid_fits <- vector("list", nrow(parts))
  for (ids in blocks) {
    block <- read_block("work/corrected", model, ids)
    for (k in seq_along(ids)) {
      weather <- cell_weather(block, k)
      for (i in portions[[as.character(ids[k])]]) {
        country <- parts$country[i]
        d <- demo[[as.character(i)]][YEAR, on = .(scenario, year)]
        stopifnot(nrow(d) == nrow(YEAR), !anyNA(d$pop))
        # B reuses the same daily risks; Cap changes only heat above the historical maximum.
        factual <- daily_risk_by_year(weather$factual, curves[[i]])
        natural <- daily_risk_by_year(weather$natural_hist, curves[[i]])
        for (scheme in names(selected_years)) {
          rows <- selected_years[[scheme]]
          total <- annual_mortality(factual, natural, rows, source_year, d, scheme)
          if (scheme == "A") {
            grid_fits[[i]] <- cbind(grid = ids[k], YEAR, total[seq_len(nrow(YEAR))])
          }
          previous <- countries[[country]][[scheme]]
          countries[[country]][[scheme]] <- if (is.null(previous)) as.matrix(total) else previous + as.matrix(total)
        }
      }
    }
  }
  stacked <- lapply(countries, function(result) {
    rbindlist(lapply(names(result), function(scheme) {
      time <- YEAR[selected_years[[scheme]]]
      cbind(time[rep(seq_len(.N), draws + 1L)], draw = rep(0:draws, each = nrow(time)),
            scheme = scheme, as.data.table(result[[scheme]]))
    }))
  })
  fitted <- rbindlist(grid_fits)[, lapply(.SD, sum), by = .(grid, scenario, year), .SDcols = FIELDS]
  saveRDS(fitted, model_file("work", paste0("grid_", model)), compress = FALSE)
  saveRDS(rbindlist(stacked, idcol = "country"), model_file("work", model), compress = FALSE)
  message("Completed ", model)
  TRUE
}
done <- foreach(model = GCM, .combine = c) %dopar% estimate_member(model)
stopifnot(identical(unname(done), rep(TRUE, length(GCM))))
saveRDS(list(draws = draws, temperature = "daily_continuous"), "work/burden_settings.rds")
