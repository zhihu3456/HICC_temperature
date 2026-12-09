# Daily area means of the actual grid-level raw, adjusted and reference temperatures.
# Inputs: data/reference/, data/raw/ and work/corrected/ (daily Feather files).
# Outputs: results/climate_annual.csv and results/climate_distribution.csv.
library(data.table)
library(foreach)
source("functions/settings.R")
source("functions/parallel.R")
source("climate/02_calendar.R")
source("climate/grid_files.R")
register_workers()
grid <- fread("data/grid.csv")
countries <- fread("data/countries.csv")
grid[, continent := countries$continent[match(country, countries$country)]]
stopifnot(!anyNA(grid$continent))
blocks <- grid_blocks(grid$grid)
areas <- c("Global", GROUPS)
natural_year <- c(1:21, rep(natural_schedule("noleap")$source_histnat_year - 1999L, 3))
# Spatial averages are unweighted averages over the synthetic cells, as in the earlier diagnostic.
average_area <- function(model) {
  sums <- lapply(setNames(areas, areas), function(a) {
    list(raw = matrix(0, 365, nrow(YEAR)), factual = matrix(0, 365, nrow(YEAR)),
         natural = matrix(0, 365, 21), reference = matrix(0, 365, 21), n = 0L)
  })
  for (ids in blocks) {
    raw <- read_block("data/raw", model, ids)
    corrected <- read_block("work/corrected", model, ids)
    observed <- read_reference(ids)
    for (area in c("Global", unique(grid$continent[ids]))) {
      cols <- if (area == "Global") seq_along(ids) else which(grid$continent[ids] == area)
      # Spatial summation is linear, so sum within each tile before assembling years.
      tile_sum <- function(series) matrix(rowSums(series[, cols, drop = FALSE]), ncol = 1L)
      before <- cell_weather(lapply(raw, tile_sum), 1L)
      after <- cell_weather(lapply(corrected, tile_sum), 1L)
      s <- sums[[area]]
      s$raw <- s$raw + before$factual
      s$factual <- s$factual + after$factual
      s$natural <- s$natural + after$natural_hist
      s$reference <- s$reference + matrix(tile_sum(observed), 365)
      s$n <- s$n + length(cols)
      sums[[area]] <- s
    }
  }
  annual <- rbindlist(lapply(areas, function(area) {
    s <- sums[[area]]
    cbind(YEAR, model = model, area = area, raw = colMeans(s$raw) / s$n,
          factual = colMeans(s$factual) / s$n, natural = colMeans(s$natural)[natural_year] / s$n)
  }))
  global <- sums$Global
  distribution <- rbindlist(lapply(c("Training", "Validation"), function(p) {
    cols <- if (p == "Training") 1:15 else 16:20
    q <- seq(.01, .99, .01)
    percentile <- function(v) as.numeric(quantile(v[, cols] / global$n, q))
    data.table(model = model, period = p, prob = q, reference = percentile(global$reference),
               raw = percentile(global$raw), factual = percentile(global$factual))
  }))
  list(annual = annual, distribution = distribution)
}
result <- foreach(model = GCM) %dopar% average_area(model)
dir.create("results", showWarnings = FALSE)
fwrite(rbindlist(lapply(result, "[[", "annual")), "results/climate_annual.csv")
fwrite(rbindlist(lapply(result, "[[", "distribution")), "results/climate_distribution.csv")
