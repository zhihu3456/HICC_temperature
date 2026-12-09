# Summarise spatial burden, trends, model agreement and population coverage.
# Reads: work/grid_SimGCM*.rds (05), data/grid.csv and data/countries.csv
# Writes: results/grid_period.csv.gz, grid_trends.csv.gz, grid_agreement.csv.gz, grid_trend_summary.csv, population_coverage.csv

library(data.table)
source("functions/settings.R")
source("functions/metrics.R")

dir.create("results", recursive = TRUE, showWarnings = FALSE)

totals <- NULL
votes <- list()
keys <- c("grid", "scenario", "year")
for (m in GCM) {
  x <- readRDS(model_file("work", paste0("grid_", m)))
  setorderv(x, keys)
  if (is.null(totals)) {
    totals <- copy(x)
  } else {
    stopifnot(identical(totals[, ..keys], x[, ..keys]))
    for (v in FIELDS) set(totals, j = v, value = totals[[v]] + x[[v]])
  }
  # Decades in the manuscript end in 0 (e.g., 2091-2100).
  votes[[m]] <- x[year %in% unlist(PERIOD),
    .(positive = sum(FH + FC - NH - NC) > 0),
    by = .(grid, scenario, first = 1 + 10 * ((year - 1) %/% 10))
  ]
}
for (v in FIELDS) set(totals, j = v, value = totals[[v]] / length(GCM))
grid <- fread("data/grid.csv")
countries <- fread("data/countries.csv")
grid[, continent := countries$continent[match(country, countries$country)]]
stopifnot(!anyNA(grid$continent))
grid <- grid[, .(grid, lon, lat, continent)]
periods <- slopes <- list()
windows <- c(list(Early = 2000:2010), PERIOD)
trends <- list(Historical = 2000:2020, Future = 2021:2100, Early_future = 2021:2050, Late_future = 2051:2100)
for (k in c("Net", "Cold", "Heat")) {
  for (p in names(windows)) {
    z <- totals[year %in% windows[[p]], c(list(years = uniqueN(year)), lapply(.SD, sum)),
      by = .(grid, scenario), .SDcols = FIELDS
    ]
    periods[[paste(k, p)]] <- add_metrics(z, k)[, period := p]
  }
  annual <- add_metrics(totals[, years := 1], k)
  for (p in names(trends)) {
    z <- annual[year %in% trends[[p]], .(slope = 10 * cov(year, EDR) / var(year)),
      by = .(grid, scenario)
    ]
    slopes[[paste(k, p)]] <- z[, c("component", "window") := .(k, p)]
  }
}
cells <- merge(rbindlist(periods), grid, by = "grid")
trends <- merge(rbindlist(slopes), grid, by = "grid")
agree <- rbindlist(votes)[, .(agree = sum(positive)), by = .(grid, scenario, first)]
agree[, period := c("Historical", "Mid", "Late")[match(first, c(2011, 2041, 2091))]]
agreement <- merge(cells[component == "Net"], agree, by = c("grid", "scenario", "period"))
population <- agreement[, .(
  n_cells = .N, point_cells = sum(EDR > 0), total_person_years = sum(pop),
  point_positive_pct = 100 * sum(pop[EDR > 0]) / sum(pop),
  eight_model_pct = 100 * sum(pop[agree >= 8]) / sum(pop)
),
by = .(period, scenario)
]
fwrite(cells, "results/grid_period.csv.gz")
fwrite(trends, "results/grid_trends.csv.gz")
fwrite(trends[, .(cells = .N, positive_pct = 100 * mean(slope > 0), median_slope = median(slope)),
  by = .(window, component, scenario)
], "results/grid_trend_summary.csv")
fwrite(agreement, "results/grid_agreement.csv.gz")
fwrite(population, "results/population_coverage.csv")
