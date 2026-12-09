# Independent daily calculation against the sums used by step 05.
# Run from the project root after steps 01 and 04. All calculations use stored °C.
library(data.table)
source("functions/settings.R")
source("climate/grid_files.R")
source("climate/02_calendar.R")
source("functions/mortality.R")
source("checks/reference_daily.R")
grids <- fread("data/grid.csv")
parts <- fread("data/grid_country_portions.csv")
annual <- as.data.table(arrow::read_feather("data/annual_demography.feather"))
curves <- readRDS("models/grid_curves.rds")
schedule <- natural_schedule("noleap")$source_histnat_year
source_year <- c(1:21, rep(schedule - 1999L, length(SSP)))
slots <- c(1L, 15L, 21L, 25L, 100L, 150L, 181L, 261L)
blocks <- grid_blocks(grids$grid)
cases <- data.table(model = GCM[c(1, 5, 10)], grid = c(47L, 537L, 1000L))
results <- list()
for (k in seq_len(nrow(cases))) {
  grid_id <- cases$grid[k]
  ids <- blocks[[which(vapply(blocks, function(ids) grid_id %in% ids, logical(1)))]]
  weather <- cell_weather(read_block("work/corrected", cases$model[k], ids), match(grid_id, ids))
  for (i in parts[grid == grid_id, portion]) {
    curve <- curves[[i]]
    keep <- unique(c(1L, 2L, ncol(curve$beta)))
    curve$beta <- curve$beta[, keep, drop = FALSE]
    demo <- annual[portion == i][YEAR, on = .(scenario, year)]
    factual <- daily_risk_by_year(weather$factual, curve)
    natural <- daily_risk_by_year(weather$natural_hist, curve)
    for (scheme in c("A", "B", "Cap")) {
      result <- annual_mortality(factual, natural, slots, source_year, demo, scheme)
      errors <- numeric()
      for (j in seq_along(slots)) {
        s <- slots[j]
        f <- weather$factual[, s]
        n <- weather$natural_hist[, source_year[s]]
        log_rr <- function(t) {
          if (scheme == "Cap") t <- pmin(t, curve$p[101L])
          sweep(basis(t, curve$p), 2L, as.numeric(basis(curve$mmt, curve$p)), "-") %*% curve$beta
        }
        lf <- log_rr(f)
        ln <- log_rr(n)
        deaths <- if (scheme == "B") demo$deaths_B[s] else demo$deaths[s]
        pop <- if (scheme == "B") demo$pop_B[s] else demo$pop[s]
        for (b in seq_along(keep)) {
          expected <- calculate_excess(lf[, b], ln[, b], f > curve$mmt, n > curve$mmt, deaths, 0)
          observed <- result[(b - 1L) * length(slots) + j]
          above <- (deaths / sum(exp(pmax(lf[, b], 0)))) *
            sum(expm1(pmax(lf[f > curve$p[101L], b], 0)))
          errors <- c(errors, observed$FH - expected$factual[expected$component == "heat"],
                      observed$FC - expected$factual[expected$component == "cold"],
                      observed$NH - expected$counterfactual[expected$component == "heat"],
                      observed$NC - expected$counterfactual[expected$component == "cold"],
                      observed$above - above, observed$deaths - deaths, observed$pop - pop)
        }
      }
      error <- max(abs(errors))
      stopifnot(error < 1e-7)
      results[[length(results) + 1L]] <- data.table(model = cases$model[k], grid = grid_id,
        portion = i, scheme = scheme, years = length(slots), curves = length(keep),
        max_absolute_error = error)
    }
  }
}
fwrite(rbindlist(results), "checks/daily_mortality_validation.csv")

