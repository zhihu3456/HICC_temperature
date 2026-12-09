# Estimate annual and period heat, cold and net mortality with uncertainty.
# Reads: work/areas/index.csv and the area-model draws from 06
# Writes: results/annual.csv.gz and results/period.csv.gz

library(data.table)
library(foreach)
source("functions/settings.R")
source("functions/area_draws.R")
source("functions/period_totals.R")
source("functions/metrics.R")
source("functions/uncertainty.R")
source("functions/parallel.R")
register_workers()

dir.create("results", recursive = TRUE, showWarnings = FALSE)

areas <- fread("work/areas/index.csv")
summaries <- foreach(area = areas$area) %dopar% {
  x <- read_area_draws(area)
  periods <- period_totals(x)
  annual <- period <- list()
  common_metrics <- c(
    "ED", "EF", "EDR", "share", "factual_ED", "natural_ED",
    "factual_EF", "natural_EF", "factual_EDR", "natural_EDR"
  )
  for (k in c("Heat", "Cold", "Net")) {
    annual[[k]] <- summarise_metrics(
      add_metrics(x[scheme == "A"], k), c("scenario", "year"),
      c(
        "ED", "EF", "EDR", "share", "factual_ED", "natural_ED",
        "factual_EDR", "natural_EDR", "factual_EF", "natural_EF"
      )
    )
    period_metrics <- common_metrics
    if (k == "Heat") {
      period_metrics <- c(period_metrics, "above_max_pct")
    }
    period[[k]] <- summarise_metrics(
      add_metrics(periods, k), c("period", "scenario", "scheme", "years"), period_metrics
    )
  }
  annual <- rbindlist(annual, idcol = "component")
  period <- rbindlist(period, idcol = "component")
  list(annual = annual, period = period)
}
write_area_result(lapply(summaries, "[[", "annual"), areas, "results/annual.csv.gz")
write_area_result(lapply(summaries, "[[", "period"), areas, "results/period.csv.gz")
