# Estimate remaining and avoided deaths and terminal heat-adaptation targets.
# Reads: work/areas/index.csv and the area-model draws from 06
# Writes: results/adaptation.csv.gz, results/targets.csv.gz, results/annual_adaptation.csv.gz

library(data.table)
library(foreach)
source("functions/settings.R")
source("functions/area_draws.R")
source("functions/uncertainty.R")
source("functions/adaptation_target.R")
source("functions/parallel.R")
register_workers()

dir.create("results", recursive = TRUE, showWarnings = FALSE)

target_quantile <- function(values, p) {
  # Usual type-7 interpolation, extended to include an infinite upper endpoint.
  sorted <- sort(values)
  position <- 1 + (length(sorted) - 1) * p
  lower <- sorted[floor(position)]
  upper <- sorted[ceiling(position)]
  if (is.infinite(upper)) {
    return(Inf)
  }
  lower + (position - floor(position)) * (upper - lower)
}
adaptation_period <- function(x) {
  z <- x[year %in% c(PERIOD$Mid, PERIOD$Late)]
  z[, period := ifelse(year <= 2050, "Mid", "Late")]
  z[, ramp := (year - 2021) / 79]
  paired <- z[, .(
    net = mean(FH + FC - NH - NC), slope = mean((FH - NH) * ramp),
    factual_slope = mean(FH * ramp)
  ), by = .(scheme, scenario, period, model, draw)]
  paired[, target_pct := 100 * required_target(net, slope)]
  # Retain unattainable and infinite thresholds when finding the interval.
  thresholds <- paired[, .(
    estimate = target_pct[draw == 0],
    lower = target_quantile(target_pct[draw > 0], .025),
    upper = target_quantile(target_pct[draw > 0], .975),
    positive_at_100_pct = 100 * mean((net - slope)[draw > 0] > 0),
    no_finite_pct = 100 * mean(is.infinite(target_pct[draw > 0]))
  ), by = .(scheme, scenario, period)]
  adaptation <- rbindlist(lapply(c(0, .1, .5, .9, 1), function(a) {
    paired[, .(scheme, scenario, period, model, draw,
      target = a, remaining = net - a * slope,
      avoided = a * slope, factual_avoided = a * factual_slope
    )]
  }))
  list(target = thresholds, effect = summarise_metrics(
    adaptation, c("scheme", "scenario", "period", "target"),
    c("remaining", "avoided", "factual_avoided")
  ))
}

areas <- fread("work/areas/index.csv")
adaptation <- foreach(area = areas$area) %dopar% {
  x <- read_area_draws(area)
  a <- adaptation_period(x)
  annual_adapt <- rbindlist(lapply(c(0, .1, .5, .9), function(v) {
    x[scheme == "A", .(model, draw, year, scenario,
      target = v,
      EDR = 1e5 * ((FH - NH) * (1 - v * pmax(year - 2021, 0) / 79) + FC - NC) / pop
    )]
  }))
  list(targets = a$target, effects = a$effect,
       annual = summarise_metrics(annual_adapt, c("scenario", "year", "target"), "EDR"))
}
write_area_result(lapply(adaptation, "[[", "effects"), areas, "results/adaptation.csv.gz")
write_area_result(lapply(adaptation, "[[", "targets"), areas, "results/targets.csv.gz")
write_area_result(lapply(adaptation, "[[", "annual"), areas, "results/annual_adaptation.csv.gz")
