# Estimate the onset, uncertainty and persistence of net mortality increases.
# Reads: work/areas/index.csv and the area-model draws from 06
# Writes: results/timing.csv.gz

library(data.table)
library(foreach)
source("functions/settings.R")
source("functions/area_draws.R")
source("functions/onset.R")
source("functions/parallel.R")
register_workers()

dir.create("results", recursive = TRUE, showWarnings = FALSE)

timing_analysis <- function(x) {
  rbindlist(lapply(SSP, function(sc) {
    series <- copy(x[scheme == "A" & scenario %in% c("Historical", sc)])
    setorder(series, model, draw, year)
    series[, rate := 1e5 * (FH + FC - NH - NC) / pop]
    result <- series[, as.list(assess_onset(year, rate)), by = .(model, draw)]
    sims <- result[draw > 0]
    eligible <- sims[!is.na(onset), onset]
    result_point <- series[draw == 0]
    alternative <- sapply(c(5, 11, 15), function(w) assess_onset(result_point$year, result_point$rate, w, TRUE)[1])
    data.table(
      scenario = sc, onset = result[draw == 0, onset], reversal = result[draw == 0, reversal],
      lower = if (length(eligible)) quantile(eligible, .025, type = 1) else NA_real_,
      upper = if (length(eligible)) quantile(eligible, .975, type = 1) else NA_real_,
      n_eligible = length(eligible), n_initially_positive = sum(is.na(sims$onset)),
      n_censored = sum(is.infinite(eligible)), n_sim = nrow(sims),
      common_5 = alternative[1], common_11 = alternative[2], common_15 = alternative[3]
    )
  }))
}

areas <- fread("work/areas/index.csv")
timing <- foreach(area = areas$area) %dopar% timing_analysis(read_area_draws(area))
write_area_result(timing, areas, "results/timing.csv.gz")
