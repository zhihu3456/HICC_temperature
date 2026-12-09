assess_onset <- function(year, rate, window = 5, common = FALSE) {
  stopifnot(identical(as.integer(year), 2000:2100), all(is.finite(rate)))
  smoothed <- as.numeric(stats::filter(rate, rep(1 / window, window), sides = 2))
  valid <- which(is.finite(smoothed))
  if (common) valid <- intersect(valid, which(year %between% c(2007, 2093)))
  positive <- smoothed[valid] > 0
  if (positive[1]) {
    return(c(onset = NA_real_, reversal = NA_real_))
  }
  runs <- rle(positive)
  first <- which(runs$values & runs$lengths >= 5)[1]
  if (is.na(first)) {
    return(c(onset = Inf, reversal = NA_real_))
  }
  start <- 1 + sum(head(runs$lengths, first - 1))
  end <- start + runs$lengths[first]
  c(onset = as.double(year[valid[start]]), reversal = as.double(year[valid[end]]))
}
