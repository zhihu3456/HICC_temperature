# Percentiles use equally weighted matched simulations; undefined ratios stay missing.
summarise_metrics <- function(x, keys, measures) {
  point <- x[draw == 0, c(keys, measures), with = FALSE]
  sims <- x[draw > 0]
  # All trajectories have the same time/area keys. Sort once, then take quantiles
  # across complete trajectories without splitting a data frame for every row.
  setorderv(point, keys)
  setorderv(sims, c("model", "draw", keys))
  n <- nrow(point)
  n_draws <- uniqueN(sims$draw)
  stopifnot(n_draws >= 2L, nrow(sims) == n * length(GCM) * n_draws)
  result <- lapply(measures, function(m) {
    samples <- matrix(sims[[m]], nrow = n)
    limits <- t(apply(samples, 1, quantile_pair))
    cbind(point[, ..keys], metric = m, estimate = point[[m]], lower = limits[, 1], upper = limits[, 2])
  })
  rbindlist(result)
}
quantile_pair <- function(x) {
  if (anyNA(x)) {
    return(c(NA_real_, NA_real_))
  }
  as.numeric(quantile(x, c(.025, .975), names = FALSE))
}
