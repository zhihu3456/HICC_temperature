# Daily temperature bias adjustment, applied separately to each physical grid cell.
# One vector = one physical cell. All three vectors must use the same units.
# ax has one row per daily value and columns year and doy (native day of year).
validate_axis <- function(ax) {
  if (!nrow(ax) || anyNA(ax) || is.unsorted(ax$year)) stop("Invalid daily axis")
  by_year <- split(ax$doy, ax$year)
  complete <- vapply(by_year, function(d) {
    length(d) %in% c(360L, 365L, 366L) && all(d == seq_along(d))
  }, logical(1))
  if (!all(complete)) stop("Incomplete, repeated or unordered daily records")
  invisible(ax)
}
# Significance is tested on one within-window mean per calendar year.
remove_trend <- function(x, year) {
  years <- unique(year)
  group <- match(year, years)
  means <- as.vector(rowsum(x, group, reorder = FALSE)) / tabulate(group)
  centred <- years - mean(years)
  residual <- means - mean(means)
  xx <- sum(centred^2)
  yy <- sum(residual^2)
  trend <- numeric(length(x))
  if (length(years) > 2 && xx > 0 && yy > 0) {
    xy <- sum(centred * residual)
    r <- max(-1, min(1, xy / sqrt(xx * yy)))
    df <- length(years) - 2L
    t <- abs(r) * sqrt(df / max(1 - r^2, .Machine$double.xmin))
    if (2 * pt(-t, df) < .05) trend <- (xy / xx) * centred[group]
  }
  list(value = x - trend, trend = trend)
}
# Linear order-statistic interpolation, equivalent to R quantile type 7.
at_probability <- function(sorted, p) {
  pos <- 1 + (length(sorted) - 1) * p
  lo <- floor(pos)
  sorted[lo] + (pos - lo) * (sorted[pmin(lo + 1L, length(sorted))] - sorted[lo])
}
normal_fit <- function(sorted) {
  mu <- mean(sorted)
  sd <- sqrt(mean((sorted - mu)^2)) # population SD, not sample SD
  if (sd == 0) {
    return(list(mu = mu, sd = 0, ks = Inf))
  }
  f <- pnorm((sorted - mu) / sd)
  i <- seq_along(sorted)
  n <- length(i)
  list(mu = mu, sd = sd, ks = max(i / n - f, f - (i - 1) / n))
}
adjust_window <- function(obs, hist, target, yo, yh, yt, threshold = .15) {
  o <- remove_trend(obs, yo)$value
  h <- remove_trend(hist, yh)$value
  t <- remove_trend(target, yt)
  # Ordinal ranks for ties, preserving their input order.
  # Work in sorted order since only the pseudo-observation distribution is used.
  p <- seq(0, 1, length.out = length(o))
  pseudo <- sort(o) + at_probability(sort(t$value), p) - at_probability(sort(h), p)
  idx <- order(t$value, method = "radix")
  xs <- t$value[idx]
  ys <- sort(pseudo)
  a <- normal_fit(xs)
  b <- normal_fit(ys)
  fallback <- max(a$ks, b$ks) > threshold
  if (fallback) {
    mapped <- at_probability(ys, seq(0, 1, length.out = length(xs)))
  } else {
    mapped <- b$mu + (xs - a$mu) * b$sd / a$sd
  }
  adjusted <- numeric(length(mapped))
  adjusted[idx] <- mapped
  list(value = adjusted + t$trend, fallback = fallback)
}
window_plan <- function(obs_axis, hist_axis, target_axis) {
  lapply(list(obs_axis, hist_axis, target_axis), validate_axis)
  # ibicus RunningWindowOverDaysOfYear uses modulus 366, including for a
  # 360/365-day model. A missing DOY simply contributes no observations.
  lapply(sort(unique(target_axis$doy)), function(day) {
    days <- ((day + (-15:15) - 1L) %% 366L) + 1L
    t <- which(target_axis$doy %in% days)
    out <- which(target_axis$doy == day)
    list(
      o = which(obs_axis$doy %in% days), h = which(hist_axis$doy %in% days),
      t = t, out = out, keep = match(out, t)
    )
  })
}
adjust_tas <- function(obs, hist, target, obs_axis, hist_axis, target_axis,
                       plan = window_plan(obs_axis, hist_axis, target_axis), threshold = .15) {
  stopifnot(
    length(obs) == nrow(obs_axis), length(hist) == nrow(hist_axis),
    length(target) == nrow(target_axis), all(is.finite(c(obs, hist, target)))
  )
  output <- rep(NA_real_, length(target))
  fallback <- logical(length(plan))
  for (i in seq_along(plan)) {
    w <- plan[[i]]
    block <- adjust_window(
      obs[w$o], hist[w$h], target[w$t],
      obs_axis$year[w$o], hist_axis$year[w$h], target_axis$year[w$t], threshold
    )
    output[w$out] <- block$value[w$keep]
    fallback[i] <- block$fallback
  }
  stopifnot(all(is.finite(output)))
  list(value = output, empirical_fraction = mean(fallback))
}
