# Each column of temperatures is one complete year of daily, adjusted °C values.
# Each column of beta is the fitted curve (first) or a matched coefficient draw.
daily_risk_by_year <- function(temperatures, curve) {
  stopifnot(all(is.finite(temperatures)), nrow(temperatures) %in% c(360L, 365L, 366L))
  n_year <- ncol(temperatures)
  n_draw <- ncol(curve$beta)
  cold <- heat_within <- heat_above <- matrix(0, n_year, n_draw)
  n_above <- integer(n_year)
  upper <- unname(curve$p[101])
  stopifnot(upper >= curve$mmt)
  anchor <- as.numeric(basis(curve$mmt, curve$p))

  # Process a few years together to bound memory, keeping every daily temperature.
  for (start in seq.int(1L, n_year, by = 12L)) {
    years <- start:min(start + 11L, n_year)
    tas <- as.vector(temperatures[, years, drop = FALSE])
    design <- sweep(basis(tas, curve$p), 2L, anchor, "-")
    risk <- expm1(pmax(design %*% curve$beta, 0))
    # Three disjoint groups preserve heat above the cap for the sensitivity analysis.
    group <- 1L + (tas > curve$mmt) + (tas > upper)
    year <- rep(seq_along(years) - 1L, each = nrow(temperatures))
    index <- 3L * year + group
    totals <- matrix(0, 3L * length(years), n_draw)
    observed <- rowsum(risk, index, reorder = FALSE)
    totals[as.integer(rownames(observed)), ] <- observed
    cold[years, ] <- totals[seq.int(1L, nrow(totals), by = 3L), , drop = FALSE]
    heat_within[years, ] <- totals[seq.int(2L, nrow(totals), by = 3L), , drop = FALSE]
    heat_above[years, ] <- totals[seq.int(3L, nrow(totals), by = 3L), , drop = FALSE]
    n_above[years] <- tabulate(1L + year[tas > upper], nbins = length(years))
  }
  at_cap <- as.numeric((basis(upper, curve$p) - anchor) %*% curve$beta)
  capped_above <- outer(n_above, expm1(pmax(at_cap, 0)))
  list(cold = cold, heat = heat_within + heat_above, above = heat_above,
       heat_capped = heat_within + capped_above, above_capped = capped_above,
       days = nrow(temperatures))
}

# Match climates by year and draw. Calibrate the same reference for both worlds
# against factual deaths for this scheme before applying any heat adaptation.
annual_mortality <- function(factual, natural, rows, source_year, demo, scheme) {
  natural_rows <- source_year[rows]
  cap <- scheme == "Cap"
  heat <- if (cap) "heat_capped" else "heat"
  above <- if (cap) "above_capped" else "above"
  fh <- factual[[heat]][rows, , drop = FALSE]
  fc <- factual$cold[rows, , drop = FALSE]
  deaths <- if (scheme == "B") demo$deaths_B[rows] else demo$deaths[rows]
  pop <- if (scheme == "B") demo$pop_B[rows] else demo$pop[rows]
  stopifnot(factual$days == natural$days)
  total_rr <- factual$days + fh + fc
  reference <- deaths / total_rr
  stopifnot(all(is.finite(reference)), max(abs(reference * total_rr - deaths)) < 1e-6)
  data.table(FH = as.vector(reference * fh), FC = as.vector(reference * fc),
             NH = as.vector(reference * natural[[heat]][natural_rows, , drop = FALSE]),
             NC = as.vector(reference * natural$cold[natural_rows, , drop = FALSE]),
             above = as.vector(reference * factual[[above]][rows, , drop = FALSE]),
             pop = rep(pop, ncol(fh)), deaths = rep(deaths, ncol(fh)))
}

