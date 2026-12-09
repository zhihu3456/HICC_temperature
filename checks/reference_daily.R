# INPUT: Two matched daily log-RR vectors for one country–grid portion/year/GCM/draw.
# OUTPUT: Factual, counterfactual and HICC excess deaths for cold, heat and both.

calculate_excess <- function(log_factual, log_natural, hot_factual, hot_natural,
                             annual_deaths, attenuation) {
  stopifnot(
    length(log_factual) > 0, length(log_factual) == length(log_natural),
    length(hot_factual) == length(log_factual), length(hot_natural) == length(log_factual),
    all(is.finite(c(log_factual, log_natural, annual_deaths, attenuation))),
    !anyNA(c(hot_factual, hot_natural)), annual_deaths >= 0,
    attenuation >= 0, attenuation <= 1
  )
  # Production uses RR >= 1 before annual calibration, separately for each climate.
  log_factual <- pmax(log_factual, 0)
  log_natural <- pmax(log_natural, 0)

  # In ordinary units: reference = annual_deaths / sum(exp(log_factual)).
  # Subtracting a shared constant before exponentiating gives the same ED even
  # when the factual RR is large. Both climates must use the factual denominator.
  offset <- max(log_factual)
  normalisation <- sum(exp(log_factual - offset))
  reference <- annual_deaths * exp(-offset) / normalisation
  excess_by_day <- function(log_rr) {
    if (annual_deaths == 0) {
      return(numeric(length(log_rr)))
    }
    scaled_excess <- exp(log_rr - offset) - exp(-offset)
    annual_deaths * (scaled_excess / normalisation)
  }

  split_excess <- function(daily, hot) {
    cold <- sum(daily[!hot])
    heat <- sum(daily[hot]) * (1 - attenuation)
    c(cold = cold, heat = heat, all = cold + heat)
  }
  factual <- split_excess(excess_by_day(log_factual), hot_factual)
  counterfactual <- split_excess(excess_by_day(log_natural), hot_natural)
  stopifnot(all(is.finite(c(factual, counterfactual))))
  data.frame(
    component = names(factual), factual, counterfactual,
    net = factual - counterfactual, daily_reference = reference, row.names = NULL
  )
}

heat_attenuation <- function(year, terminal_fraction) {
  stopifnot(year >= 2000, year <= 2100, terminal_fraction >= 0, terminal_fraction <= 1)
  terminal_fraction * max(0, year - 2021) / (2100 - 2021)
}
