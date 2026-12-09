# Fit city-specific temperature–mortality curves and reduce over lag.
# Reads: data/city_days.feather and data/cities.csv
# Writes: models/city_coefficients.rds, results/included_cities.csv

library(data.table)
library(foreach)
source("functions/settings.R")
source("functions/parallel.R")
register_workers()

dir.create("models", recursive = TRUE, showWarnings = FALSE)
dir.create("results", recursive = TRUE, showWarnings = FALSE)

# PURPOSE: Fit one daily time-series model per location, then reduce over lag.
# INPUT: locationID, date, tas (degrees Celsius), death.all (daily deaths).
# OUTPUT: One row per location with cumulative coefficients and covariance.

fit_location <- function(series) {
  series <- series[order(series$date), ]
  stopifnot(!anyNA(series$date), !anyDuplicated(series$date))
  # Deleting a missing calendar day changes the interpretation of every lag.
  if (any(diff(series$date) != 1)) stop("Non-contiguous calendar: ", series$locationID[1])
  temperature <- series$tas
  stopifnot(all(is.finite(temperature)))
  exposure_basis <- list(
    fun = "ns", knots = quantile(temperature, c(.10, .75, .90)),
    Boundary.knots = range(temperature)
  )
  lag_basis <- list(fun = "ns", knots = dlnm::logknots(21, 3))
  cb_temp <- dlnm::crossbasis(temperature, lag = 21, argvar = exposure_basis, arglag = lag_basis)
  series$weekday <- factor(weekdays(series$date))
  trend_df <- 8L * length(unique(format(series$date, "%Y")))
  model <- tryCatch(
    glm(death.all ~ cb_temp + weekday + splines::ns(as.numeric(date), df = trend_df),
      data = series, family = quasipoisson()
    ),
    error = function(error) error
  )

  covariance_index <- which(lower.tri(matrix(0, 4, 4), diag = TRUE), arr.ind = TRUE)
  covariance_names <- sprintf("v%d%d", covariance_index[, 1], covariance_index[, 2])
  parameters <- setNames(rep(NA_real_, 14L), c(paste0("b", 1:4), covariance_names))
  converged <- inherits(model, "glm") && isTRUE(model$converged)
  if (converged) {
    cumulative <- dlnm::crossreduce(cb_temp, model, cen = median(temperature))
    parameters[] <- c(coef(cumulative), vcov(cumulative)[covariance_index])
  }
  status <- if (inherits(model, "error")) {
    conditionMessage(model)
  } else if (!converged) {
    "GLM did not converge"
  } else {
    "Converged"
  }

  data.frame(
    locationID = series$locationID[1], cause = "death.all", t(parameters),
    totdeath = sum(series$death.all, na.rm = TRUE), conv = converged, status = status
  )
}

cities <- fread("data/cities.csv")
daily <- as.data.table(arrow::read_feather("data/city_days.feather"))
daily[, date := as.Date(date)]
ids <- cities$locationID
stopifnot(!anyDuplicated(ids), setequal(ids, daily$locationID))
first <- foreach(id = ids, .combine = rbind) %dopar% fit_location(as.data.frame(daily[locationID == id]))
stopifnot(all(first$conv), all(is.finite(as.matrix(first[, paste0("b", 1:4)]))))
saveRDS(first, "models/city_coefficients.rds")
coverage <- daily[, .(days = .N, deaths = sum(death.all), start_date = min(date),
                       end_date = max(date)), by = locationID]
fwrite(merge(cities, coverage, by = "locationID"), "results/included_cities.csv")
