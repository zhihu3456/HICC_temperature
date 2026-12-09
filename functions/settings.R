# Settings for the synthetic analysis. Paths are relative to HICC_analysis.Rproj.
setDTthreads(1L)
SEED <- 8173L
GCM <- sprintf("SimGCM%02d", 1:10)
SSP <- c("SSP1-2.6", "SSP2-4.5", "SSP3-7.0")
YEAR <- data.table(
  scenario = c(rep("Historical", 21), rep(SSP, each = 80)),
  year = c(2000:2020, rep(2021:2100, 3))
)
PERIOD <- list(Historical = 2011:2020, Mid = 2041:2050, Late = 2091:2100)
GROUPS <- c("Africa", "Americas", "Asia", "Europe", "Oceania")
# Categorical predictor for the epidemiological meta-regression.
ZONE <- LETTERS[1:5]
FIELDS <- c("FH", "FC", "NH", "NC", "above", "pop", "deaths")

basis <- function(t, percentiles) {
  splines::ns(t, knots = percentiles[c(11, 76, 91)], Boundary.knots = percentiles[c(1, 101)])
}
divide <- function(x, y) fifelse(y != 0, x / y, NA_real_)
# Point + draw column zero follows the paper convention (draw 0 = fitted curve).
model_file <- function(folder, gcm) file.path(folder, paste0(gcm, ".rds"))
