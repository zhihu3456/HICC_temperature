# Predict location-specific grid curves, MMT, tail risks and paired coefficient draws.
# Reads: models/meta_reml.rds (03), data/meta_predictors.feather, grid and portion IDs, and daily reference Feather
# Writes: models/grid_curves.rds, results/grid_temperature_limits.csv and results/rr_percentiles.csv

library(data.table)
library(mixmeta)
source("functions/settings.R")
source("climate/grid_files.R")

dir.create("models", recursive = TRUE, showWarnings = FALSE)
dir.create("results", recursive = TRUE, showWarnings = FALSE)

N_DRAW <- as.integer(Sys.getenv("HICC_DRAWS", "50"))
stopifnot(is.finite(N_DRAW), N_DRAW >= 2L)

meta <- readRDS("models/meta_reml.rds")
source("functions/meta_predictors.R")
grid <- fread("data/grid.csv")
parts <- fread("data/grid_country_portions.csv")
predictors <- read_meta_predictors("grid", grid$grid)
stopifnot(identical(grid$grid, seq_len(nrow(grid))), identical(parts$portion, seq_len(nrow(parts))))
reference_years <- grid_calendar("reference")$year
# Summarise the 2000–2019 daily reference separately for each physical cell.
quantiles <- matrix(NA_real_, 101L, nrow(grid))
for (ids in grid_blocks(grid$grid)) {
  observed <- read_reference(ids)[reference_years <= 2019, , drop = FALSE]
  quantiles[, ids] <- apply(observed, 2, quantile, probs = 0:100 / 100)
}
# In this synthetic geography, portion-specific predictors equal the cell predictors.
# Draws are generated per portion and held fixed across models, worlds and years.
pred <- predict(meta, newdata = predictors, vcov = TRUE, format = "list")
curves <- lapply(seq_len(nrow(parts)), function(i) {
  g <- parts$grid[i]
  pars <- pred[[g]]
  p <- quantiles[, g]
  b <- basis(p, p)
  mmt <- p[which.min((b %*% pars$fit)[2:100]) + 1L]
  set.seed(SEED + 20000L + i)
  beta <- cbind(fit = as.numeric(pars$fit), t(MASS::mvrnorm(N_DRAW, pars$fit, pars$vcov)))
  contrast <- sweep(b[c(2, 100), , drop = FALSE], 2, as.numeric(basis(mmt, p)), "-")
  logrr <- as.numeric(contrast %*% pars$fit)
  se <- sqrt(diag(contrast %*% pars$vcov %*% t(contrast)))
  list(
    p = p, mmt = as.numeric(mmt), beta = beta, cov = pars$vcov,
    rr = data.table(tail = c("Cold P1", "Heat P99"), rr = exp(logrr), lo = exp(logrr - 1.96 * se), hi = exp(logrr + 1.96 * se))
  )
})
grid[, historical_min_C := quantiles[1L, grid]]
grid[, historical_max_C := quantiles[101L, grid]]
fwrite(grid[, .(grid, historical_min_C, historical_max_C)], "results/grid_temperature_limits.csv")
saveRDS(curves, "models/grid_curves.rds")
fwrite(rbindlist(lapply(seq_along(curves), function(i) {
  cbind(parts[i, .(portion, grid, country)], mmt = curves[[i]]$mmt, curves[[i]]$rr)
})), "results/rr_percentiles.csv")
