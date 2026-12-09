# Pool city coefficients in the multivariate meta-regression.
# Reads: models/city_coefficients.rds (02) and data/meta_predictors.feather
# Writes: models/meta_reml.rds and checks/meta_design.csv

library(data.table)

dir.create("models", recursive = TRUE, showWarnings = FALSE)
dir.create("checks", recursive = TRUE, showWarnings = FALSE)

first <- readRDS("models/city_coefficients.rds")
source("functions/meta_predictors.R")
sites <- read_meta_predictors("city", first$locationID)
formula <- ~ continent + zone + gdp_pc + avgtas + rangetas
design <- model.matrix(formula, sites)
stopifnot(qr(design)$rank == ncol(design))
estimates <- as.matrix(first[, paste0("b", 1:4)])
covariance <- as.matrix(first[, grep("^v[0-9]", names(first))])
meta <- mixmeta::mixmeta(estimates ~ continent + zone + gdp_pc + avgtas + rangetas,
  S = covariance, data = sites, method = "reml", bscov = "unstr"
)
stopifnot(isTRUE(meta$converged))
saveRDS(meta, "models/meta_reml.rds")
fwrite(data.table(
  cities = nrow(sites), coefficients_per_city = ncol(estimates),
  design_columns = ncol(design), design_rank = qr(design)$rank,
  reml_converged = isTRUE(meta$converged)
), "checks/meta_design.csv")
