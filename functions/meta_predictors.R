# One row per location. Match the predictor rows to the coefficient or grid order.
read_meta_predictors <- function(unit, ids) {
  table <- as.data.frame(arrow::read_feather("data/meta_predictors.feather"))
  table <- table[table$unit == unit, ]
  stopifnot(!anyDuplicated(table$location_id), !anyDuplicated(ids),
            setequal(table$location_id, as.character(ids)))
  rows <- match(as.character(ids), table$location_id)
  predictors <- table[rows, c("continent", "zone", "gdp_pc", "avgtas", "rangetas")]
  stopifnot(!anyNA(predictors), all(is.finite(as.matrix(predictors[3:5]))),
            all(predictors$rangetas > 0))
  rownames(predictors) <- NULL
  predictors
}
