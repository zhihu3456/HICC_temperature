add_metrics <- function(x, component) {
  x <- copy(x)
  factual <- switch(component,
    Heat = x$FH,
    Cold = x$FC,
    Net = x$FH + x$FC
  )
  natural <- switch(component,
    Heat = x$NH,
    Cold = x$NC,
    Net = x$NH + x$NC
  )
  x[, ED := (factual - natural) / years]
  x[, EF := 100 * divide(factual - natural, deaths)]
  x[, EDR := 1e5 * divide(factual - natural, pop)]
  x[, share := 100 * divide(factual - natural, factual)]
  x[, factual_ED := factual / years]
  x[, natural_ED := natural / years]
  x[, factual_EF := 100 * divide(factual, deaths)]
  x[, natural_EF := 100 * divide(natural, deaths)]
  x[, factual_EDR := 1e5 * divide(factual, pop)]
  x[, natural_EDR := 1e5 * divide(natural, pop)]
  if (component == "Heat") {
    x[, above_max_pct := 100 * divide(above, FH)]
  }
  x[, component := component]
  x
}
