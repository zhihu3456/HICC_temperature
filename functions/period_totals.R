period_totals <- function(x) {
  definitions <- c(PERIOD, list(Early = 2000:2010, Historical_all = 2000:2020, Future_all = 2021:2100))
  rbindlist(lapply(names(definitions), function(p) {
    wanted <- definitions[[p]]
    x[year %in% wanted, c(list(years = uniqueN(year)), lapply(.SD, sum)),
      by = .(scenario, scheme, model, draw), .SDcols = FIELDS
    ][years == length(definitions[[p]])][, period := p]
  }))
}
