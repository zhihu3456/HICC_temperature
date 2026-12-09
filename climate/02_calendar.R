# For a fixed set of complete years the Python worker uses the same schedule
# for every model with that calendar. The bundled lookup reproduces its NumPy
# PCG64 seed exactly, without any Python dependency at runtime.
calendar_days <- function(year, calendar) {
  switch(calendar,
    "360_day" = rep(360L, length(year)),
    noleap = ,
    "365_day" = rep(365L, length(year)),
    all_leap = ,
    "366_day" = rep(366L, length(year)),
    standard = ,
    gregorian = ,
    proleptic_gregorian = 365L + as.integer(year %% 4 == 0 & (year %% 100 != 0 | year %% 400 == 0)),
    julian = 365L + as.integer(year %% 4 == 0),
    stop("Unsupported CF calendar: ", calendar)
  )
}
calendar_axis <- function(years, calendar) {
  lens <- calendar_days(years, calendar)
  data.frame(year = rep(years, lens), doy = sequence(lens))
}
natural_schedule <- function(calendar, path = "climate/histnat_schedule.csv") {
  table <- read.csv(path)
  year <- 2021:2100
  lengths <- calendar_days(year, calendar)
  mode <- if (all(lengths == 360L)) "360_day" else if (all(lengths == 365L)) "noleap" else if (all(lengths == 366L)) "all_leap" else if (calendar == "julian") "julian" else "gregorian"
  s <- table[table$calendar == mode, ]
  stopifnot(
    identical(s$target_year, year), all(s$source_histnat_year %in% 2000:2020),
    all(calendar_days(s$source_histnat_year, calendar) == lengths)
  )
  s
}
