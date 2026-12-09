# Calendar names follow the time coordinate in the study's CMIP6 files.
calendar_days <- function(year, calendar) {
  switch(calendar,
    noleap = ,
    "365_day" = rep(365L, length(year)),
    standard = ,
    gregorian = ,
    proleptic_gregorian = {
      leap <- year %% 4 == 0 & (year %% 100 != 0 | year %% 400 == 0)
      365L + as.integer(leap)
    },
    stop("Calendar not used by the study models: ", calendar)
  )
}

calendar_axis <- function(years, calendar) {
  lengths <- calendar_days(years, calendar)
  data.frame(year = rep(years, lengths), doy = sequence(lengths))
}

natural_schedule <- function(calendar, path = "climate/histnat_schedule.csv") {
  study <- read.csv(path)
  years <- 2021:2100
  lengths <- calendar_days(years, calendar)

  # The study models with the same year lengths used the same source years.
  # The synthetic example uses the common schedule of the five no-leap models.
  if (all(lengths == 365L)) {
    aliases <- c("noleap", "365_day")
    schedule_calendar <- "noleap"
  } else {
    aliases <- c("standard", "gregorian", "proleptic_gregorian")
    schedule_calendar <- "gregorian"
  }
  columns <- c("target_year", "source_histnat_year", "n_days", "seed")
  schedule <- unique(study[study$calendar %in% aliases, columns])
  schedule <- schedule[order(schedule$target_year), ]
  stopifnot(
    identical(schedule$target_year, years),
    identical(schedule$n_days, lengths),
    all(schedule$source_histnat_year %in% 2000:2020),
    all(calendar_days(schedule$source_histnat_year, calendar) == lengths)
  )
  data.frame(calendar = schedule_calendar, schedule, row.names = NULL)
}
