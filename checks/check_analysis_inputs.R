# Check public input keys and compare static temperature predictors to the daily data.
library(data.table)
source("functions/meta_predictors.R")
source("climate/grid_files.R")

cities <- fread("data/cities.csv")
grids <- fread("data/grid.csv")
countries <- fread("data/countries.csv")
parts <- fread("data/grid_country_portions.csv")
annual <- as.data.table(arrow::read_feather("data/annual_demography.feather"))
static <- as.data.table(arrow::read_feather("data/meta_predictors.feather"))
stopifnot(identical(names(static), c("unit", "location_id", "continent", "zone", "gdp_pc", "avgtas", "rangetas")),
          setequal(static$unit, c("city", "grid")), nrow(static) == nrow(grids) + nrow(cities))
daily <- as.data.table(arrow::read_feather("data/city_days.feather"))
setorder(daily, locationID, date)
stopifnot(identical(names(daily), c("locationID", "date", "tas", "death.all")),
          !anyNA(daily), all(is.finite(daily$tas)), all(daily$death.all >= 0),
          all(daily$death.all == floor(daily$death.all)),
          !anyDuplicated(cities$locationID), setequal(cities$locationID, daily$locationID),
          !anyDuplicated(grids$grid), setequal(grids$grid, parts$grid),
          !anyDuplicated(countries$country), !anyDuplicated(parts$portion),
          !anyDuplicated(parts, by = c("grid", "country")),
          all(c(cities$country, grids$country, parts$country) %in% countries$country),
          all(parts$land_share > 0 & parts$land_share <= 1),
          all(abs(parts[, sum(land_share), by = grid]$V1 - 1) < 1e-12),
          !anyDuplicated(annual, by = c("portion", "scenario", "year")),
          setequal(annual$portion, parts$portion))
site_summary <- daily[, .(avgtas = mean(tas), rangetas = diff(range(tas)),
                          continuous = all(diff(as.Date(date)) == 1)), by = locationID]
site_preds <- read_meta_predictors("city", site_summary$locationID)
grid_preds <- read_meta_predictors("grid", grids$grid)
site_country <- cities$country[match(site_summary$locationID, cities$locationID)]
stopifnot(all(site_summary$continuous),
          identical(site_preds$continent, countries$continent[match(site_country, countries$country)]),
          identical(grid_preds$continent, countries$continent[match(grids$country, countries$country)]),
          max(abs(site_summary$avgtas - site_preds$avgtas)) < 1e-10,
          max(abs(site_summary$rangetas - site_preds$rangetas)) < 1e-10)
keep <- grid_calendar("reference")$year <= 2019
for (ids in grid_blocks(grids$grid)) {
  obs <- read_reference(ids)[keep, , drop = FALSE]
  row <- match(ids, grids$grid)
  stopifnot(max(abs(colMeans(obs) - grid_preds$avgtas[row])) < 1e-10,
            max(abs(apply(obs, 2, function(tas) diff(range(tas))) - grid_preds$rangetas[row])) < 1e-10)
}
message("Verified site and grid predictors, daily series, geographic joins and annual demography.")
