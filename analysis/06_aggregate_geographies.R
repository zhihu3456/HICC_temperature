# Sum mortality and denominators within each matched geographical draw.
# Reads: work/SimGCM*.rds (05), data/countries.csv
# Writes: work/areas/index.csv and one area-model RDS in work/areas/

library(data.table)
source("functions/settings.R")

dir.create("work/areas", recursive = TRUE, showWarnings = FALSE)

keys <- c("scheme", "scenario", "year", "draw")
groups <- c("country", "region", "continent", "income", "global")
map <- fread("data/countries.csv")
map[, global := "Global"]
for (model in GCM) {
  country <- merge(readRDS(model_file("work", model)), map, by = "country")
  for (level in groups) {
    by_area <- country[, lapply(.SD, sum), by = c(level, keys), .SDcols = FIELDS]
    setnames(by_area, level, "area")
    set(by_area, j = "level", value = level)
    for (name in unique(by_area$area)) {
      saveRDS(by_area[area == name], file.path("work/areas", paste0(name, "_", model, ".rds")), compress = FALSE)
    }
  }
}

# Preserve the order and hierarchy used by the downstream analyses.
index <- rbindlist(lapply(groups, function(level) {
  data.table(area = unique(map[[level]]), level = level)
}))
stopifnot(!anyDuplicated(index$area))
fwrite(index, "work/areas/index.csv")
