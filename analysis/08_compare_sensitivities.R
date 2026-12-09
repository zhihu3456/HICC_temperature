# Compare fixed demography and capped heat RR with the main analysis within paired draws.
# Reads: work/areas/index.csv and the area-model draws from 06
# Writes: results/paired_difference.csv.gz

library(data.table)
library(foreach)
source("functions/settings.R")
source("functions/area_draws.R")
source("functions/period_totals.R")
source("functions/metrics.R")
source("functions/uncertainty.R")
source("functions/parallel.R")
register_workers()

dir.create("results", recursive = TRUE, showWarnings = FALSE)

areas <- fread("work/areas/index.csv")
differences <- foreach(area = areas$area) %dopar% {
  periods <- period_totals(read_area_draws(area))
  # Both sensitivities minus A are calculated before uncertainty is summarised.
  net <- add_metrics(periods[period %in% c("Mid", "Late")], "Net")
  keys <- c("period", "scenario", "model", "draw")
  main <- net[scheme == "A", c(keys, "ED", "EF", "EDR"), with = FALSE]
  contrasts <- merge(net[scheme != "A"], main, by = keys, suffixes = c("", ".main"))
  for (m in c("ED", "EF", "EDR")) set(contrasts, j = m, value = contrasts[[m]] - contrasts[[paste0(m, ".main")]])
  summarise_metrics(contrasts, c("period", "scenario", "scheme"), c("ED", "EF", "EDR"))
}
write_area_result(differences, areas, "results/paired_difference.csv.gz")
