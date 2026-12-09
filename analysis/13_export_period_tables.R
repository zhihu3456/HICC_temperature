# Extract global period estimates and rank countries by each net mortality metric.
# Reads: results/period.csv.gz (07)
# Writes: results/global_period_summary.csv and results/country_rank.csv

library(data.table)

period <- fread("results/period.csv.gz")
fwrite(
  period[level == "global" & component == "Net" & metric %in% c("ED", "EF", "EDR")],
  "results/global_period_summary.csv"
)
rank <- period[scheme == "A" & level == "country" & component == "Net" &
  metric %in% c("ED", "EF", "EDR", "share")]
rank[, rank := frank(-estimate, ties.method = "min"), by = .(period, scenario, metric)]
setorder(rank, metric, scenario, period, rank, area)
fwrite(rank, "results/country_rank.csv")
