# Plot annual global net mortality and validation-period temperature quantiles.
# Reads: results/annual.csv.gz (07), results/climate_distribution.csv (12)
# Writes: results/global_net_EDR.pdf and results/global_temperature_quantiles.pdf

library(data.table)
source("functions/settings.R")

annual <- fread("results/annual.csv.gz")[level == "global" & component == "Net" & metric == "EDR"]
history <- annual[scenario == "Historical"][order(year)]
colors <- c("#00796b", "#3066a3", "#b44831")
pdf("results/global_net_EDR.pdf", width = 8.4, height = 4.6)

plot(history$year, history$estimate,
  type = "n", xlim = c(2000, 2100),
  ylim = range(c(annual$estimate, 0)), xlab = "Year",
  ylab = "Net excess deaths per 100,000 person-years",
  main = "Synthetic global net mortality"
)
abline(h = 0, col = "grey72", lty = 2)
lines(history$year, history$estimate, lwd = 2)
for (i in seq_along(SSP)) {
  x <- rbind(tail(history, 1), annual[scenario == SSP[i]][order(year)])
  lines(x$year, x$estimate, col = colors[i], lwd = 2)
}
legend("topleft", c("Historical", SSP), col = c("black", colors), lwd = 2, bty = "n")
dev.off()
q <- fread("results/climate_distribution.csv")[period == "Validation",
  .(reference = mean(reference), raw = mean(raw), factual = mean(factual)),
  by = prob
][order(prob)]
pdf("results/global_temperature_quantiles.pdf", width = 6.8, height = 4.5)
matplot(100 * q$prob, q[, .(reference, raw, factual)],
  type = "l", lty = c(1, 3, 2), lwd = 2,
  col = c("black", "#ad6428", "#3066a3"), xlab = "Percentile",
  ylab = "Daily mean temperature (°C)", main = "Synthetic global temperature, 2015-2019"
)
legend("topleft", c("Reference", "Raw model", "Adjusted model"),
  lty = c(1, 3, 2),
  col = c("black", "#ad6428", "#3066a3"), lwd = 2, bty = "n"
)
dev.off()
