required_target <- function(net, slope) {
  ifelse(net <= 0, 0, ifelse(slope > 0, net / slope, Inf))
}
