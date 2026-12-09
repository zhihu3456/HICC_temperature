# Select the backend only when a script actually uses foreach.
register_workers <- function() {
  workers <- as.integer(Sys.getenv("HICC_WORKERS", "1"))
  stopifnot(length(workers) == 1L, is.finite(workers), workers >= 1L)
  if (.Platform$OS.type == "windows" || workers == 1L) {
    foreach::registerDoSEQ()
  } else {
    doParallel::registerDoParallel(cores = workers)
  }
}
