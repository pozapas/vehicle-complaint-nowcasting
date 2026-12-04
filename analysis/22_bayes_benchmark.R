# W6 (route A2): hierarchical Bayesian nowcast with the NobBS model file via rjags.
#
#   Rscript analysis/22_bayes_benchmark.R <project_root>
#
# Implements prereg/W6_bayes.md (frozen) with Amendment 1 and Deviation 1 to Section 7.
# Reads the triangles written by analysis/22a_export_triangles.py. Pilot at origin 2020-12
# chooses one global draw rung (logged before any evaluation fit); then 30 evaluation origins x
# 6 streams on 4 processes. Outputs results/extended/w6/bayes_fits.csv, bayes_diagnostics.csv,
# bayes_log.txt.

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[1] else getwd()
out_dir <- file.path(root, "results", "extended", "w6")
tri_dir <- file.path(out_dir, "triangles")
log_file <- file.path(out_dir, "bayes_log.txt")
logmsg <- function(...) {
  m <- paste0(format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "  ", paste0(...))
  cat(m, "\n"); cat(m, "\n", file = log_file, append = TRUE)
}

suppressMessages({ library(rjags); library(posterior); library(parallel) })
model_file <- system.file("JAGS", "nowcastPois.txt", package = "NobBS")
sha <- system2("certutil", c("-hashfile", shQuote(model_file), "SHA256"), stdout = TRUE)[2]
sha <- gsub(" ", "", sha)
stopifnot(file.size(model_file) == 557,
          tolower(sha) == "aaa4a7730bb3470e28f1c76732385b4276ce11609adf763d345b55cc95af4882")

STREAMS <- c("Y3", "Y1", "Y2", "severe", "Y0", "all")          # priority order = stream index 1..6
GRID <- c(0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975)
RUNGS <- c(3334, 6667, 13334)
eval_origins <- format(seq(as.Date("2021-01-01"), as.Date("2023-06-01"), by = "month"), "%Y-%m")

fit_one <- function(origin, stream, rung, origin_index, mult = 1, model_file) {
  suppressMessages({ library(rjags); library(posterior) })
  tri <- as.matrix(read.csv(file.path(tri_dir, sprintf("tri_%s_%s.csv", origin, stream)), header = FALSE))
  dimnames(tri) <- NULL
  stopifnot(all(dim(tri) == c(97, 37)))
  for (t in 1:97) for (j in 1:37) if (t + (j - 1) > 97) tri[t, j] <- NA
  stopifnot(sum(is.na(tri)) == 666)
  data <- list(Today = 97, D = 36, n = tri, m = rep(0, 97), alpha1.mean.prior = 0,
               alpha1.prec.prior = 0.001, alphat.rate.prior = 0.001, alphat.shape.prior = 0.001,
               beta.priors = rep(0.1, 37))
  s_idx <- match(stream, STREAMS)
  inits <- lapply(1:3, function(ch) list(.RNG.name = "base::Mersenne-Twister",
                                         .RNG.seed = 100000 * s_idx + 100 * origin_index + ch))
  t0 <- Sys.time()
  m <- jags.model(model_file, data = data, n.chains = 3, n.adapt = 1000, inits = inits, quiet = TRUE)
  update(m, n.iter = rung * mult, progress.bar = "none")
  smp <- coda.samples(m, c("sum.n", "alpha", "beta.logged", "tau2.alpha"), n.iter = rung * mult,
                      progress.bar = "none")
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  dr <- as_draws_array(smp)
  diag_of <- function(vars) {
    sub <- subset_draws(dr, variable = vars)
    res <- lapply(variables(sub), function(v) {
      x <- extract_variable_matrix(sub, v)
      if (all(x == x[1])) return(c(rhat = 1, ess = Inf, const = 1))
      c(rhat = rhat(x), ess = ess_bulk(x), const = 0)
    })
    mat <- do.call(rbind, res)
    data.frame(variable = variables(sub), mat, row.names = NULL)
  }
  dec_vars <- c(sprintf("sum.n[%d]", 73:97), sprintf("alpha[%d]", 73:97), "tau2.alpha")
  d_dec <- diag_of(dec_vars)
  d_beta <- diag_of(sprintf("beta.logged[%d]", 1:37))
  ok <- all(d_dec$rhat <= 1.05 & d_dec$ess >= 400)
  sn <- as_draws_matrix(subset_draws(dr, variable = sprintf("sum.n[%d]", 73:97)))
  q <- t(apply(sn, 2, quantile, probs = GRID, type = 7))
  colnames(q) <- c("q025", "q05", "q10", "q25", "q50", "q75", "q90", "q95", "q975")
  est <- data.frame(origin = origin, stream = stream, t = 73:97, h = 97 - (73:97), q,
                    point = q[, "q50"], row.names = NULL)
  list(est = est, ok = ok, secs = secs,
       diag = data.frame(origin = origin, stream = stream, mult = mult, rung = rung, secs = secs,
                         converged = ok, dec_max_rhat = max(d_dec$rhat), dec_min_ess = min(d_dec$ess),
                         beta_max_rhat = max(d_beta$rhat), beta_min_ess = min(d_beta$ess),
                         beta_fail_share = mean(d_beta$rhat > 1.05 | d_beta$ess < 400)))
}

# ---------------------------------------------------------------- pilot (Amendment 1 item 8)
logmsg("W6 Bayesian benchmark start; model sha ", sha)
chosen <- NA
pilot_diag <- list()
for (r in RUNGS) {
  res <- lapply(STREAMS, function(s) fit_one("2020-12", s, r, 0, 1, model_file))
  pd <- do.call(rbind, lapply(res, `[[`, "diag")); pd$phase <- "pilot"
  pilot_diag[[length(pilot_diag) + 1]] <- pd
  logmsg(sprintf("pilot rung %d: converged %d of 6; seconds %s", r, sum(pd$converged),
                 paste(round(pd$secs), collapse = ",")))
  if (all(pd$converged)) { chosen <- r; break }
}
if (is.na(chosen)) chosen <- tail(RUNGS, 1)
pd <- tail(pilot_diag, 1)[[1]]
proj_h <- sum(pd$secs) * 30 * 1.5 / 4 / 3600
logmsg(sprintf("CHOSEN RUNG %d draws per chain (logged before any evaluation fit); projection %.1f h", chosen, proj_h))
streams_run <- STREAMS
origins_run <- eval_origins
while (proj_h > 72 && length(streams_run) > 1) {
  streams_run <- head(streams_run, -1)
  proj_h <- sum(pd$secs[pd$stream %in% streams_run]) * 30 * 1.5 / 4 / 3600
}
if (proj_h > 72) { origins_run <- eval_origins[seq(1, 30, by = 2)] }
logmsg("streams run: ", paste(streams_run, collapse = ","), "; origins: ", length(origins_run))

# ---------------------------------------------------------------- evaluation fits
jobs <- expand.grid(stream = streams_run, origin = origins_run, stringsAsFactors = FALSE)
cl <- makeCluster(4)
clusterExport(cl, c("fit_one", "tri_dir", "STREAMS", "GRID", "model_file", "chosen", "eval_origins", "jobs"))
results <- parLapply(cl, seq_len(nrow(jobs)), function(i) {
  o <- jobs$origin[i]; s <- jobs$stream[i]; oi <- match(o, eval_origins)
  r1 <- fit_one(o, s, chosen, oi, 1, model_file)
  if (r1$ok) return(c(r1, list(excluded = FALSE)))
  r4 <- fit_one(o, s, chosen, oi, 4, model_file)
  c(r4, list(excluded = !r4$ok, first = list(r1$diag)))
})
stopCluster(cl)
est <- do.call(rbind, lapply(results, function(x) cbind(x$est, excluded = x$excluded)))
dg <- do.call(rbind, lapply(results, function(x) cbind(x$diag, excluded = x$excluded)))
dg$phase <- "evaluation"
write.csv(est, file.path(out_dir, "bayes_fits.csv"), row.names = FALSE)
write.csv(rbind(do.call(rbind, pilot_diag), dg[, names(pd)]), file.path(out_dir, "bayes_diagnostics.csv"), row.names = FALSE)
logmsg(sprintf("done: %d fits, %d excluded", nrow(dg), sum(dg$excluded)))
