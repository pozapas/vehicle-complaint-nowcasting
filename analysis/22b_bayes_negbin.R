# W6b: Bayesian benchmark with the NobBS negative binomial model file (route A2).
#
#   Rscript analysis/22b_bayes_negbin.R <project_root>
#
# Implements prereg/W6b_negbin.md (frozen; checked against prereg/FROZEN.csv before any fit).
# Same triangles, window, data and quantiles as W6 (analysis/22_bayes_benchmark.R); model file
# nowcastNB.txt; dispersion r monitored and part of the convergence rule; no pilot (rung 13,334);
# seeds = 1,000,000 + W6 seed; 16 workers with load balancing in the W6 stream priority order.
# Each fit is written to results/extended/w6nb/fits/ as soon as it finishes, so a partial run can be
# scored at the deadline; analysis/23b_scoring_negbin.py combines them.

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[1] else getwd()
rev_dir <- file.path(root)
out_dir <- file.path(rev_dir, "results/extended", "w6nb")
fit_dir <- file.path(out_dir, "fits")
tri_dir <- file.path(rev_dir, "results/extended", "w6", "triangles")
dir.create(fit_dir, recursive = TRUE, showWarnings = FALSE)
log_file <- file.path(out_dir, "negbin_log.txt")
logmsg <- function(...) {
  m <- paste0(format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "  ", paste0(...))
  cat(m, "\n"); cat(m, "\n", file = log_file, append = TRUE)
}

# ---- pre-specification guard
pre <- file.path(rev_dir, "prereg", "W6b_negbin.md")
psha <- tolower(gsub(" ", "", system2("certutil", c("-hashfile", shQuote(pre), "SHA256"), stdout = TRUE)[2]))
frozen_log <- file.path(rev_dir, "prereg", "FROZEN.csv")   # kept by the authors; not distributed
if (file.exists(frozen_log)) {
  frozen <- read.csv(frozen_log, stringsAsFactors = FALSE)
  if (!any(frozen$file == "W6b_negbin.md" & frozen$sha256 == psha)) stop("W6b_negbin.md is not frozen at this hash")
}

suppressMessages({ library(rjags); library(posterior); library(parallel) })
model_file <- system.file("JAGS", "nowcastNB.txt", package = "NobBS")
msha <- tolower(gsub(" ", "", system2("certutil", c("-hashfile", shQuote(model_file), "SHA256"), stdout = TRUE)[2]))
stopifnot(file.size(model_file) == 675,
          msha == "b5169a45479581fb673861463e9cef69695320b5a839f981d911eacde88e364d")
DEADLINE <- as.POSIXct("2026-11-24 09:00:00", tz = "America/Chicago")
logmsg("W6b negative binomial start; prereg sha ", psha, "; model ", model_file, " size ", file.size(model_file), " sha ", msha)
logmsg("versions: R ", R.version.string, "; rjags ", as.character(packageVersion("rjags")),
       "; NobBS ", as.character(packageVersion("NobBS")), "; posterior ", as.character(packageVersion("posterior")))

STREAMS <- c("Y3", "Y1", "Y2", "severe", "Y0", "all")          # W6 priority order = stream index 1..6
GRID <- c(0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975)
RUNG <- 13334
eval_origins <- format(seq(as.Date("2021-01-01"), as.Date("2023-06-01"), by = "month"), "%Y-%m")

fit_one <- function(origin, stream, origin_index, mult = 1) {
  suppressMessages({ library(rjags); library(posterior) })
  tri <- as.matrix(read.csv(file.path(tri_dir, sprintf("tri_%s_%s.csv", origin, stream)), header = FALSE))
  dimnames(tri) <- NULL
  stopifnot(all(dim(tri) == c(97, 37)))
  for (t in 1:97) for (j in 1:37) if (t + (j - 1) > 97) tri[t, j] <- NA
  stopifnot(sum(is.na(tri)) == 666)
  data <- list(Today = 97, D = 36, n = tri, m = rep(0, 97), alpha1.mean.prior = 0,
               alpha1.prec.prior = 0.001, alphat.rate.prior = 0.001, alphat.shape.prior = 0.001,
               beta.priors = rep(0.1, 37),
               dispersion.prior.shape = 0.001, dispersion.prior.rate = 0.001)
  s_idx <- match(stream, STREAMS)
  inits <- lapply(1:3, function(ch) list(.RNG.name = "base::Mersenne-Twister",
                                         .RNG.seed = 1000000 + 100000 * s_idx + 100 * origin_index + ch))
  t0 <- Sys.time()
  m <- jags.model(model_file, data = data, n.chains = 3, n.adapt = 1000, inits = inits, quiet = TRUE)
  update(m, n.iter = RUNG * mult, progress.bar = "none")
  smp <- coda.samples(m, c("sum.n", "alpha", "beta.logged", "tau2.alpha", "r"), n.iter = RUNG * mult,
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
  dec_vars <- c(sprintf("sum.n[%d]", 73:97), sprintf("alpha[%d]", 73:97), "tau2.alpha", "r")
  d_dec <- diag_of(dec_vars)
  d_beta <- diag_of(sprintf("beta.logged[%d]", 1:37))
  ok <- all(d_dec$rhat <= 1.05 & d_dec$ess >= 400)
  sn <- as_draws_matrix(subset_draws(dr, variable = sprintf("sum.n[%d]", 73:97)))
  q <- t(apply(sn, 2, quantile, probs = GRID, type = 7))
  colnames(q) <- c("q025", "q05", "q10", "q25", "q50", "q75", "q90", "q95", "q975")
  rdraw <- as.numeric(as_draws_matrix(subset_draws(dr, variable = "r")))
  est <- data.frame(origin = origin, stream = stream, t = 73:97, h = 97 - (73:97), q,
                    point = q[, "q50"], row.names = NULL)
  list(est = est, ok = ok, secs = secs,
       diag = data.frame(origin = origin, stream = stream, mult = mult, rung = RUNG, secs = secs,
                         converged = ok, dec_max_rhat = max(d_dec$rhat), dec_min_ess = min(d_dec$ess),
                         r_rhat = d_dec$rhat[d_dec$variable == "r"], r_ess = d_dec$ess[d_dec$variable == "r"],
                         r_median = median(rdraw),
                         beta_max_rhat = max(d_beta$rhat), beta_min_ess = min(d_beta$ess),
                         beta_fail_share = mean(d_beta$rhat > 1.05 | d_beta$ess < 400)))
}

jobs <- expand.grid(origin = eval_origins, stream = STREAMS, stringsAsFactors = FALSE)
jobs <- jobs[order(match(jobs$stream, STREAMS), jobs$origin), c("stream", "origin")]
logmsg(sprintf("jobs %d on 16 workers; rung %d; deadline 2026-11-24 09:00", nrow(jobs), RUNG))
cl <- makeCluster(16)
clusterExport(cl, c("fit_one", "model_file", "tri_dir", "fit_dir", "STREAMS", "GRID", "RUNG", "eval_origins", "jobs",
                    "log_file", "DEADLINE"))
invisible(parLapplyLB(cl, seq_len(nrow(jobs)), function(i) {
  o <- jobs$origin[i]; s <- jobs$stream[i]; oi <- match(o, eval_origins)
  started <- Sys.time()
  if (started >= DEADLINE) return(NULL)                     # not dispatched before the deadline: not run
  safe_fit <- function(mult) tryCatch(fit_one(o, s, oi, mult), error = function(e) {
    cat(format(Sys.time(), "%Y-%m-%d %H:%M:%S"), " JAGS error ", s, " ", o, " mult ", mult, ": ",
        conditionMessage(e), "\n", file = log_file, append = TRUE)
    list(est = NULL, ok = FALSE, secs = NA, error = TRUE,
         diag = data.frame(origin = o, stream = s, mult = mult, rung = RUNG, secs = NA, converged = FALSE,
                           dec_max_rhat = NA, dec_min_ess = NA, r_rhat = NA, r_ess = NA, r_median = NA,
                           beta_max_rhat = NA, beta_min_ess = NA, beta_fail_share = NA))
  })
  r1 <- safe_fit(1)
  res <- if (r1$ok) c(r1, list(excluded = FALSE)) else {
    r4 <- safe_fit(4); c(r4, list(excluded = !r4$ok, first_secs = r1$secs))
  }
  finished <- Sys.time()
  if (!is.null(res$est))
    write.csv(cbind(res$est, excluded = res$excluded), file.path(fit_dir, sprintf("est_%s_%s.csv", s, o)), row.names = FALSE)
  write.csv(cbind(res$diag, excluded = res$excluded,
                  first_secs = if (is.null(res$first_secs)) NA else res$first_secs,
                  started = format(started, "%Y-%m-%d %H:%M:%S"), finished = format(finished, "%Y-%m-%d %H:%M:%S"),
                  error = isTRUE(res$error)),
            file.path(fit_dir, sprintf("diag_%s_%s.csv", s, o)), row.names = FALSE)
  cat(format(finished, "%Y-%m-%d %H:%M:%S"), " fit ", s, " ", o, " converged ", !res$excluded,
      " mult ", res$diag$mult, " secs ", round(res$diag$secs), "\n", file = log_file, append = TRUE)
  NULL
}))
stopCluster(cl)
logmsg("done: all jobs finished")
