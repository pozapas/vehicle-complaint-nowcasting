# nowcast_count

## Purpose

`nowcast_count` estimates the eventual number of complaints for one incident month from the
number received so far. It returns a point estimate and a predictive interval. It implements the
chain ladder (Equation 7 of the paper, with its three-part interval) and a Gamma-Poisson
estimator, and a rule that chooses between them. The function uses NumPy and pandas only and
does not import anything from the project's `analysis/` folder.

## Call

```python
from nowcast_count import nowcast_count

result = nowcast_count(41, "severe", 0, seed=1)
print(result["adjusted_count"], result["interval"])
```

## Inputs

- `partial_count`: non-negative integer, the complaints received so far for the incident month.
- `severity`: one of `all`, `Y0`, `Y1`, `Y2`, `Y3`, `severe`. Lower-case input such as `y3` is
  mapped to the code. `Y0` is no reported harm; `Y1` is crash or fire without reported injury;
  `Y2` is reported injury; `Y3` is reported fatality; `severe` is `Y1` to `Y3` together; `all` is
  every class.
- `months_since_incident`: integer h >= 0, the months from the incident month to the data cutoff.
  The incident month itself is h = 0.
- `level`: central interval level, 0 < level < 1. Default 0.90.
- `estimator`: `auto` (default), `chain_ladder` or `gamma_poisson`.
- `draws`: number of predictive draws, at least 1,000. Default 100,000.
- `seed`: passed to `numpy.random.default_rng`. Default `None`.
- `data_dir`: folder with the data files. Default is the `data/` folder next to the module. The
  files are read once per folder and kept in memory.

Invalid input (a negative or non-integer count or horizon, an unknown stream, a level outside
(0, 1), an unknown estimator, fewer than 1,000 draws) raises `ValueError` with a message that
names the argument. An integer-valued float such as `5.0` is accepted as an integer.

## Outputs

The function returns a dictionary:

- `adjusted_count`: the point estimate (float).
- `median`: the median of the draws.
- `interval`: tuple (lo, hi), the central interval at `level`.
- `level`: the level used.
- `quantiles`: dictionary for the levels 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975.
  Quantiles use `numpy.percentile` with linear interpolation on the draws.
- `maturity_factor`: F_hat(h), or 1.0 when h > 36.
- `estimator_used`: `chain_ladder`, `gamma_poisson` or `none`.
- `flags`: dictionary with `zero_count`, `horizon_outside_table`, `below_min_count` and
  `min_count_threshold` (an integer, or `None` when h > 36).
- `notes`: list of strings that explain the choice of estimator and the flags.

## Estimators

Notation: s is the stream, h the horizon, C the partial count, F = F_hat(s, h), B = 500 the number
of bootstrap rows. Draw j uses bootstrap row j mod B. The drift scale is
sigma = kappa[s|h] * |stale[s][h]|, with kappa equal to 0 when its key is missing from
`params.json`.

Chain ladder:

- Point estimate: C / F.
- For each draw, N_j = C / F_b[j mod B, h]. If sigma > 0, N_j is multiplied by
  exp(z_j * sigma - sigma^2 / 2) with z_j standard normal. Then U_j = max(N_j - C, 0).
- Arrivals A_j are Poisson with mean U_j when `phi[s]` is at least `phi_poisson_sentinel`, and
  otherwise negative binomial with mean U_j and size `phi[s]`. A_j = 0 when U_j is at most 1e-12.
- The draw is C + A_j.

Gamma-Poisson (posterior predictive of the eventual count):

- Point estimate: C + (1 - F) * (C + a) / (F + b), with a and b the point prior of the stream.
- For each draw, f_j = F_b[j mod B, h]. If sigma > 0, f_j = min(f_j * exp(-e_j + sigma^2 / 2), 1)
  with e_j drawn from Normal(0, sigma); otherwise f_j = min(f_j, 1).
- lambda_j is drawn from a Gamma distribution with shape a_b[j mod B] + C and scale
  1 / (b_b[j mod B] + f_j). Then m_j = lambda_j * (1 - f_j).
- u_j is Poisson with mean m_j under the Poisson rule above, and otherwise negative binomial with
  size `phi[s]`. u_j = 0 where m_j = 0. The draw is C + u_j.

Horizon above 36: the point estimate and every quantile equal C, `maturity_factor` is 1.0,
`estimator_used` is `none`, and the flag `horizon_outside_table` is set. The note reads "the count
is treated as complete (36-month horizon)". This holds also when an estimator is named explicitly.

## Rule for `estimator="auto"`

1. h > 36: as above.
2. Stream `Y3`: Gamma-Poisson. The note cites the relative WIS of 0.745 against the chain ladder
   and states that the pre-specified benchmark rule ranks the Bayesian NobBS model ahead by 0.001
   in pooled WIS (0.363 against 0.364). That model needs R and JAGS and is in
   `analysis/22_bayes_benchmark.R`.
3. `partial_count` equal to 0: Gamma-Poisson. The note says the chain ladder returns 0 with a
   zero-width interval.
4. Otherwise: chain ladder.

An explicit `estimator` argument overrides the rule. Whenever Gamma-Poisson is used, the notes
add that it is for reading the level of a sparse stream, not as a monitoring input, and that it
understates surges.

## Minimum-count flag

Let h* be the largest of 0, 1, 2, 3, 6, 12 that is not above h. The threshold is
`min_count_chain_ladder["stream|h*"]` from `params.json`, returned as `min_count_threshold`.
`below_min_count` is True when the threshold is above 0 and the chain-ladder point C / F is below
it. The flag is computed for every estimator.

## Data files

All are in `data/` and are not changed by the function.

- `factors.csv`: columns `stream`, `h`, `F_hat`; six streams, h = 0 to 36.
- `F_boot.npz`: one array per stream with shape (500, 37), the bootstrap maturity factors.
- `params.json`: `phi` (arrival dispersion; a value at or above `phi_poisson_sentinel` means
  Poisson arrivals), `kappa`, `stale`, `min_count_chain_ladder`, `cutoff`, `streams`, and the
  window and maximum-delay settings.
- `gp_prior.npz`: for each stream, the point prior `{s}_a` and `{s}_b`, the priors recomputed
  with each bootstrap draw `{s}_a_b` and `{s}_b_b`, and the reference cohorts `{s}_c_ref` and
  `{s}_h_ref` (not used by the function).
- `reference_values.json`: cases computed by the project pipeline with 100,000 draws. The tests
  compare against it.

## Tests

From this folder run:

```
python test_nowcast_count.py
```

The script prints one line per test and exits with a non-zero status if a test fails. It uses
plain asserts and needs no extra packages. Quantiles at the levels 0.05, 0.50 and 0.95 must agree
with `reference_values.json` within max(1.0, 0.02 * reference). Point estimates are compared
exactly or to 1e-9.

## Limits

Factors, bootstrap draws, drift and dispersion are those of the paper's snapshot (the cutoff in
`params.json`). The function does not re-estimate them. It covers the national streams only. The
interval assumes the delay distribution of the latest 60 months, widened by the staleness reading.
A change of intake process, a recall or publicity burst in the window, or a stream whose delays
depart from the national curve needs engineering review before the number is used.
