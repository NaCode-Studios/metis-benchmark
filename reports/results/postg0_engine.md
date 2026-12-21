# Post-G0: the effort engine, measured against the product engine

Post-G0 R&D, not gate-carrying. The G0 verdict (NO-GO) stands and nothing here
re-opens it: the point accuracy below is still less than half of the 55% bar.

Runner: `scripts/run_engine.py` (seed 0, deterministic, about 20 seconds on two
threads). Every number below comes from that run.

## Conclusion

The engine in `src/metis_benchmark/engine.py` passes the three conditions set before
the run, on all five datasets:

- Effort grows with size. On a grid running from half the smallest to twice the
  largest project, its median never falls. The product engine's median falls on 24 to
  57 of 119 grid steps per dataset.
- The 90% band covers 90.7% of later projects (95% CI 88.4% to 92.8%, 706 test
  projects), inside the 88% to 95% window.
- The band is narrower than the product's. The median p95/p5 ratio drops from
  28.1x to 21.5x on size alone and to 19.0x with the other features. On the four gate
  datasets it drops from 20.6x to 13.4x and 10.0x. The interval score, which rewards a
  narrow band only if it also covers, improves by 0.34 log units (95% CI 0.21 to 0.47)
  on size alone and by 0.59 with the features.

A finding the run was not designed for: a quote at the engine's 80th percentile was
exceeded on 18.7% of the test projects (CI 16.1% to 21.7%), and a quote at the 90th
on 9.3%. The distribution holds its nominal rate at all three levels checked, not only
at the two edges of the band, so a sentence such as "this quote is exceeded about one
time in five" is backed by a measurement and can be shown to a client.

## The engine

One model in log-hours: a power law in size, plus a Gaussian process on the other
features, plus noise. The power law enters as an explicit linear basis with a vague
Gaussian prior (Rasmussen and Williams 2006, section 2.7). Size is kept out of the
Gaussian process, so the median is exactly linear in log-size and cannot fall as size
grows. The marginal likelihood sets the kernel amplitude, length-scale and noise. When
the features explain nothing, the amplitude collapses and the model reduces to the size
law, without a threshold deciding it.

The band comes from jackknife+ (Barber, Candes, Ramdas and Tibshirani 2021) on
residuals normalized by each leave-one-out model's own predictive standard deviation.
With the hyperparameters fixed at their fitted values, every leave-one-out mean and
variance has a closed form, a rank-one downdate of the full posterior, so the whole
calibration costs one Cholesky factorization. `tests/test_engine.py` checks the closed
form against an explicit refit for every project. Each of the n projects contributes
one value to the predictive distribution of a new project, and the median, quantiles,
band, exceedance probabilities and PRED(25) are all read off those n values.

Three things in the product engine have no counterpart here, because the calculation
makes them unnecessary:

- The 60/20/20 split. No project is held out of the fit and none is spent on a
  calibration block.
- The 1.25 out-of-domain factor. A project far from the data gets a larger
  predictive variance and therefore a proportionally wider band. Whether a project lies
  outside the observed range is still reported, as information.
- Mondrian size terciles with a 15-point floor. Normalized residuals condition on
  size continuously, and the coverage by tercile below is level without any cell.

## Method

- Datasets: the Track A gate datasets (desharnais, kitchenham, maxwell, cocomo81)
  and china, which is dateless and outside the gate but is the one sample with
  hundreds of projects. SEERA is the sealed holdout and is not loaded.
- Splits: the protocol splits from the shared W3 harness: rolling-origin for the
  dated datasets, ordered 5-fold for cocomo81 and china, which have no dates and
  therefore no temporal guarantee. Same encoding and the same training-median
  imputation for every model.
- Models, all scored on the same 706 test projects:
  - `product`: the engine metis-api served up to 2026-12. `CompositeKernelGP` on hashed text
    and size, with the text synthesized from each row as `metis_api.corpus` does, and
    log-space CQR. The API trains on 60% of its corpus. Here it gets the oldest 75% of
    each training window and calibrates on the newest 25%, which favours it.
  - `g0-gp`: the validated G0 regressor, `LogGaussianProcess` on the encoded
    features, with log-space CQR on the newest 20% of the training window.
  - `engine`: the new engine on size alone, which is all the product can feed it today.
  - `engine+feat`: the new engine on size plus the dataset's other features. A column
    equal to size is dropped, since size enters through the law.
  - `engine+prior`: size alone, with the elasticity prior pooled by DerSimonian-Laird
    over the other four datasets, never the one under test.
- Measured: coverage of the 90% band. The median p95/p5 ratio, which is
  scale-free and can be pooled across effort units. The interval score in log units,
  where lower is better (Winkler 1972). PRED(25) and MdAPE of the median. Coverage by
  training size tercile. For the engine, how often a quote at its 50th, 80th and 90th
  percentile is exceeded. Confidence intervals are 2000-rep percentile bootstraps over
  test projects. PRED(25) is compared with an exact McNemar test.

## Results

### All five datasets (706 test projects)

| model | coverage 90% | median p95/p5 | interval score | PRED(25) | MdAPE |
|---|---|---|---|---|---|
| product | 93.1% [91.1, 94.9] | 28.1x | 3.94 [3.75, 4.17] | 19.8% | 58.1% |
| g0-gp | 93.3% [91.5, 95.0] | 24.6x | 3.68 [3.51, 3.89] | 25.5% | 50.2% |
| engine | 90.7% [88.4, 92.8] | 21.5x | 3.60 [3.41, 3.82] | 25.1% | 52.9% |
| engine+feat | 90.9% [88.8, 92.9] | 19.0x | 3.35 [3.16, 3.57] | 27.5% | 48.6% |
| engine+prior | 90.4% [88.1, 92.5] | 21.5x | 3.61 [3.42, 3.83] | 23.8% | 52.6% |

### Gate datasets only (207 test projects)

| model | coverage 90% | median p95/p5 | interval score |
|---|---|---|---|
| product | 93.2% [89.9, 96.6] | 20.6x | 4.03 |
| g0-gp | 94.2% [90.8, 97.1] | 16.5x | 3.36 |
| engine | 92.3% [88.4, 95.7] | 13.4x | 3.24 |
| engine+feat | 92.3% [88.4, 95.7] | 10.0x | 2.54 |
| engine+prior | 91.3% [87.0, 95.2] | 13.9x | 3.27 |

### Per dataset: coverage and median p95/p5

| model | desharnais | kitchenham | maxwell | cocomo81 | china |
|---|---|---|---|---|---|
| product | 95%, 21.7x | 97%, 17.6x | 100%, 15.8x | 84%, 24.1x | 93%, 28.4x |
| g0-gp | 90%, 14.7x | 97%, 12.4x | 94%, 17.8x | 94%, 43.5x | 93%, 25.1x |
| engine | 93%, 10.6x | 90%, 13.7x | 94%, 8.4x | 94%, 39.6x | 90%, 21.6x |
| engine+feat | 90%, 10.4x | 92%, 12.5x | 97%, 8.2x | 92%, 6.3x | 90%, 19.4x |
| engine+prior | 90%, 10.4x | 90%, 14.0x | 94%, 8.4x | 92%, 45.7x | 90%, 21.5x |

The per-dataset test sets hold 31 to 400 projects, so single-dataset coverage moves by
several points on a handful of projects. cocomo81 is where the features matter most:
its cost drivers take the band from 39.6x to 6.3x.

### Paired against the product

Mean difference in interval score (negative is better), with the bootstrap CI:

| model | difference | 95% CI |
|---|---|---|
| g0-gp | -0.26 | -0.44 to -0.08 |
| engine | -0.34 | -0.47 to -0.21 |
| engine+feat | -0.59 | -0.77 to -0.42 |
| engine+prior | -0.33 | -0.47 to -0.20 |

PRED(25) of the median, exact McNemar against the product's 19.8%:

| model | PRED(25) | won / lost | p |
|---|---|---|---|
| g0-gp | 25.5% | 89 / 49 | 8.4e-04 |
| engine | 25.1% | 67 / 30 | 2.2e-04 |
| engine+feat | 27.5% | 99 / 45 | 8.0e-06 |
| engine+prior | 23.8% | 63 / 35 | 6.1e-03 |

### Coverage by training size tercile

| model | small | medium | large |
|---|---|---|---|
| product | 94.2% | 93.8% | 91.3% |
| g0-gp | 92.9% | 94.2% | 93.0% |
| engine | 89.6% | 90.6% | 91.7% |
| engine+feat | 90.0% | 91.1% | 91.7% |
| engine+prior | 89.2% | 91.1% | 90.9% |

Terciles hold 224 to 242 test projects each.

### How often a one-sided quote is exceeded

| model | quote at p50 | at p80 | at p90 |
|---|---|---|---|
| engine | 50.0% [46.3, 53.7] | 18.7% [16.1, 21.7] | 9.3% [7.2, 11.6] |
| engine+feat | 50.1% [46.5, 54.0] | 20.1% [17.3, 23.2] | 10.1% [7.8, 12.3] |
| engine+prior | 49.7% [46.0, 53.4] | 18.6% [15.9, 21.5] | 9.5% [7.4, 11.6] |

### Monotonicity in size

Each model is fitted on all rows, with the other features held at their median. Size
runs over 120 points from half the smallest project to twice the largest. The table
counts the grid steps where the median falls.

| dataset | product | g0-gp | engine | engine+feat |
|---|---|---|---|---|
| desharnais | 57 of 119 | 0 | 0 | 0 |
| kitchenham | 35 of 119 | 0 | 0 | 0 |
| maxwell | 27 of 119 | 0 | 0 | 0 |
| cocomo81 | 27 of 119 | 0 | 0 | 0 |
| china | 24 of 119 | 0 | 0 | 0 |

Across that whole range the product's median moves by a factor of 2.3 to 25. The
engine's moves by a factor of 57 to 4,075, as a power law with an elasticity near 0.9
must over two to three orders of magnitude of size.

### Small training samples

Random subsets of k projects from each gate training window, 20 draws per fold, scored
on the fold's test projects:

| k | coverage 90% | bounded 90% bands | quote at p80 not exceeded |
|---|---|---|---|
| 8 | 100% | 0% | 88.9% |
| 15 | 100% | 0% | 84.0% |
| 30 | 93.6% | 100% | 83.6% |

With n projects, jackknife+ resolves a two-sided 90% band only from n = 19, because
the 95th percentile is the ceil(0.95(n+1))-th of n values. Below that the engine returns
0 hours and infinity rather than a number the data cannot support. Lower levels resolve
earlier, and the p80 quote holds its nominal rate or better from eight projects. The
pooled prior changes none of these figures by more than half a point.

## What this does not show

- Point accuracy is still far from useful on its own. 25% to 28% PRED(25) beats
  the product engine, but `g0-gp` is just as close, and all of them are less than half
  of the 55% that G0 asked for. The gain the product can claim is the band and the
  distribution, not the median.
- cocomo81 and china have no dates. Their ordered 5-fold splits are the protocol
  fallback and carry no past-to-future guarantee. On the three dated datasets alone,
  the engine on size covers 90% to 94% with a band 1.3 to 2.0 times narrower than the
  product's.
- The leave-one-out models share hyperparameters fitted on all n projects. That
  leaks a few numbers, not the data. The coverage reported here is measured on later
  projects that no fit saw, so it already includes that effect.
- The product's text channel was given synthesized text, as its real corpus mode
  does. On real requirement text it might behave differently. Track B measured text as
  a weak predictor of effort, which leaves little room for that difference to matter.

## Rejected: a pooled elasticity prior

`pooled_slope_prior` estimates a new organization's elasticity as a draw from the
random-effects distribution of the other datasets' slopes (mean 0.79 to 0.90, sd 0.09
to 0.20 depending on which dataset is left out). It does not help. At full sample size
the data decide the slope anyway, and the result is within 0.01 log units of the vague
prior. With 8 or 15 projects the jackknife+ values carry the uncertainty and the prior
moves no measured figure by more than half a point. The product engine runs with the
vague prior. The function stays in the module, with its test, so the experiment can be
re-run.
