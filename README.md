<p align="center">
  <img src="docs/metis-benchmark-hero.png" alt="Metis / Benchmark: can a model estimate software effort from public data?" width="100%">
</p>

# metis-benchmark

**Can a model estimate software effort from public data? A pre-registered blind test, with an honest negative result.**

[![CI](https://github.com/NaCode-Studios/metis-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/NaCode-Studios/metis-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-5C6567?labelColor=14181A)](LICENSE)
[![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20to%203.13-3776AB?logo=python&logoColor=white&labelColor=14181A)](pyproject.toml)
[![Website](https://img.shields.io/badge/website-nacodestudios.it-5C6567?labelColor=14181A)](https://nacodestudios.it/en/project/metis)

Reproducible backtest of the Metis software effort-estimation engine on open
datasets. This repository is the Phase 0 gate (G0) of the Metis MVP by NaCode
Studios: if the engine does not beat the standard baselines, and the human
expert where a dataset records one, the product does not get built.

> **Read the report:** [Can a model estimate software effort from public data?](reports/REPORT.md)
> A pre-registered blind test across nine datasets, and an honest negative result.

## What is being tested

Two tracks, mirroring the engine's two channels:

| Track | Level | Channel | Datasets |
|-------|-------|---------|----------|
| A | Project | Tabular regression (GP / gradient boosting, quantile + CQR) | PROMISE (Desharnais, COCOMO81, China, Kitchenham, Maxwell, Albrecht), SEERA |
| B | Task (with text) | Semantic similarity (embeddings, k-NN, reranking) | Deep-SE, JOSSE, SiP; TAWOS for retrieval scale |

Metrics: PRED(25), MdAPE, and the empirical coverage of conformalized quantile
intervals (CQR). Temporal splits only, never random. Full rules in
[reports/protocol.md](reports/protocol.md), frozen before experiments run.

Mandatory baselines the engine must beat:

1. median effort by category;
2. linear regression of log(effort) on log(size);
3. the human expert estimate recorded in the dataset (JOSSE, SiP).

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[models,dev]" -c constraints-g0.txt
make test
make status        # which datasets are present in data/raw/ (status-a / status-b per track)
make reproduce-g0  # full G0 chain (REPORT.md §8): download → both channels → ceilings → tests
```

`constraints-g0.txt` pins the exact package versions the G0 numbers were
produced with; install with `-c` to reproduce them bit-for-bit.

Datasets are not committed: each has its own license and citation
requirements. Sources are listed in
[src/metis_benchmark/datasets/registry.py](src/metis_benchmark/datasets/registry.py).

## Status

- [x] Metrics, baselines, temporal split (tested)
- [x] Week 1: dataset download (10/10 gate datasets), EDA,
      [data dictionary](reports/data_dictionary.md), baseline smoke test,
      protocol frozen
- [x] Week 2: Track A GP + GBM quantile + CQR; rolling-origin estimator (v1.2);
      [partial Track A verdict](reports/results/track_a_G0_verdict.md)
- [x] Week 3: Track A feature expansion (cocomo81, seera), mean-function GP,
      hierarchical pooling, honest feasibility ceiling →
      [Track A final verdict](reports/results/track_a_W3_verdict.md). Not
      passing, 55% proven unreachable on public tabular data; closed
      best-effort; proceeding to Track B
- [x] Track B, the semantic channel (JOSSE, SiP): bge embeddings + k-NN
      Nadaraya-Watson + cross-encoder + learned-regressor ceiling →
      [Track B verdict](reports/results/track_b_semantic.md). Not passing.
      Text does not predict logged effort cross-project (ceiling 15-20%)
- [x] [Full G0 verdict](reports/results/G0_full_verdict.md): NO-GO on the
      public gate. Both channels proven below 55%; the intervals are honest;
      expert-assist and a proprietary-data pilot are the evidence-based next steps
- [x] Post-G0, not gate-carrying: the same question asked of three corpora. Does
      correcting an estimator's own estimate, from its own history, beat leaving it
      alone? All three say no.
      - [SiP](reports/results/postg0_sip_within_org.md): one company, ten years,
        12,299 estimates. A measured tie at n=4,533 once the exact ties are dropped,
        and a single global recalibration factor is significantly *worse*
        (−0.8% PRED(25), McNemar p=2.6e-05). The expert's headline 41.6% is also 26%
        logging convention: drop the rows where the actual equals the estimate to
        the digit and it falls to 20.7%
      - [Apache JIRA](reports/results/postg0_apache_jira.md): ~2,100 estimates across
        ~180 independent teams, mined fresh. Here the estimator is heavily biased
        (mean log-ratio −1.05), and the *centre* of the correction decides everything:
        the mean-based factor costs −7.2% (p=3e-07), the median-based one is a clean
        tie (+0.4%, p=0.66)
      - [TAWOS](reports/results/postg0_tawos.md): 43,108 story-pointed issues across
        28 projects. A team's own point-to-outcome rate beats the estimate-blind floor
        by +2.2% (p=3e-15), and a model given the same points plus context does not
        beat the plain conversion. On the small correctly-labelled effort subset the
        points stop working entirely
- [x] Post-G0, not gate-carrying: [the effort engine](reports/results/postg0_engine.md)
      (`src/metis_benchmark/engine.py`), a size law plus a GP on the other features,
      calibrated by normalized jackknife+. Its median never falls as size grows, its 90%
      band covers 90.7% of 706 later projects at a median p95/p5 of 21.5x, against
      28.1x for the engine it replaced, and a quote at its 80th percentile is exceeded
      18.7% of the time

## Looking for a pilot partner

The benchmark's one honest gap is the regime it could not test: a *single
organization's own delivery history*. Every gate split here was a cross-organization
cold start on public data, the hardest case, and precisely *not* where an
estimation tool is deployed. Whether calibrated estimation is worth using on one
team's own consistent history is an open, testable question, and the obvious next
experiment.

Slices of it have since been measured on public data, and all came back negative.
[SiP](reports/results/postg0_sip_within_org.md) is one company's decade of logged
tasks; [Apache JIRA](reports/results/postg0_apache_jira.md) is ~180 independent teams;
[TAWOS](reports/results/postg0_tawos.md) is 28 projects with a story-point scale each.
In every one of them the estimator that already exists is the one to beat, and none of
the model classes tried beats it. That is task and issue granularity, not the
project-level history a pilot would bring. It is still evidence, and it is the reason
the offer below is about the risk of a quote and not about a more accurate estimate.

If your organization has that history, we would like to run a pilot. It asks one
question: would quotes made at a risk of 1 in 5 have cost you less than the ones you
made?

What qualifies: closed projects that were quoted in hours or days before the work
began. An Excel or CSV file needs, for each one, the *hours estimated*, the *hours
worked*, the *day of the quote* and the *day it closed*. Every project closed in the
period has to be there, including the ones that went badly. At least 80 quotes have to
be judged, and 120 is much better. Project names and requirement text are not needed.

What we would do: under NDA, make every quote again knowing only the projects closed
before it, then compare what the two sets of quotes would have cost. An hour over
weighs as much as four hours asked and not worked, which is what a risk of 1 in 5
means. The rule is written down before your data arrives. There are three outcomes:
the new quotes would have cost less, the risk holds but the advantage is not shown, or
the trial did not succeed. The second is the most likely one, and you get the result
whichever it is.

Reach out: info@nacodestudios.it.

## Citations

This benchmark builds on public datasets by their respective authors: the
PROMISE repository (CC-BY, Zenodo mirrors), SEERA (PROMISE/ACM 2020),
JOSSE (Alhamed & Storer 2022), TAWOS (MSR 2022, DOI 10.5522/04/21308124,
Apache-2.0, research use only), Deep-SE (Choetkiertikul et al. 2019), and
SiP (Jones & Cullum 2019). The post-G0 Apache corpus is mined from the Apache
Software Foundation's public issue tracker by `scripts/mine_apache_jira.py`. It also builds on
Conformalized Quantile Regression (Romano, Patterson, Candès 2019) via the
MAPIE library, on jackknife+ (Barber, Candès, Ramdas, Tibshirani 2021) and on the
Gaussian process with an explicit basis of Rasmussen and Williams (2006). Cite the
original sources when reusing the data.

## License
Code: [MIT](LICENSE). Datasets: see their respective licenses.

---

Brand assets (the tetradrachm mark, the wordmark, and the colour and type tokens) are in [`docs/brand`](docs/brand).
