"""Post-G0 R&D: the effort engine against the product engine it replaces.

NOT gate-carrying: the G0 verdict (NO-GO) stands and is not re-litigated here.

Pre-declared questions (fixed before the run; see reports/results/postg0_engine.md):
1. Monotonicity: does predicted effort grow with size on every dataset?
2. Coverage: does the 90% band cover between 88% and 95% of later projects?
3. Width: is the band measurably narrower than the product's today, at that coverage?
4. Calibration of the whole distribution: is a quote at the 50th, 80th and 90th
   percentile exceeded about 50%, 20% and 10% of the time?

Models, all scored on the same test rows:
- product      the engine metis-api served up to 2026-12: CompositeKernelGP on [hashed text | size],
               the text synthesized from the dataset as metis_api.corpus does, trained on
               the oldest 75% of each training window, log-space CQR on the newest 25%.
- g0-gp        the validated G0 regressor: LogGaussianProcess on the encoded features,
               log-space CQR on the newest 20% of the training window.
- engine       EffortEngine on size alone (what the product can feed it today).
- engine+feat  EffortEngine on size plus the dataset's other features.
- engine+prior EffortEngine on size alone, with the slope prior pooled (DerSimonian-Laird)
               over the OTHER datasets, never the one being tested.

Datasets: the Track A gate datasets (desharnais, kitchenham, maxwell, cocomo81) plus
china, dateless and outside the gate, as the one large sample. SEERA is the sealed holdout
and is not loaded. Splits are the protocol ones from the shared W3 harness.

A small-sample section refits engine and engine+prior on random subsets of each training
window (k = 8, 15, 30), because a client's own history starts that small.

Usage: OMP_NUM_THREADS=2 nice -n 19 python scripts/run_engine.py
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

from metis_benchmark.conformal import ConformalizedQuantile
from metis_benchmark.datasets.loaders import load
from metis_benchmark.engine import EffortEngine, pooled_slope_prior
from metis_benchmark.evaluation import mcnemar_exact
from metis_benchmark.track_a.composite_gp import CompositeKernelGP
from metis_benchmark.track_a.features import SPLIT_METHOD
from metis_benchmark.track_a.gp import LogGaussianProcess
from metis_benchmark.track_a.w3_experiment import load_dataset
from metis_benchmark.track_b.multilingual import HashingEmbedder

warnings.filterwarnings("ignore")

DATASETS = ["desharnais", "kitchenham", "maxwell", "cocomo81", "china"]
GATE = ["desharnais", "kitchenham", "maxwell", "cocomo81"]
ALPHA = 0.10
Z = 1.6448536269514722  # Phi^-1(0.95): the Gaussian p5/p95 the CQR variants start from
N_BOOT = 2000
SEED = 0
MODELS = ["product", "g0-gp", "engine", "engine+feat", "engine+prior"]
LEVELS = (0.5, 0.8, 0.9)


# --- the product engine, reproduced -----------------------------------------------------


def product_texts(key: str) -> np.ndarray:
    """The requirement strings metis_api.corpus.make_real_corpus synthesizes, row-aligned
    with load_dataset (same filtering, same order)."""
    df = load(key).reset_index(drop=True)
    needed = ["effort", "size"] + (["date"] if SPLIT_METHOD[key] == "temporal" else [])
    df = df.dropna(subset=needed).reset_index(drop=True)
    df = df[df["effort"] > 0].reset_index(drop=True)
    cat = df["category"] if "category" in df else pd.Series("", index=df.index)
    tr = df["Transactions"] if "Transactions" in df else pd.Series(0, index=df.index)
    en = df["Entities"] if "Entities" in df else pd.Series(0, index=df.index)
    return np.array(
        [
            f"progetto linguaggio {c}, {s:.0f} function point, {t:.0f} transazioni, {e:.0f} entità"
            for c, s, t, e in zip(cat, df["size"], tr, en)
        ],
        dtype=object,
    )


def product_fit_predict(text_tr, size_tr, y_tr, text_te, size_te):
    emb = HashingEmbedder(dim=64)
    n_fit = int(len(y_tr) * 0.75)
    X_tr = np.column_stack([emb.encode(list(text_tr)), size_tr])
    X_te = np.column_stack([emb.encode(list(text_te)), size_te])
    gp = CompositeKernelGP(n_emb=64, seed=0).fit(X_tr[:n_fit], y_tr[:n_fit])
    mc, sc = gp.predict_log(X_tr[n_fit:])
    cqr = ConformalizedQuantile(alpha=ALPHA, space="log").calibrate(
        np.exp(mc - Z * sc), np.exp(mc + Z * sc), y_tr[n_fit:]
    )
    mt, st = gp.predict_log(X_te)
    lo, hi = cqr.interval(np.exp(mt - Z * st), np.exp(mt + Z * st))
    return np.exp(mt), lo, hi


def g0_fit_predict(X_tr, y_tr, X_te):
    n_cal = max(1, int(round(len(y_tr) * 0.2)))
    gp = LogGaussianProcess(seed=0).fit(X_tr[:-n_cal], y_tr[:-n_cal])
    mc, sc = gp.predict_log(X_tr[-n_cal:])
    cqr = ConformalizedQuantile(alpha=ALPHA, space="log").calibrate(
        np.exp(mc - Z * sc), np.exp(mc + Z * sc), y_tr[-n_cal:]
    )
    mt, st = gp.predict_log(X_te)
    lo, hi = cqr.interval(np.exp(mt - Z * st), np.exp(mt + Z * st))
    return np.exp(mt), lo, hi


# --- helpers ----------------------------------------------------------------------------


def non_size_columns(X: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Feature columns that are not the size column itself (size enters through the law)."""
    keep = []
    for j in range(X.shape[1]):
        col = X[:, j]
        ok = np.isfinite(col)
        if ok.sum() and np.allclose(col[ok], size[ok]):
            continue
        keep.append(j)
    return np.array(keep, dtype=int)


def interval_score(y, lo, hi) -> np.ndarray:
    """Winkler interval score in log units (lower is better; proper for the 90% band)."""
    ly = np.log(y)
    with np.errstate(divide="ignore"):
        llo, lhi = np.log(lo), np.log(hi)
    return (lhi - llo) + (2 / ALPHA) * np.maximum(0, llo - ly) + (2 / ALPHA) * np.maximum(0, ly - lhi)


def boot(values, stat=np.mean, seed=SEED):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    reps = np.array([stat(values[i]) for i in idx])
    return float(stat(values)), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def paired_boot(a, b, seed=SEED):
    d = np.asarray(a, float) - np.asarray(b, float)
    return boot(d, np.mean, seed)


def fmt_pct(t):
    return f"{t[0]:.1%} [{t[1]:.1%}, {t[2]:.1%}]"


def fmt_x(t):
    return f"{t[0]:.1f}x [{t[1]:.1f}, {t[2]:.1f}]"


# --- the main comparison ----------------------------------------------------------------


def slope_prior_excluding(key: str, cache: dict) -> object:
    if key not in cache:
        contrib = []
        for other in DATASETS:
            if other == key:
                continue
            d = load_dataset(other, mode="rolling")
            contrib.append((d.size, d.y))
        cache[key] = pooled_slope_prior(contrib)
    return cache[key]


def collect() -> pd.DataFrame:
    rows = []
    priors: dict = {}
    for key in DATASETS:
        data = load_dataset(key, mode="rolling")
        texts = product_texts(key)
        assert len(texts) == len(data.y)
        feat_cols = non_size_columns(data.X, data.size)
        prior = slope_prior_excluding(key, priors)
        print(f"{key}: n={len(data.y)} folds={len(data.folds)} split={data.split} "
              f"other features={len(feat_cols)} prior b={prior.mean:.3f} sd={prior.var**0.5:.3f}",
              file=sys.stderr)
        for fi, f in enumerate(data.folds):
            edges = np.quantile(np.log(f.size_tr), [1 / 3, 2 / 3])
            terc = np.searchsorted(edges, np.log(f.size_te), side="right")
            preds = {}
            preds["product"] = product_fit_predict(
                texts[f.train], f.size_tr, f.ytr, texts[f.test], f.size_te
            )
            preds["g0-gp"] = g0_fit_predict(f.Xtr, f.ytr, f.Xte)
            dists = {}
            dists["engine"] = EffortEngine(seed=0).fit(f.size_tr, f.ytr).predict(f.size_te)
            dists["engine+feat"] = (
                EffortEngine(seed=0)
                .fit(f.size_tr, f.ytr, f.Xtr[:, feat_cols])
                .predict(f.size_te, f.Xte[:, feat_cols])
            )
            dists["engine+prior"] = (
                EffortEngine(slope_prior=prior, seed=0).fit(f.size_tr, f.ytr).predict(f.size_te)
            )
            for name, dist in dists.items():
                lo, hi = dist.interval(1 - ALPHA)
                preds[name] = (dist.median, lo, hi)
            for name, (p50, lo, hi) in preds.items():
                dist = dists.get(name)
                for i in range(len(f.yte)):
                    row = {
                        "dataset": key, "fold": fi, "model": name, "tercile": int(terc[i]),
                        "y": f.yte[i], "p50": p50[i], "lo": lo[i], "hi": hi[i],
                    }
                    if dist is not None:
                        for lv in LEVELS:
                            row[f"over{int(lv * 100)}"] = bool(f.yte[i] > dist.upper(lv)[i])
                    rows.append(row)
    df = pd.DataFrame(rows)
    df["hit"] = (df["y"] >= df["lo"]) & (df["y"] <= df["hi"])
    df["ratio"] = df["hi"] / df["lo"]
    df["is"] = interval_score(df["y"].to_numpy(), df["lo"].to_numpy(), df["hi"].to_numpy())
    df["ape"] = np.abs(df["p50"] - df["y"]) / df["y"]
    return df


def report(df: pd.DataFrame) -> None:
    print("\n## Pooled out-of-sample results (all five datasets)\n")
    print("| model | n | coverage 90% | median p95/p5 | interval score (log) | PRED(25) | MdAPE |")
    print("|---|---|---|---|---|---|---|")
    for m in MODELS:
        d = df[df.model == m]
        print(f"| {m} | {len(d)} | {fmt_pct(boot(d.hit))} | {fmt_x(boot(d.ratio, np.median))} | "
              f"{boot(d['is'])[0]:.2f} [{boot(d['is'])[1]:.2f}, {boot(d['is'])[2]:.2f}] | "
              f"{d.ape.le(0.25).mean():.1%} | {d.ape.median():.1%} |")

    print("\n## Gate datasets only (desharnais, kitchenham, maxwell, cocomo81)\n")
    print("| model | n | coverage 90% | median p95/p5 | interval score (log) |")
    print("|---|---|---|---|---|")
    g = df[df.dataset.isin(GATE)]
    for m in MODELS:
        d = g[g.model == m]
        print(f"| {m} | {len(d)} | {fmt_pct(boot(d.hit))} | {fmt_x(boot(d.ratio, np.median))} | "
              f"{d['is'].mean():.2f} |")

    print("\n## Per dataset: coverage / median p95/p5\n")
    print("| model | " + " | ".join(DATASETS) + " |")
    print("|---|" + "---|" * len(DATASETS))
    for m in MODELS:
        cells = []
        for key in DATASETS:
            d = df[(df.model == m) & (df.dataset == key)]
            cells.append(f"{d.hit.mean():.0%} / {d.ratio.median():.1f}x")
        print(f"| {m} | " + " | ".join(cells) + " |")

    print("\n## Paired difference in interval score vs the product (negative = better)\n")
    base = df[df.model == "product"].reset_index(drop=True)
    for m in MODELS[1:]:
        d = df[df.model == m].reset_index(drop=True)
        assert np.allclose(d.y, base.y)
        print(f"- {m}: {paired_boot(d['is'], base['is'])}")

    print("\n## PRED(25) of the median vs the product, paired (exact McNemar)\n")
    for m in MODELS[1:]:
        d = df[df.model == m].reset_index(drop=True)
        res = mcnemar_exact(d.ape.le(0.25).to_numpy(), base.ape.le(0.25).to_numpy())
        print(f"- {m}: {d.ape.le(0.25).mean():.1%} vs {base.ape.le(0.25).mean():.1%}, {res}")

    print("\n## Conditional coverage by training size tercile (small / medium / large)\n")
    print("| model | small | medium | large |")
    print("|---|---|---|---|")
    for m in MODELS:
        d = df[df.model == m]
        cells = [f"{d[d.tercile == t].hit.mean():.1%} (n={int((d.tercile == t).sum())})" for t in (0, 1, 2)]
        print(f"| {m} | " + " | ".join(cells) + " |")

    print("\n## Exceedance of one-sided quotes (engine distributions)\n")
    print("| model | quote at p50 exceeded | at p80 | at p90 |")
    print("|---|---|---|---|")
    for m in ["engine", "engine+feat", "engine+prior"]:
        d = df[df.model == m]
        cells = [fmt_pct(boot(d[f"over{int(lv * 100)}"])) for lv in LEVELS]
        print(f"| {m} | " + " | ".join(cells) + " |")


# --- monotonicity -----------------------------------------------------------------------


def monotonicity() -> None:
    print("\n## Monotonicity in size (fit on all rows, other features at their median)\n")
    print("| dataset | product: grid steps where p50 falls | g0-gp | engine | engine+feat |")
    print("|---|---|---|---|---|")
    emb = HashingEmbedder(dim=64)
    for key in DATASETS:
        data = load_dataset(key, mode="rolling")
        texts = product_texts(key)
        X = np.where(np.isnan(data.X), np.nanmedian(data.X, axis=0), data.X)
        feat_cols = non_size_columns(data.X, data.size)
        grid = np.exp(np.linspace(np.log(data.size.min() / 2), np.log(data.size.max() * 2), 120))
        med = np.median(X, axis=0)
        Xg = np.tile(med, (len(grid), 1))
        size_cols = [j for j in range(X.shape[1]) if j not in set(feat_cols)]
        for j in size_cols:
            Xg[:, j] = grid
        out = []
        # product
        n_fit = int(len(data.y) * 0.75)
        Xp = np.column_stack([emb.encode(list(texts)), data.size])
        gp = CompositeKernelGP(n_emb=64, seed=0).fit(Xp[:n_fit], data.y[:n_fit])
        tg = [f"progetto linguaggio , {s:.0f} function point, 0 transazioni, 0 entità" for s in grid]
        p = np.exp(gp.predict_log(np.column_stack([emb.encode(tg), grid]))[0])
        out.append(p)
        out.append(LogGaussianProcess(seed=0).fit(X, data.y).predict(Xg))
        out.append(EffortEngine(seed=0).fit(data.size, data.y).predict(grid).median)
        out.append(
            EffortEngine(seed=0).fit(data.size, data.y, X[:, feat_cols])
            .predict(grid, Xg[:, feat_cols]).median
        )
        cells = []
        for p in out:
            falls = int(np.sum(np.diff(p) < -1e-9 * p[:-1]))
            ratio = p[-1] / p[0]
            cells.append(f"{falls}/119 (max/min size: {ratio:.1f}x)")
        print(f"| {key} | " + " | ".join(cells) + " |")


# --- small samples ----------------------------------------------------------------------


def small_samples() -> None:
    print("\n## Small training samples (random k rows of each training window, 20 draws)\n")
    print("| k | model | n | coverage 90% | median p95/p5 | bounded bands | coverage at p80 quote |")
    print("|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(SEED)
    priors: dict = {}
    for k in (8, 15, 30):
        acc = {"engine": [], "engine+prior": []}
        for key in GATE:
            data = load_dataset(key, mode="rolling")
            prior = slope_prior_excluding(key, priors)
            for f in data.folds:
                if len(f.ytr) < k:
                    continue
                for _ in range(20):
                    idx = rng.choice(len(f.ytr), size=k, replace=False)
                    for name, pr in (("engine", None), ("engine+prior", prior)):
                        dist = EffortEngine(slope_prior=pr, seed=0, n_restarts=1).fit(
                            f.size_tr[idx], f.ytr[idx]
                        ).predict(f.size_te)
                        lo, hi = dist.interval(1 - ALPHA)
                        q80 = dist.upper(0.8)
                        for i in range(len(f.yte)):
                            acc[name].append((
                                f.yte[i] >= lo[i] and f.yte[i] <= hi[i],
                                hi[i] / lo[i] if lo[i] > 0 else np.inf,
                                np.isfinite(hi[i]) and lo[i] > 0,
                                f.yte[i] <= q80[i],
                            ))
        for name, rows in acc.items():
            a = np.array(rows, dtype=float)
            print(f"| {k} | {name} | {len(a)} | {a[:, 0].mean():.1%} | "
                  f"{np.median(a[:, 1]):.1f}x | {a[:, 2].mean():.0%} | {a[:, 3].mean():.1%} |")


if __name__ == "__main__":
    df = collect()
    report(df)
    monotonicity()
    small_samples()
