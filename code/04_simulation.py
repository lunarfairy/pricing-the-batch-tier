"""Step 4. Minute-level 24-hour deadline simulation: Figure 2(b) and Tables EC.3 and EC.4.

Usage:
    python 04_simulation.py

Runs from data/derived only: the per-minute interactive work and a full-week sample of 200,000
request sizes per service (written by step 1).

Design (e-companion EC.5). Capacity per minute equals the largest hourly mean of interactive work per
minute, so that it matches the fluid model's rho. The week is repeated three times and batch work
arriving in the middle week is measured. Interactive work is served first, with any excess carried to
the next minute. Batch work arrives either request by request (Poisson requests) or file by file
(Poisson files, each holding a geometric number of requests with mean FILE_MEAN), uniformly or in
proportion to the hourly interactive profile, at an expected volume equal to a fraction f of mean idle
capacity. Batch work is served first-in-first-out from leftover capacity. A unit of batch work is late
if it is served 24 hours or more after the minute in which it arrived; late work is counted portion by
portion, as it is served. The work of a minute's requests is drawn as the sum of their sizes, using the
normal approximation to the sum (each minute holds hundreds to thousands of requests).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # make common.py importable
from collections import deque

import numpy as np
import pandas as pd

from common import DERIVED, OUT_TABLES, eta, load_minutes, work_series

SEEDS = range(1, 21)        # coarse grid (Figure 2b, Table EC.3)
SEEDS_REL = range(1, 51)    # fine grid around the threshold (Table EC.4)
COARSE = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
REL = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.05]  # multiples of eta(24 h)
FILE_MEAN = 10_000  # requests per batch file in the file-level experiment
D_MIN = 24 * 60


def sizes(name):
    s = pd.read_csv(DERIVED / f"{name}_size_sample.csv")
    w = (s.ctx + 4 * s.gen).to_numpy(float)
    return w.mean(), w.var()


def batch_work(rate_req, m, v, rng, file_mean=None, deterministic=False):
    """Batch work arriving in each minute, given the expected number of requests per minute."""
    if deterministic:
        return rate_req * m
    if file_mean is None:
        n = rng.poisson(rate_req).astype(float)
    else:
        nf = rng.poisson(rate_req / file_mean)
        n = nf.astype(float)
        pos = nf > 0
        n[pos] += rng.negative_binomial(nf[pos], 1.0 / file_mean)
    return np.maximum(n * m + np.sqrt(n * v) * rng.standard_normal(len(n)), 0.0)


def simulate(I, m, v, f, shaped, seed=1, file_mean=None, deterministic=False, weeks=3):
    rng = np.random.default_rng(seed)
    hourly = I.reshape(-1, 60).mean(axis=1)
    C = hourly.max(); valley = C - I.mean(); T = len(I); Iw = np.tile(I, weeks)
    prof = np.repeat(hourly / hourly.mean(), 60) if shaped else np.ones(T)
    rate = np.tile(f * valley / m * prof, weeks)
    B = batch_work(rate, m, v, rng, file_mean, deterministic)
    q = deque(); ib = 0.0; ib_max = 0.0
    tot = B[T:2 * T].sum(); late = 0.0; late_cohort = 0.0; dl, dw = [], []
    for t in range(len(B)):
        need = ib + Iw[t]; served = min(C, need); ib = need - served; avail = C - served
        ib_max = max(ib_max, ib)
        if B[t] > 0:
            q.append([t, B[t], B[t]])
        while avail > 1e-9 and q:
            a, rem, w0 = q[0]; x = min(rem, avail); avail -= x; q[0][1] -= x
            if T <= a < 2 * T:
                dl.append(t - a); dw.append(x)
                if t - a >= D_MIN:
                    late += x
            if q[0][1] <= 1e-9:
                q.popleft()
                if T <= a < 2 * T and t - a >= D_MIN:
                    late_cohort += w0
    unserved = sum(c[1] for c in q if T <= c[0] < 2 * T)
    late += unserved
    dl = np.array(dl, float); dw = np.array(dw); o = np.argsort(dl); cw = np.cumsum(dw[o]) / dw.sum()
    qtl = lambda p: dl[o][min(np.searchsorted(cw, p), len(o) - 1)] / 60
    return dict(f=f, shaped=shaped, seed=seed, files=file_mean is not None, deterministic=deterministic,
                late=late / tot, any_late=late > 1e-6 * tot, late_cohort=late_cohort / tot, unserved=unserved / tot,
                med_h=qtl(.5), p99_h=qtl(.99), max_h=dl.max() / 60, ib_max_min=ib_max / C)


def eta_minute(I, shaped):
    """Fluid threshold f* at minute resolution: largest expected batch volume (share of mean idle capacity)
    that meets every 24-hour deadline under the minute-level interactive load (Lemma 1(a))."""
    N = len(I); hourly = I.reshape(-1, 60).mean(axis=1); C = hourly.max(); valley = C - I.mean()
    a = np.repeat(hourly / hourly.mean(), 60) if shaped else np.ones(N)
    cs = np.concatenate([[0], np.cumsum(np.tile(I, 3))]); ca = np.concatenate([[0], np.cumsum(np.tile(a, 3))])
    best = np.inf
    for u in range(D_MIN + 1, D_MIN + N + 1):
        S = cs[u:u + N] - cs[:N]; A = ca[u - D_MIN:u - D_MIN + N] - ca[:N]
        best = min(best, ((C * u - S) / (valley * A)).min())
    return min(best, 1.0)


def main():
    rows, thr = [], []
    for n in ("code", "conv"):
        df = load_minutes(n); I = (df.ctx + 4 * df.gen).to_numpy(float); m, v = sizes(n); s = work_series(n)
        for shaped in (False, True):
            e_h = eta(s.values, 24, shaped); e_m = eta_minute(I, shaped)
            thr.append(dict(trace=n, shaped=shaped, eta_hourly=e_h, eta_minute=e_m))
            print(n, "business-hours" if shaped else "uniform", "eta hourly", round(e_h, 4), "minute", round(e_m, 4))
            for f in COARSE:
                for sd in SEEDS:
                    rows.append(dict(trace=n, grid="coarse", **simulate(I, m, v, f, shaped, sd)))
            for r in REL:
                f = r * e_h
                rows.append(dict(trace=n, grid="rel", rel=r, **simulate(I, m, v, f, shaped, deterministic=True)))
                for sd in SEEDS_REL:
                    rows.append(dict(trace=n, grid="rel", rel=r, **simulate(I, m, v, f, shaped, sd)))
                    rows.append(dict(trace=n, grid="rel", rel=r, **simulate(I, m, v, f, shaped, sd, file_mean=FILE_MEAN)))
    R = pd.DataFrame(rows); R.to_csv(OUT_TABLES / "sim_runs.csv", index=False)
    pd.DataFrame(thr).to_csv(OUT_TABLES / "sim_thresholds.csv", index=False)
    co = R[R.grid == "coarse"].groupby(["trace", "shaped", "f"]).agg(
        late_mean=("late", "mean"), late_q05=("late", lambda x: x.quantile(.05)), late_q95=("late", lambda x: x.quantile(.95)),
        p_any=("any_late", "mean"), late_cohort=("late_cohort", "mean"), med_h=("med_h", "mean"), p99_h=("p99_h", "mean"),
        max_h=("max_h", "max"), ib_max=("ib_max_min", "max"), unserved=("unserved", "max")).reset_index()
    co.to_csv(OUT_TABLES / "tableEC3_simulation.csv", index=False); print(co.round(4).to_string())
    rel = R[R.grid == "rel"].groupby(["trace", "shaped", "rel", "files", "deterministic"]).agg(
        f=("f", "first"), p_any=("any_late", "mean"), late_mean=("late", "mean"),
        late_q95=("late", lambda x: x.quantile(.95))).reset_index()
    rel.to_csv(OUT_TABLES / "tableEC4_threshold_experiment.csv", index=False); print(rel.round(4).to_string())


if __name__ == "__main__":
    main()
