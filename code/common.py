"""Shared model and load-curve functions for "Pricing the Batch Tier".

All monetary quantities are normalized by the interactive price (p = 1) and all
volumes by baseline interactive volume (Lambda = 1). See Section 3 of the paper.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, differential_evolution, minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT_TABLES = ROOT / "output" / "tables"
OUT_FIGS = ROOT / "output" / "figures"
for _p in (DERIVED, OUT_TABLES, OUT_FIGS):
    _p.mkdir(parents=True, exist_ok=True)

WORK_WEIGHT = 4.0  # generated tokens weighted 4x context tokens (baseline work measure)
BASE = dict(beta=0.3, mu=0.3, eps=2.0, gamma=0.2, k=0.05)
SERVICES = ("code", "conv")


# ---------------------------------------------------------------- load curves
def load_minutes(name):
    """Per-minute requests, context tokens and generated tokens (from 01_aggregate_traces.py)."""
    return pd.read_csv(DERIVED / f"{name}_per_minute.csv", index_col=0, parse_dates=True)


def work_series(name, res="60min", c=WORK_WEIGHT, measure=None):
    df = load_minutes(name)
    if measure == "requests":
        w = df["n"]
    elif measure == "ctx":
        w = df["ctx"]
    elif measure == "gen":
        w = df["gen"]
    else:
        w = df["ctx"] + c * df["gen"]
    w = w.resample(res).sum()
    return w / w.mean()


def pooled_series():
    """Hourly pooled work of both services on the days both traces cover, normalized by its mean."""
    w = {}
    for n in SERVICES:
        df = load_minutes(n)
        w[n] = (df.ctx + WORK_WEIGHT * df.gen).resample("60min").sum()
    ov = w["code"].index.intersection(w["conv"].index)
    p = w["code"][ov] + w["conv"][ov]
    return p / p.mean(), w["code"][ov], w["conv"][ov]


def measured_rho():
    """Full-precision hourly peak-to-mean ratios used throughout (no rounding)."""
    return dict(conv=float(work_series("conv").max()), pooled=float(pooled_series()[0].max()),
                code=float(work_series("code").max()))


def daily_profile(s):
    p = s.groupby(s.index.hour).mean().values
    return p / p.mean()


def xbar_uniform(s, D):
    """Largest batch rate (relative to mean interactive load) that meets deadline D (steps),
    uniform batch arrivals, capacity at the peak; cyclic series (Lemma 1(c))."""
    s = np.asarray(s, float); N = len(s); rho = s.max()
    cs = np.concatenate([[0], np.cumsum(np.tile(s, 4))])
    us = np.arange(max(D, 1), D + N + 1)
    Smax = np.array([(cs[u:u + N] - cs[:N]).max() for u in us])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(us - D > 0, (rho * us - Smax) / (us - D), np.inf)
    return rho, min(ratio.min(), rho - 1)


def xbar_shaped(s, D, a=None):
    """As xbar_uniform but with batch arrivals proportional to shape a (default: interactive shape)."""
    s = np.asarray(s, float); N = len(s); rho = s.max(); a = s if a is None else np.asarray(a, float)
    cs = np.concatenate([[0], np.cumsum(np.tile(s, 4))]); ca = np.concatenate([[0], np.cumsum(np.tile(a, 4))])
    best = rho - 1
    for u in range(max(D, 1), D + N + 1):
        S = cs[u:u + N] - cs[:N]
        A = ca[u - D:u - D + N] - ca[:N] if u > D else np.zeros(N)
        m = A > 1e-12
        if m.any():
            best = min(best, ((rho * u - S)[m] / A[m]).min())
    return rho, best


def eta(s, D, shaped=False):
    rho, xb = (xbar_shaped if shaped else xbar_uniform)(s, D)
    return xb / (rho - 1)


XGRID = np.linspace(0, 6, 1201)


def capcurve(s, D, shaped=False):
    """Capacity function c_D(x) of Lemma 1(c) on XGRID (one deadline class)."""
    s = np.asarray(s, float); N = len(s); rho = s.max(); a = s if shaped else np.ones(N)
    cs = np.concatenate([[0], np.cumsum(np.tile(s, 4))]); ca = np.concatenate([[0], np.cumsum(np.tile(a, 4))])
    c = np.maximum(rho, 1 + XGRID)
    for u in range(max(D, 1), D + N + 1):
        S = (cs[u:u + N] - cs[:N]) / u
        A = ((ca[u - D:u - D + N] - ca[:N]) / u) if u > D else np.zeros(N)
        c = np.maximum(c, (S[None, :] + XGRID[:, None] * A[None, :]).max(axis=1))
    return c


def capfun_from_curve(c):
    return lambda x: np.interp(x, XGRID, c)


# ---------------------------------------------------------------- demand and profit (exponential family)
DGRID = np.linspace(0, 0.999, 4000)


def demand(d, beta, mu, eps):
    """Exponential family, equation (15): interactive volume, batch volume, migrant volume."""
    d = np.asarray(d, float)
    qI = 1 - beta * (1 - np.exp(-d / mu))
    a = eps + 1 / mu
    qB = (beta / mu) * np.exp(eps * d) * (1 - np.exp(-a * d)) / a
    mig = beta * (1 - np.exp(-d / mu))
    return qI, qB, mig


def revenue_net(d, beta, mu, eps, k):
    """Revenue net of variable cost, before capacity cost: R(d) in equation (6) and Proposition 5."""
    qI, qB, _ = demand(d, beta, mu, eps)
    return qI + (1 - d) * qB - k * (qI + qB)


def profit(d, beta, mu, eps, rho, gamma, k, capfun=None):
    qI, qB, _ = demand(d, beta, mu, eps)
    C = np.maximum(rho * qI, qI + qB) if capfun is None else qI * capfun(qB / qI)
    return qI + (1 - d) * qB - k * (qI + qB) - gamma * C


def dbar_root(beta, mu, eps, rho, xbar=None):
    """Valley-filling discount: root of qB = xbar * qI on (0,1]; nan if the valley does not fill."""
    xb = (rho - 1) if xbar is None else xbar
    if xb <= 0:
        return 0.0
    f = lambda d: (lambda q: q[1] - xb * q[0])(demand(d, beta, mu, eps))
    return brentq(f, 1e-12, 1.0, xtol=1e-14) if f(1.0) > 0 else np.nan


def solve(beta, mu, eps, rho, gamma, k, capfun=None, xbar=None):
    """Optimal discount: 4,000-point grid, bounded Brent refinement around the best grid point, and the
    valley-filling discount as an explicit candidate (e-companion EC.3)."""
    P = profit(DGRID, beta, mu, eps, rho, gamma, k, capfun)
    i = int(P.argmax()); cands = [(float(P[i]), float(DGRID[i]))]
    lo, hi = DGRID[max(i - 2, 0)], DGRID[min(i + 2, len(DGRID) - 1)]
    r = minimize_scalar(lambda x: -profit(x, beta, mu, eps, rho, gamma, k, capfun),
                        bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
    cands.append((-float(r.fun), float(r.x)))
    xb = (rho - 1) if xbar is None else xbar
    dbar = dbar_root(beta, mu, eps, rho, xb)
    if not np.isnan(dbar):
        cands.append((float(profit(dbar, beta, mu, eps, rho, gamma, k, capfun)), float(dbar)))
    Pstar, dstar = max(cands)
    P0 = float(profit(0.0, beta, mu, eps, rho, gamma, k, capfun))
    out = dict(dstar=float(dstar), dbar=float(dbar), Pstar=Pstar, P0=P0)
    for dd in (0.3, 0.4, 0.5):
        out[f"P{int(round(dd * 100))}"] = float(profit(dd, beta, mu, eps, rho, gamma, k, capfun))
    qI, qB, mig = demand(dstar, beta, mu, eps)
    out.update(gain=Pstar / P0 - 1 if P0 > 0 else np.nan, regret50=(Pstar - out["P50"]) / Pstar,
               captured50=(out["P50"] - P0) / (Pstar - P0) if Pstar > P0 + 1e-12 else np.nan,
               qB=float(qB), qI=float(qI), mig_share=float(mig / qB) if qB > 0 else np.nan,
               fill=float(qB / (xb * qI)) if xb > 0 else np.nan)
    return out


def gamma_pin(beta, mu, eps, rho, k):
    """Exact pinning threshold of Proposition 5 and the two local thresholds of equation (14).
    Returns (dbar, gamma_bar, gamma_V, gamma_S); nan if the valley does not fill."""
    db = dbar_root(beta, mu, eps, rho)
    if np.isnan(db):
        return np.nan, np.nan, np.nan, np.nan
    dd = np.linspace(0, 1, 100001); dd = dd[np.abs(dd - db) > 1e-7]
    qI, qB, _ = demand(dd, beta, mu, eps)
    R = revenue_net(dd, beta, mu, eps, k); C = np.maximum(rho * qI, qI + qB)
    Rb = float(revenue_net(db, beta, mu, eps, k)); Cb = float(rho * demand(db, beta, mu, eps)[0])
    up = C - Cb > 1e-12   # discounts that need more capacity than the kink; elsewhere revenue is lower (EC.1)
    gbar = float(((R[up] - Rb) / (C[up] - Cb)).max())
    qIb, qBb, _ = demand(db, beta, mu, eps); mb = beta / mu * np.exp(-db / mu); eb = eps * qBb
    gV = (db * mb + qBb - (1 - db - k) * eb) / (rho * mb)
    gS = (1 - db - k) - (db * mb + qBb) / eb if eb > 0 else -np.inf
    return float(db), gbar, float(gV), float(gS)


def solve_sunk(beta, mu, eps, rho, k):
    """Sunk capacity C = rho (Proposition 9): maximize qI + (1-d)qB - k(qI+qB) s.t. qI + qB <= rho."""
    g = lambda d: (lambda q: q[0] + q[1] - rho)(demand(d, beta, mu, eps))
    dtil = brentq(g, 1e-12, 1.0, xtol=1e-14) if g(1.0) > 0 else 1.0
    dd = np.linspace(0, dtil, 20001); R = revenue_net(dd, beta, mu, eps, k); i = int(R.argmax())
    lo, hi = dd[max(i - 2, 0)], dd[min(i + 2, len(dd) - 1)]
    r = minimize_scalar(lambda x: -revenue_net(x, beta, mu, eps, k), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-9})
    dSR = float(r.x) if -r.fun >= R[i] else float(dd[i])
    g1 = np.linspace(0, 1, 20001); du = float(g1[revenue_net(g1, beta, mu, eps, k).argmax()])
    return dict(dtil=float(dtil), dSR=dSR, dSR_unc=du, PSR=float(revenue_net(dSR, beta, mu, eps, k)),
                PSR0=float(revenue_net(0.0, beta, mu, eps, k)))


def shape_check(P):
    """Classify a profit profile on a grid: number of interior local maxima and of interior local minima."""
    dp = np.diff(P); sg = np.sign(dp[np.abs(dp) > 1e-12])
    return int(((sg[:-1] > 0) & (sg[1:] < 0)).sum()), int(((sg[:-1] < 0) & (sg[1:] > 0)).sum())


# ---------------------------------------------------------------- menus of windows (exact integration)
def make_lines(s, umax):
    s = np.asarray(s, float); N = len(s); reps = int(np.ceil((umax + N) / N)) + 2
    cs = np.concatenate([[0], np.cumsum(np.tile(s, reps))])
    us = np.arange(1, umax + 1)
    S = np.stack([cs[u:u + N] - cs[:N] for u in us])
    return dict(us=us, S=S, Smax=S.max(axis=1), cs=cs, N=N, rho=s.max(), cache={})


def _A_shaped(L, D):
    key = int(D)
    if key not in L["cache"]:
        Lens = np.clip(L["us"] - key, 0, None).astype(int)
        L["cache"][key] = np.stack([L["cs"][l:l + L["N"]] - L["cs"][:L["N"]] for l in Lens])
    return L["cache"][key]


def cap_menu(yS, yU, Ds, L):
    """Minimal capacity (relative to qI) for several deadline classes (e-companion Lemma EC.1).
    yS[j]: class-j batch volume / qI arriving in proportion to interactive load; yU[j]: arriving uniformly.
    Scans all start hours and interval lengths u <= max D + 168, plus the peak and mean-load bounds."""
    us, rho = L["us"], L["rho"]
    yS = np.asarray(yS, float); yU = np.asarray(yU, float); Ds = np.asarray(Ds, float)
    uni = (yU[None, :] * np.clip(us[:, None] - Ds[None, :], 0, None)).sum(axis=1)
    if (yS > 0).any():
        tot = L["S"].copy()
        for yj, Dj in zip(yS, Ds):
            if yj > 0:
                tot = tot + yj * _A_shaped(L, Dj)
        req = ((tot + uni[:, None]) / us[:, None]).max()
    else:
        req = ((L["Smax"] + uni) / us).max()
    return max(rho, req, 1 + yS.sum() + yU.sum())


def tier_intervals(ds, ws, phi0=0.0):
    """Exact intervals [l, h) of delay sensitivity on which tier j is chosen with positive net discount:
    the upper envelope of the lines d_j - phi0 - theta * w_j over theta >= 0."""
    ds = np.asarray(ds, float); ws = np.asarray(ws, float)
    z = (ds - phi0) / ws; zmax = z.max()
    if zmax <= 0:
        return []
    pts = {0.0, float(zmax)} | {float(t) for t in z if 0 < t < zmax}
    for i, j in combinations(range(len(ds)), 2):
        if ws[i] != ws[j]:
            t = (ds[j] - ds[i]) / (ws[j] - ws[i])
            if 0 < t < zmax:
                pts.add(float(t))
    pts = sorted(pts); out = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b <= a:
            continue
        v = ds - phi0 - 0.5 * (a + b) * ws; j = int(v.argmax())
        if v[j] > 0:
            if out and out[-1][0] == j and abs(out[-1][2] - a) < 1e-15:
                out[-1] = (j, out[-1][1], b)
            else:
                out.append((j, a, b))
    return out


def menu_volumes(ds, Ds, alpha=1.0, beta=0.3, mu=0.3, eps=2.0, phi0=0.0):
    """Tier volumes x_j and migrant volumes, exact for exponential delay sensitivity and latent demand."""
    ds = np.asarray(ds, float); Ds = np.asarray(Ds, float); ws = (Ds / 24.0) ** alpha
    x = np.zeros(len(ds)); mig = np.zeros(len(ds))
    for j, l, h in tier_intervals(ds, ws, phi0):
        b = 1 / mu + eps * ws[j]
        x[j] += beta * np.exp(eps * (ds[j] - phi0)) * (np.exp(-b * l) - np.exp(-b * h)) / (mu * b)
        mig[j] += beta * (np.exp(-l / mu) - np.exp(-h / mu))
    return x, mig


def menu_eval(ds, Ds, L, arrivals="uniform", beta=0.3, mu=0.3, eps=2.0, gamma=0.2, k=0.05, alpha=1.0,
              phi0=0.0, details=False):
    """Profit of a menu. arrivals: 'uniform', 'shaped' (proportional to interactive load) or 'mixed'
    (migrants proportional to interactive load, new customers uniform)."""
    ds = np.clip(np.asarray(ds, float), 0, 1)
    x, mig = menu_volumes(ds, Ds, alpha, beta, mu, eps, phi0)
    qI = 1 - mig.sum()
    if arrivals == "uniform":
        yS, yU = np.zeros_like(x), x / qI
    elif arrivals == "shaped":
        yS, yU = x / qI, np.zeros_like(x)
    else:
        yS, yU = mig / qI, (x - mig) / qI
    c = cap_menu(yS, yU, Ds, L)
    P = qI + ((1 - ds) * x).sum() - k * (qI + x.sum()) - gamma * qI * c
    return dict(P=P, x=x, mig=mig, qI=qI, c=c) if details else P


def opt_single(D, L, arrivals="uniform", **kw):
    """Best discount for a single window D (grid of 1,001 points, then bounded refinement)."""
    grid = np.linspace(0, 1, 1001); vals = np.array([menu_eval([d], [D], L, arrivals, **kw) for d in grid])
    i = int(vals.argmax()); lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    r = minimize_scalar(lambda d: -menu_eval([d], [D], L, arrivals, **kw), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-7})
    return (float(r.x), -float(r.fun)) if -r.fun >= vals[i] else (float(grid[i]), float(vals[i]))


def opt_menu(Ds, L, arrivals="uniform", seed=17, **kw):
    """Optimal menu: for every nonempty subset of windows, differential evolution on [0,1]^|S| followed by
    Nelder-Mead polishing from the best point and from three fixed starts; the best subset is kept.
    Returns discounts (nan for windows not offered), profit and the active pattern."""
    Ds = list(Ds); best = (-np.inf, None, None)
    for r_ in range(1, len(Ds) + 1):
        for sub in combinations(range(len(Ds)), r_):
            Dsub = [Ds[i] for i in sub]
            f = lambda d: -menu_eval(d, Dsub, L, arrivals, **kw)
            if r_ == 1:
                d1, P1 = opt_single(Dsub[0], L, arrivals, **kw); cand = (P1, np.array([d1]))
            else:
                de = differential_evolution(f, [(0, 1)] * r_, seed=seed, tol=1e-10, popsize=20, maxiter=400,
                                            polish=False)
                cand = (-de.fun, de.x)
                for s0 in [de.x, np.linspace(0.2, 0.5, r_), np.linspace(0.3, 0.55, r_), np.full(r_, 0.4)]:
                    nm = minimize(f, s0, method="Nelder-Mead",
                                  options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 4000})
                    if -nm.fun > cand[0]:
                        cand = (-nm.fun, np.clip(nm.x, 0, 1))
            if cand[0] > best[0] + 1e-12:
                full = np.full(len(Ds), np.nan); full[list(sub)] = cand[1]; best = (cand[0], full, sub)
    P, d, sub = best
    det = menu_eval(np.nan_to_num(d, nan=0.0), Ds, L, arrivals, details=True, **kw)
    active = "".join("1" if det["x"][i] > 1e-9 else "0" for i in range(len(Ds)))
    return d, P, active
