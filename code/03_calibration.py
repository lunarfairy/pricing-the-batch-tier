"""Step 3. Calibrated optimal discounts: Table 3, data for Figures 3 and 4, the robustness grid
(Tables EC.5 and EC.6), the shape and pinning checks (EC.3) and the checks of Propositions 3-7 and 9."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # make common.py importable
import numpy as np
import pandas as pd

from common import (BASE, DGRID, OUT_TABLES, daily_profile, demand, gamma_pin, make_lines, measured_rho, menu_eval,
                    opt_single, profit, shape_check, solve, solve_sunk, work_series)

CASES = [("Baseline", dict(BASE), ("conv", "pooled", "code")),
         ("Pure migration", dict(BASE, eps=0.0), ("conv", "pooled", "code")),
         ("Low elasticity", dict(BASE, eps=1.0), ("conv", "code")),
         ("High elasticity", dict(BASE, eps=3.0), ("conv", "pooled", "code")),
         ("More deferrable", dict(BASE, beta=0.5), ("conv", "pooled", "code")),
         ("Patient", dict(BASE, mu=0.1), ("conv", "code")),
         ("Costly capacity", dict(BASE, gamma=0.25), ("conv", "code"))]


def table3(RHO, L):
    rows = []
    for cname, pars, svcs in CASES:
        for svc in svcs:
            rho = RHO[svc]; o = solve(rho=rho, **pars)
            db, gbar, gV, gS = gamma_pin(pars["beta"], pars["mu"], pars["eps"], rho, pars["k"])
            g = 1 - pars["k"] - pars["gamma"] * rho
            r = dict(case=cname, service=svc, rho=rho, **o, gamma_bar=gbar, gamma_V=gV, gamma_S=gS,
                     pinned=bool(not np.isnan(gbar) and pars["gamma"] >= gbar), g=g, eps_g=pars["eps"] * g,
                     epsU_max=(1 / g - pars["beta"] * pars["eps"]) / (1 - pars["beta"]),
                     new_share=1 - o["mig_share"], new_share_needed50=max(0.0, (0.5 - pars["gamma"] * rho) / g))
            sr = solve_sunk(pars["beta"], pars["mu"], pars["eps"], rho, pars["k"])
            r.update(dSR=sr["dSR"], dSR_unc=sr["dSR_unc"], dtil=sr["dtil"], gainSR=sr["PSR"] / sr["PSR0"] - 1)
            if svc in L:
                for arr in ("uniform", "shaped"):
                    d24, P24 = opt_single(24, L[svc], arr, alpha=1.0, **pars)
                    P50 = menu_eval([0.5], [24], L[svc], arr, alpha=1.0, **pars)
                    P0 = menu_eval([0.0], [24], L[svc], arr, alpha=1.0, **pars)
                    tag = "u" if arr == "uniform" else "bh"
                    r.update({f"d24_{tag}": d24, f"regret50_24_{tag}": (P24 - P50) / P24,
                              f"captured50_24_{tag}": (P50 - P0) / (P24 - P0)})
            rows.append(r)
    T3 = pd.DataFrame(rows); T3.to_csv(OUT_TABLES / "table3_calibrated_discounts.csv", index=False)
    cols = ["case", "service", "dstar", "dbar", "pinned", "gain", "regret50", "captured50", "mig_share", "dSR",
            "epsU_max", "regret50_24_u", "regret50_24_bh", "d24_u", "d24_bh"]
    print(T3[cols].round(4).to_string())
    return T3


def figure_data(RHO):
    A = [dict(eps=e, rho=r, **solve(0.3, 0.3, e, r, 0.2, 0.05)) for e in (0.0, 1.0, 2.0, 3.0)
         for r in np.round(np.linspace(1.0, 3.5, 51), 3)]
    pd.DataFrame(A).to_csv(OUT_TABLES / "fig3b_dstar_vs_rho.csv", index=False)
    gam = np.round(np.linspace(0.02, 0.58, 57), 3); C = []   # admissible at rho = 1.6: gamma < 0.95 / 1.6
    for lab, pars in [("A", dict(beta=0.3, mu=0.3, eps=2.0)), ("B", dict(beta=0.4, mu=0.2, eps=1.0))]:
        db, gbar, gV, gS = gamma_pin(rho=1.6, k=0.05, **pars)
        print(f"Figure 3(c) setting {lab}: dbar={db:.4f}, exact pinning threshold {gbar:.4f} (local {gV:.4f}, {gS:.4f})")
        for g in gam:
            C.append(dict(setting=lab, gamma=g, gamma_bar=gbar, **solve(rho=1.6, gamma=g, k=0.05, **pars)))
    pd.DataFrame(C).to_csv(OUT_TABLES / "fig3c_dstar_vs_gamma.csv", index=False)
    H = []
    for svc in ("conv", "code"):
        for mu in np.round(np.linspace(0.05, 1.5, 59), 4):
            for eps in np.round(np.linspace(0, 4, 41), 3):
                H.append(dict(service=svc, mu=mu, eps=eps, **solve(0.3, mu, eps, RHO[svc], 0.2, 0.05)))
    H = pd.DataFrame(H); H.to_csv(OUT_TABLES / "fig4_heatmap.csv", index=False)
    print(H.groupby("service").apply(lambda h: pd.Series(dict(
        regret50_lt1=(h.regret50 < 0.01).mean(), regret50_lt1_above_disc=((h.regret50 < 0.01) & (h.eps * (1 - 0.05 - 0.2 * RHO[h.name]) > 1)).sum() / max((h.regret50 < 0.01).sum(), 1),
        dmin=h.dstar.min(), dmax=h.dstar.max()))).round(3))


def grid(RHO):
    s_conv, s_code = work_series("conv"), work_series("code")
    rhos = [float(daily_profile(s_conv).max()), RHO["conv"], RHO["pooled"], float(daily_profile(s_code).max()), RHO["code"]]
    print("grid peak-to-mean ratios:", np.round(rhos, 4))
    G = []
    for rho in rhos:
        for beta in (0.1, 0.2, 0.3, 0.4, 0.5):
            for mu in (0.1, 0.2, 0.3, 0.5, 0.8):
                for eps in (0.5, 1, 2, 3):
                    for gamma in (0.1, 0.2, 0.3):
                        G.append(dict(rho=rho, beta=beta, mu=mu, eps=eps, gamma=gamma, **solve(beta, mu, eps, rho, gamma, 0.05)))
    G = pd.DataFrame(G); G["g"] = 1 - 0.05 - G.gamma * G.rho
    G = G[G.g > 0].copy()
    for dd in (30, 40, 50):
        G[f"regret{dd}"] = (G.Pstar - G[f"P{dd}"]) / G.Pstar
        G[f"captured{dd}"] = (G[f"P{dd}"] - G.P0) / (G.Pstar - G.P0)
    G["pinned"] = (G.dstar - G.dbar).abs() < 1e-7
    G.to_csv(OUT_TABLES / "grid_robustness_all.csv", index=False)
    GS = G.groupby("rho").agg(n=("dstar", "size"), median_d=("dstar", "median"),
                              q25=("dstar", lambda x: x.quantile(.25)), q75=("dstar", lambda x: x.quantile(.75)),
                              share_reg_lt1=("regret50", lambda x: (x < 0.01).mean()),
                              share_reg_lt5=("regret50", lambda x: (x < 0.05).mean()),
                              med_regret=("regret50", "median"), share_50_loses=("captured50", lambda x: (x < 0).mean()),
                              share_pinned=("pinned", "mean"), share_nofill=("dbar", lambda x: x.isna().mean()),
                              mean_reg30=("regret30", "mean"), mean_reg40=("regret40", "mean"), mean_reg50=("regret50", "mean"))
    GS.to_csv(OUT_TABLES / "tableEC5_grid_summary.csv"); print(GS.round(3).to_string())
    FL = []
    for lab, sub in [("all", G), ("margin >= 0.01", G[G.g >= 0.01])]:
        for dd in (30, 40, 50):
            FL.append(dict(set=lab, flat=dd, n=len(sub), mean_regret=sub[f"regret{dd}"].mean(),
                           share_regret_lt5=(sub[f"regret{dd}"] < 0.05).mean(),
                           share_below_nobatch=(sub[f"P{dd}"] < sub.P0).mean(),
                           share_captured_ge95=(sub[f"captured{dd}"] >= 0.95).mean(),
                           median_captured=sub[f"captured{dd}"].median()))
    FL = pd.DataFrame(FL); FL.to_csv(OUT_TABLES / "tableEC6_flat_discounts.csv", index=False); print(FL.round(3).to_string())
    print("flat 40% beats flat 50%:", int((G.P40 > G.P50).sum()), "of", len(G), "| flat 30% beats 50%:", int((G.P30 > G.P50).sum()))
    CT = G.groupby(["rho", "eps"]).agg(n=("dstar", "size"), median_d=("dstar", "median"),
                                       share_50_loses=("captured50", lambda x: (x < 0).mean()),
                                       med_regret50=("regret50", "median"), share_reg50_lt5=("regret50", lambda x: (x < 0.05).mean()),
                                       mean_reg30=("regret30", "mean"), mean_reg40=("regret40", "mean"), mean_reg50=("regret50", "mean"))
    CT.to_csv(OUT_TABLES / "tableEC6_by_elasticity.csv"); print(CT.round(3).to_string())
    piv = G.pivot_table(index=["beta", "mu", "eps", "gamma"], columns="rho", values="dstar").dropna()
    print("combinations at all rho:", len(piv), "| d* nondecreasing in rho:", int((np.diff(piv.values, axis=1) >= -1e-6).all(axis=1).sum()))
    pb = G.pivot_table(index=["rho", "mu", "eps", "gamma"], columns="beta", values="dstar").dropna()
    print("combinations at all beta:", len(pb), "| d* nonincreasing in beta:", int((np.diff(pb.values, axis=1) <= 1e-6).all(axis=1).sum()))
    disc = G[G.eps * G.g <= 1]
    print("cells with eps*g <= 1:", len(disc), "| of these with d* > gamma*rho:", int((disc.dstar > disc.gamma * disc.rho + 1e-6).sum()))
    print("cells needing negative urgent elasticity for p = 1 to be no higher than the single-tier optimum:",
          int(((1 / G.g - G.beta * G.eps) / (1 - G.beta) < 0).sum()))
    return G


def shape_and_pinning_checks():
    rows = []
    for beta in (0.1, 0.3, 0.5, 0.7):
        for mu in (0.05, 0.2, 0.5, 1.0, 1.5):
            for eps in (0, 1, 2, 3, 4):
                for rho in (1.0, 1.3, 1.6, 2.2, 3.2):
                    for gamma in (0.05, 0.2, 0.4):
                        if 0.05 + gamma * rho >= 1:
                            continue
                        P = profit(DGRID, beta, mu, eps, rho, gamma, 0.05); nmax, nmin = shape_check(P)
                        o = solve(beta, mu, eps, rho, gamma, 0.05)
                        db, gbar, gV, gS = gamma_pin(beta, mu, eps, rho, 0.05) if rho > 1 else (np.nan,) * 4
                        local = (not np.isnan(db)) and gamma > max(gV, gS)
                        glob = (not np.isnan(db)) and abs(o["dstar"] - db) < 1e-7
                        rows.append(dict(beta=beta, mu=mu, eps=eps, rho=rho, gamma=gamma, nmax=nmax, nmin=nmin,
                                         local_pin=local, global_pin=glob, gamma_bar=gbar,
                                         gamma_loc=max(gV, gS) if not np.isnan(db) else np.nan))
    S = pd.DataFrame(rows); S.to_csv(OUT_TABLES / "ec2_shape_checks.csv", index=False)
    print(f"admissible profiles: {len(S)} | more than one interior local maximum: {(S.nmax > 1).sum()} | "
          f"an interior local minimum (not unimodal): {(S.nmin > 0).sum()} | unimodal: {(S.nmin == 0).sum()}")
    print(f"local pinning conditions hold: {S.local_pin.sum()} | of these, kink is not the global optimum: "
          f"{(S.local_pin & ~S.global_pin).sum()} | gamma_bar > local threshold: {((S.gamma_bar - S.gamma_loc) > 1e-4).sum()}")


def bound_checks(RHO):
    s_conv, s_code = work_series("conv"), work_series("code")
    rhos = [float(daily_profile(s_conv).max()), RHO["conv"], RHO["pooled"], float(daily_profile(s_code).max()), RHO["code"]]
    bad = tot = 0
    for rho in rhos:
        for beta in (0.1, 0.3, 0.5):
            for mu in (0.1, 0.3, 0.8):
                for gamma in (0.1, 0.2, 0.3):
                    if 0.05 + gamma * rho >= 1:
                        continue
                    o = solve(beta, mu, 0.0, rho, gamma, 0.05); tot += 1
                    bad += not (0 < o["dstar"] < gamma * rho)
    print(f"Proposition 3: 0 < d* < gamma*rho violated in {bad} of {tot} pure-migration cases")


def examples():
    """Numerical examples used in the e-companion (EC.2)."""
    rows = []
    # identical volumes and migrant share at d = 0.5, opposite marginal profit (conversation costs)
    from scipy.optimize import brentq
    rho, k, gamma, d0, M0, Q0 = 1.6, 0.05, 0.2, 0.5, 0.18, 0.40
    for mu in (0.1, 0.8):
        beta = M0 / (1 - np.exp(-d0 / mu))
        eps = brentq(lambda e: demand(d0, beta, mu, e)[1] - Q0, 0.01, 10)
        h = 1e-6
        dP = (profit(d0 + h, beta, mu, eps, rho, gamma, k) - profit(d0 - h, beta, mu, eps, rho, gamma, k)) / (2 * h)
        o = solve(beta, mu, eps, rho, gamma, k)
        rows.append(dict(example="identification", mu=mu, beta=beta, eps=eps, qI=float(demand(d0, beta, mu, eps)[0]),
                         qB=float(demand(d0, beta, mu, eps)[1]), dPi=dP, dstar=o["dstar"]))
    E = pd.DataFrame(rows); E.to_csv(OUT_TABLES / "ec_examples.csv", index=False); print(E.round(6).to_string())


def main():
    RHO = measured_rho(); print("rho:", {k: round(v, 4) for k, v in RHO.items()})
    L = {n: make_lines(work_series(n).values, 168 + 24 + 2) for n in ("conv", "code")}
    table3(RHO, L); figure_data(RHO); grid(RHO); shape_and_pinning_checks(); bound_checks(RHO); examples()


if __name__ == "__main__":
    main()
