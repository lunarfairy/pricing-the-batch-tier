"""Step 5. Window design (Table EC.7), menus of windows (Table 4) and menu robustness (Table EC.8).

All profits use exact integration over the intervals of delay sensitivity on which each tier is chosen and
the exact multi-class capacity requirement (e-companion EC.7); menus are optimized over every subset of
windows by differential evolution with Nelder-Mead polishing."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # make common.py importable
import numpy as np
import pandas as pd

from common import OUT_TABLES, make_lines, menu_eval, opt_menu, opt_single, work_series

DLIST = [2, 4, 8, 12, 16, 24, 36, 48, 72, 120, 168]


def main():
    L = {n: make_lines(work_series(n).values, 168 + 24 + 2) for n in ("code", "conv")}
    # single windows (Table EC.7), alpha in {0, 0.5, 1}
    W = []
    for n in ("code", "conv"):
        for arr in ("uniform", "shaped"):
            for alpha in (0.0, 0.5, 1.0):
                S = {D: opt_single(D, L[n], arr, alpha=alpha) for D in DLIST}
                best = max(P for _, P in S.values()); ties = [D for D in DLIST if S[D][1] >= best - 1e-9]
                W.append(dict(trace=n, arrivals=arr, alpha=alpha, Dstar=min(ties), Dstar_ties=",".join(map(str, ties)),
                              dstar_at_Dstar=S[min(ties)][0], gain_vs_24=best / S[24][1] - 1, d24=S[24][0],
                              **{f"d_{D}h": S[D][0] for D in (4, 8, 24)}))
    W = pd.DataFrame(W); W.to_csv(OUT_TABLES / "tableEC7_single_window.csv", index=False); print(W.round(4).to_string())

    # menus (Table 4 and Table EC.8)
    rows = []
    for n in ("code", "conv"):
        for arr in ("uniform", "shaped", "mixed"):
            for alpha in (0.5, 1.0):
                for phi0 in ((0.0, 0.05) if arr != "mixed" else (0.0,)):
                    kw = dict(alpha=alpha, phi0=phi0)
                    S = {D: opt_single(D, L[n], arr, **kw) for D in DLIST}
                    Dbest = max(S, key=lambda D: S[D][1]); Dset = max([2, 8, 24], key=lambda D: S[D][1])
                    d3, P3, a3 = opt_menu([2, 8, 24], L[n], arr, **kw)
                    d4, P4, a4 = (opt_menu([2, 4, 8, 24], L[n], arr, **kw) if (phi0 == 0 and arr != "mixed")
                                  else (np.full(4, np.nan), np.nan, ""))
                    Pob = menu_eval([0.3, 0.4, 0.5], [2, 8, 24], L[n], arr, **kw)
                    P50 = menu_eval([0.5], [24], L[n], arr, **kw)
                    rows.append(dict(trace=n, arrivals=arr, alpha=alpha, phi0=phi0, d24_single=S[24][0], P24=S[24][1],
                                     Dbest=Dbest, d_best=S[Dbest][0], Pbest=S[Dbest][1], Dbest_in_set=Dset, Pbest_in_set=S[Dset][1],
                                     d2=d3[0], d8=d3[1], d24=d3[2], active=a3, Pmenu=P3,
                                     m4_d2=d4[0], m4_d4=d4[1], m4_d8=d4[2], m4_d24=d4[3], active4=a4, Pmenu4=P4,
                                     Pobserved=Pob, Pflat50=P50))
                    print(n, arr, alpha, phi0, a3, np.round(d3, 4), a4)
    M = pd.DataFrame(rows)
    M["menu_gain_vs_24"] = M.Pmenu / M.P24 - 1
    M["menu_gain_vs_best_in_set"] = M.Pmenu / M.Pbest_in_set - 1
    M["menu_gain_vs_best_single"] = M.Pmenu / M.Pbest - 1
    M["menu4_gain_vs_best_single"] = M.Pmenu4 / M.Pbest - 1
    M["best_single_vs_24"] = M.Pbest / M.P24 - 1
    M["observed_regret_vs_menu"] = (M.Pmenu - M.Pobserved) / M.Pmenu
    M["observed_vs_best_single"] = M.Pobserved / M.Pbest - 1
    M["observed_vs_flat50"] = M.Pobserved / M.Pflat50 - 1
    M.to_csv(OUT_TABLES / "table4_window_menu.csv", index=False)
    show = ["trace", "arrivals", "alpha", "phi0", "active", "d2", "d8", "d24", "menu_gain_vs_24", "menu_gain_vs_best_in_set",
            "menu_gain_vs_best_single", "menu4_gain_vs_best_single", "observed_regret_vs_menu", "observed_vs_best_single"]
    print(M[show].round(4).to_string())


if __name__ == "__main__":
    main()
