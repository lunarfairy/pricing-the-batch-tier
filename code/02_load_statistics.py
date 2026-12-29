"""Step 2. Load-curve statistics: Table 2, Tables EC.1 and EC.2, pooling and the window set W (Section 5.2)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # make common.py importable
import numpy as np
import pandas as pd

from common import (OUT_TABLES, SERVICES, XGRID, capcurve, daily_profile, eta, load_minutes, pooled_series,
                    work_series)

WINDOWS = [1, 2, 4, 6, 8, 12, 16, 20, 24, 36, 48, 72, 96, 120, 144, 168]


def dfull(s, shaped):
    """Shortest integer-hour window with eta(D) = 1 (to within 1e-10)."""
    for D in range(1, 169):
        if eta(s, D, shaped) >= 1 - 1e-10:
            return D


def in_W(s, D, shaped):
    """Is D in W, i.e. c_D(x) = max{rho, 1 + x} for every x on XGRID?"""
    c = capcurve(s, D, shaped)
    return bool(np.all(c <= np.maximum(s.max(), 1 + XGRID) + 1e-9))


def main():
    rows, etas = [], {}
    for n in SERVICES:
        df = load_minutes(n); s = work_series(n); s5 = work_series(n, "5min")
        prof = daily_profile(s); d = s.resample("1D").mean()
        etas[("uniform", n)] = [eta(s.values, D, False) for D in WINDOWS]
        etas[("shaped", n)] = [eta(s.values, D, True) for D in WINDOWS]
        df_u, df_s = dfull(s.values, False), dfull(s.values, True)
        rows.append(dict(
            trace=n, start=str(df.index[0].date()), end=str(df.index[-1].date()),
            requests_M=df.n.sum() / 1e6, ctx_per_req=df.ctx.sum() / df.n.sum(),
            gen_per_req=df.gen.sum() / df.n.sum(), rho_hourly=s.max(), rho_5min=s5.max(),
            p99_hourly=s.quantile(.99), rho_daily_profile=prof.max(), trough_daily_profile=prof.min(),
            weekend_weekday=d[d.index.dayofweek >= 5].mean() / d[d.index.dayofweek < 5].mean(),
            idle_share=1 - 1 / s.max(), eta24_uniform=eta(s.values, 24, False),
            eta24_shaped=eta(s.values, 24, True), Dfull_uniform=df_u, Dfull_shaped=df_s,
            Dfull_uniform_in_W=in_W(s.values, df_u, False), Dfull_shaped_in_W=in_W(s.values, df_s, True),
            prev_uniform_in_W=in_W(s.values, df_u - 1, False), prev_shaped_in_W=in_W(s.values, df_s - 1, True),
            eta_prev_uniform=eta(s.values, df_u - 1, False), eta_prev_shaped=eta(s.values, df_s - 1, True)))
    T2 = pd.DataFrame(rows); T2.to_csv(OUT_TABLES / "table2_load_statistics.csv", index=False)
    print(T2.round(4).T.to_string())

    E = pd.DataFrame(etas, index=pd.Index(WINDOWS, name="D_h"))
    E.to_csv(OUT_TABLES / "tableEC2_usable_valley_by_window.csv"); print(E.round(2).to_string())

    res = []
    for n in SERVICES:
        for label, m in [("requests", "requests"), ("context tokens", "ctx"), ("generated tokens", "gen"),
                         ("ctx + 4 gen (baseline)", None)]:
            s = work_series(n, measure=m); p = daily_profile(s)
            res.append(dict(trace=n, measure=label, PMR_week=s.max(), P99_over_mean=s.quantile(.99),
                            PMR_daily_profile=p.max(), trough_daily_profile=p.min()))
        s = work_series(n, c=20.0); p = daily_profile(s)
        res.append(dict(trace=n, measure="ctx + 20 gen", PMR_week=s.max(), P99_over_mean=s.quantile(.99),
                        PMR_daily_profile=p.max(), trough_daily_profile=p.min()))
    PMR = pd.DataFrame(res); PMR.to_csv(OUT_TABLES / "tableEC1_pmr_by_work_measure.csv", index=False)
    print(PMR.round(3).to_string())

    pool, wc, wv = pooled_series()
    print(f"overlap {pool.index[0]} to {pool.index[-1]}: code PMR {wc.max() / wc.mean():.4f}, conv PMR "
          f"{wv.max() / wv.mean():.4f}, pooled PMR {pool.max():.4f}, code work share {wc.sum() / (wc.sum() + wv.sum()):.3f}")


if __name__ == "__main__":
    main()
