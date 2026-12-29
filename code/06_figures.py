"""Step 6. Figures 1-4 (run after steps 2-5)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # make common.py importable
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import BASE, OUT_FIGS, OUT_TABLES, measured_rho, profit, solve, work_series

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "legend.frameon": False, "axes.titlelocation": "left"})
COLS = {"code": "#1f5aa6", "conv": "#b5651d"}
NAMES = {"code": "Code assistant service", "conv": "Conversation service"}


def letter(ax, s, dx=-0.2):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def fig1():
    fig, axes = plt.subplots(2, 1, figsize=(6.38, 3.7), layout="constrained")
    for ax, (n, lab) in zip(axes, [("code", "a"), ("conv", "b")]):
        s = work_series(n); rho = s.max(); x = np.arange(len(s)) / 24.0
        ax.fill_between(x, s.values, rho, color=COLS[n], alpha=0.12, lw=0)
        ax.plot(x, s.values, color=COLS[n], lw=1.0)
        ax.axhline(rho, color="0.25", lw=0.9, ls="--"); ax.axhline(1.0, color="0.55", lw=0.6, ls=":")
        days = pd.date_range(s.index[0], periods=7, freq="D")
        ax.set_xticks(np.arange(7) + 0.5); ax.set_xticklabels([d.strftime("%a %d May") for d in days])
        ax.set_xlim(0, 7); ax.set_ylim(0, rho * 1.08); ax.set_ylabel("Load / weekly mean")
        ax.set_title(f"{NAMES[n]}: peak-to-mean ratio $\\rho$ = {rho:.2f}"); letter(ax, lab, -0.1)
    handles = [Line2D([], [], color="0.3", lw=1.0, label="interactive load (hourly)"),
               Patch(color="0.3", alpha=0.15, label="idle capacity (valley)"),
               Line2D([], [], color="0.25", lw=0.9, ls="--", label="capacity at weekly peak"),
               Line2D([], [], color="0.55", lw=0.6, ls=":", label="weekly mean")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    return fig, OUT_FIGS / "fig1_load_curves.png"


def fig2():
    E = pd.read_csv(OUT_TABLES / "tableEC2_usable_valley_by_window.csv", header=[0, 1], index_col=0)
    S = pd.read_csv(OUT_TABLES / "tableEC3_simulation.csv")
    sty = {("code", False): dict(color=COLS["code"], ls="-", marker="o"), ("code", True): dict(color=COLS["code"], ls="--", marker="s"),
           ("conv", False): dict(color=COLS["conv"], ls="-", marker="^"), ("conv", True): dict(color=COLS["conv"], ls="--", marker="D")}
    labs = {("code", False): "code, uniform arrivals", ("code", True): "code, business-hours arrivals",
            ("conv", False): "conversation, uniform arrivals", ("conv", True): "conversation, business-hours arrivals"}
    fig, axes = plt.subplots(1, 2, figsize=(6.38, 2.7), layout="constrained")
    D = E.index.values
    for (n, sh), st in sty.items():
        axes[0].plot(D, E[("shaped" if sh else "uniform", n)].values, ms=3, lw=1.1, label=labs[(n, sh)], **st)
        d = S[(S.trace == n) & (S.shaped == sh)].sort_values("f")
        axes[1].fill_between(d.f, d.late_q05, d.late_q95, color=st["color"], alpha=0.15, lw=0)
        axes[1].plot(d.f, d.late_mean, ms=3, lw=1.1, **st)
        thr = E.loc[24, ("shaped" if sh else "uniform", n)]
        axes[1].plot([thr], [0.72], marker="v", color=st["color"], ms=5, ls="none", mfc=("white" if sh else st["color"]))
    ax = axes[0]; ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8, 24, 48, 168])
    ax.set_xticklabels(["1", "2", "4", "8", "24", "48", "168"]); ax.minorticks_off()
    ax.axvline(24, color="0.6", lw=0.6, ls=":"); ax.set_xlabel("Completion window $D$ (hours)")
    ax.set_ylabel("Usable idle share $\\eta(D)$"); ax.set_ylim(-0.03, 1.05); letter(ax, "a")
    ax = axes[1]; ax.set_xlabel("Batch volume / mean idle capacity"); ax.set_ylabel("Late share of batch work")
    ax.set_ylim(-0.03, 0.76); ax.set_xlim(0.47, 1.03)
    ax.text(0.49, 0.50, "triangles: fluid threshold\n$\\eta$(24 h) from panel a", va="center", fontsize=7, color="#6B6B6B")
    letter(ax, "b")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncols=2)
    return fig, OUT_FIGS / "fig2_window_feasibility.png"


def fig3():
    A = pd.read_csv(OUT_TABLES / "fig3b_dstar_vs_rho.csv"); C = pd.read_csv(OUT_TABLES / "fig3c_dstar_vs_gamma.csv")
    RHO = measured_rho(); rho_mark = {"conv": RHO["conv"], "code": RHO["code"]}
    dd = np.linspace(0, 0.72, 500)
    fig, axes = plt.subplots(1, 3, figsize=(6.38, 2.45), layout="constrained")
    ax = axes[0]
    for n in ("conv", "code"):
        r = rho_mark[n]; o = solve(rho=r, **BASE)
        ax.plot(dd, profit(dd, rho=r, **BASE) / o["P0"], color=COLS[n], lw=1.2,
                label=("conversation" if n == "conv" else "code") + f", $\\rho$={r:.2f}")
        ax.plot([o["dstar"]], [o["Pstar"] / o["P0"]], "o", color=COLS[n], ms=4)
        if not np.isnan(o["dbar"]):
            ax.plot([o["dbar"]], [profit(o["dbar"], rho=r, **BASE) / o["P0"]], marker="|", color=COLS[n], ms=9, mew=1.5)
    ax.plot([], [], "o", color="0.4", ms=4, label="optimum $d^*$")
    ax.plot([], [], marker="|", ls="none", color="0.4", ms=8, mew=1.5, label="valley just full")
    ax.vlines(0.5, 0.86, 1.46, color="0.6", lw=0.6, ls=":"); ax.axhline(1.0, color="0.6", lw=0.6)
    ax.set_xlabel("Batch discount $d$"); ax.set_ylabel("Profit / no-batch profit"); ax.set_ylim(0.86, 1.88)
    ax.set_yticks([0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]); ax.legend(loc="upper left", fontsize=7); letter(ax, "a", -0.26)
    ax = axes[1]
    for e, c, m in [(0.0, "#9a9a9a", "o"), (1.0, "#6f6f6f", "s"), (2.0, "#404040", "^"), (3.0, "#111111", "D")]:
        g = A[A.eps == e].sort_values("rho")
        ax.plot(g.rho, g.dstar, color=c, lw=1.1, marker=m, ms=2.5, markevery=5)
        ax.text(g.rho.iloc[-1] + 0.06, g.dstar.iloc[-1], f"$\\varepsilon$ = {e:g}", color=c, fontsize=7, va="center")
    for n, r in rho_mark.items():
        ax.axvline(r, color=COLS[n], lw=0.8, ls="--")
    ax.set_xlabel("Peak-to-mean ratio $\\rho$"); ax.set_ylabel("Optimal discount $d^*$"); ax.set_ylim(-0.02, 0.68)
    ax.set_xlim(0.9, 4.15); ax.set_xticks([1, 2, 3]); letter(ax, "b", -0.26)
    ax = axes[2]
    for lab, c, m in [("A", "#111111", "o"), ("B", "#7a7a7a", "s")]:
        g = C[C.setting == lab].sort_values("gamma")
        ax.plot(g.gamma, g.dstar, color=c, lw=1.2, marker=m, ms=2.5, markevery=6, label=f"setting {lab}")
        ax.axhline(g.dbar.iloc[0], color=c, lw=0.7, ls="--")
        ax.axvline(g.gamma_bar.iloc[0], color=c, lw=0.6, ls=":")
    ax.set_xlabel("Capacity cost $\\gamma$"); ax.set_ylabel("Optimal discount $d^*$"); ax.set_ylim(-0.02, 0.6)
    ax.set_xlim(0, 0.6); ax.legend(loc="lower right", fontsize=7); letter(ax, "c", -0.26)
    return fig, OUT_FIGS / "fig3_optimal_discount.png"


def fig4():
    H = pd.read_csv(OUT_TABLES / "fig4_heatmap.csv")
    RHO = measured_rho(); rho_mark = {"conv": RHO["conv"], "code": RHO["code"]}
    fig, axes = plt.subplots(1, 2, figsize=(6.38, 2.7), layout="constrained", sharey=True)
    for ax, (n, lab) in zip(axes, [("conv", "a"), ("code", "b")]):
        h = H[H.service == n]; Z = h.pivot(index="eps", columns="mu", values="dstar"); R = h.pivot(index="eps", columns="mu", values="regret50")
        im = ax.pcolormesh(Z.columns.values, Z.index.values, Z.values, cmap="viridis", vmin=0, vmax=0.7, shading="nearest", rasterized=True)
        ax.contour(Z.columns.values, Z.index.values, Z.values, levels=[0.5], colors="white", linewidths=1.0)
        ax.contour(R.columns.values, R.index.values, R.values, levels=[0.01], colors="black", linewidths=0.9, linestyles="--")
        g = 1 - BASE["k"] - BASE["gamma"] * rho_mark[n]
        if 1 / g <= 4:
            ax.axhline(1 / g, color="#d9d9d9", lw=1.0, ls=":")
        ax.set_xlabel("Mean delay cost of a 24-h wait $\\mu$")
        ax.set_title(("Conversation" if n == "conv" else "Code") + f", $\\rho$ = {rho_mark[n]:.2f}"); letter(ax, lab, -0.12 if lab == "b" else -0.2)
    axes[0].set_ylabel("Latent-demand elasticity $\\varepsilon$")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02); cb.set_label("Optimal discount $d^*$")
    handles = [Line2D([], [], color="white", lw=1.0, label="$d^*$ = 0.5"),
               Line2D([], [], color="black", lw=0.9, ls="--", label="flat 50% within 1% of optimal profit"),
               Line2D([], [], color="#d9d9d9", lw=1.0, ls=":", label="$\\varepsilon = 1/g$")]
    leg = fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=True, facecolor="#808080", edgecolor="none", framealpha=1.0)
    for t in leg.get_texts():
        t.set_color("white")
    return fig, OUT_FIGS / "fig4_discount_map.png"


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4):
        fig, path = f(); fig.savefig(path); plt.close(fig)
    print("figures written to", OUT_FIGS)
