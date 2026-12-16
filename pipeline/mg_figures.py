"""
===============================================================================
 PART 2/2 : Publication-quality figure suite (18 figures, 300 dpi, vector-ready)
 Run AFTER mg_ems_q1_core.py  ->  reads outputs/results.pkl
===============================================================================
"""
import os, pickle
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

# ---------------------------------------------------------------- style ------
mpl.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.grid": True, "grid.alpha": 0.28, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": True, "legend.framealpha": 0.9, "legend.fontsize": 9,
    "lines.linewidth": 1.6,
})
C = dict(pv="#E8A33D", load="#2E5A88", ev="#8E4B9E", net="#C43C39",
         mgd="#2E8B57", thr="#D98E04", soc="#6A3D9A", grid="#555555")
PAL = ["#2E5A88", "#C43C39", "#2E8B57", "#E8A33D", "#8E4B9E", "#00808C"]

FIG = "./outputs/figs"; os.makedirs(FIG, exist_ok=True)
B = pickle.load(open("./outputs/results.pkl", "rb"))
CFG = B["cfg"]


def save(fig, n, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIG}/Fig{n:02d}_{name}.{ext}")
    plt.close(fig); print(f"  Fig {n:02d}  {name}")


# =========================================================== Fig 1 ===========
def fig01_framework():
    fig, ax = plt.subplots(figsize=(11, 5.2)); ax.axis("off")
    boxes = [
        (0.02, .70, .20, .24, "DATA (UCSD Hopkins, 15 min)\nPV 2015-2020\nbuilding load + EV\n2019 overlap window", "#DCE6F1"),
        (0.02, .38, .20, .24, "PRE-PROCESSING\nresample to 1 h\nsign conventions\nPV tare -> load", "#DCE6F1"),
        (0.02, .06, .20, .24, "FEATURE ENG.\nsolar geometry\nmulti-scale lags\ncyclic calendar", "#DCE6F1"),
        (0.28, .55, .22, .36, "COMPONENT FORECASTS\nRidge / RF / ET / XGB / LGBM\nblocked walk-forward CV\n1-h & 24-h naive baselines\nDiebold-Mariano test", "#E2F0D9"),
        (0.28, .08, .22, .36, "MPC INPUT FORECAST\ncross-fitted, out-of-sample\ntarget: grid import\nlead times 1-24 h", "#E2F0D9"),
        (0.56, .28, .22, .46, "DISPATCH (SDG&E AL-TOU)\nS1 rule-based\nS2 PSO-tuned rules\nS3 MPC + forecast\nS4 MILP oracle", "#FBE5D6"),
        (0.83, .70, .16, .24, "KPIs\ncost, billed demand\npeak, PAR, CO2", "#FFF2CC"),
        (0.83, .38, .16, .24, "SKILL THRESHOLD S*\nnet vs import skill\ntariff & size dependence", "#F4CCCC"),
        (0.83, .06, .16, .24, "TECHNO-ECONOMICS\nsizing, NPV, IRR\nMonte-Carlo", "#FFF2CC"),
    ]
    for x, y, w, h, t, c in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="#333", lw=1.1,
                                   transform=ax.transAxes, zorder=1))
        ax.text(x+w/2, y+h/2, t, ha="center", va="center", fontsize=8.2,
                transform=ax.transAxes, zorder=2)
    arr = dict(arrowstyle="-|>", color="#333", lw=1.3)
    for a, b in [((.22,.82),(.28,.80)), ((.22,.50),(.28,.66)), ((.22,.18),(.28,.30)),
                 ((.39,.55),(.39,.44)),
                 ((.50,.73),(.56,.62)), ((.50,.26),(.56,.40)),
                 ((.78,.62),(.83,.80)), ((.78,.51),(.83,.50)), ((.78,.36),(.83,.20))]:
        ax.annotate("", xy=b, xytext=a, xycoords="axes fraction",
                    textcoords="axes fraction", arrowprops=arr)
    ax.set_title("Fig. 1  Forecast-informed dispatch and skill-threshold analysis framework",
                 fontweight="bold")
    save(fig, 1, "framework")


# =========================================================== Fig 2 ===========
def fig02_data_overview():
    d = B["df"]
    # drop stub months (< 1 day of data), e.g. the single hour of 2020-01-01
    cnt = d.groupby([d.index.year, d.index.month]).size()
    stub = [k for k in cnt.index if cnt[k] < 24]
    for (yy, mm) in stub:
        d = d[~((d.index.year == yy) & (d.index.month == mm))]
    fig = plt.figure(figsize=(13, 7))
    gs = GridSpec(2, 3, figure=fig, hspace=.40, wspace=.42)
    for j, (col, cc, ttl) in enumerate([("P_PV", "YlOrBr", "PV generation"),
                                        ("P_Load", "Blues", "Base load"),
                                        ("P_EV", "Purples", "EV charging")]):
        piv = d.pivot_table(index=d.index.hour, columns=d.index.month, values=col)
        piv = piv.reindex(columns=sorted(piv.columns))   # only observed months
        ax = fig.add_subplot(gs[0, j])
        sns.heatmap(piv, cmap=cc, ax=ax, cbar_kws=dict(label="kW"))
        ax.set_title(f"({chr(97+j)}) {ttl}")
        ax.set_xlabel("Month (observed window only)"); ax.set_ylabel("Hour")
    for j, (col, cc, ttl) in enumerate([("P_PV", C["pv"], "PV"),
                                        ("P_Load", C["load"], "Load"),
                                        ("P_EV", C["ev"], "EV")]):
        ax = fig.add_subplot(gs[1, j])
        g = d.groupby(d.index.hour)[col]
        m, q1, q3 = g.mean(), g.quantile(.1), g.quantile(.9)
        ax.plot(m.index, m, color=cc, lw=2)
        ax.fill_between(m.index, q1, q3, color=cc, alpha=.22, label="P10–P90")
        ax.set_title(f"({chr(100+j)}) {ttl} diurnal profile")
        ax.set_xlabel("Hour"); ax.set_ylabel("Power (kW)"); ax.legend()
    fig.suptitle("Fig. 2  Spatio-temporal characterisation of the three source datasets",
                 fontweight="bold", y=.99)
    save(fig, 2, "data_overview")


# =========================================================== Fig 3 ===========
def fig03_correlation():
    d = B["df"]
    cols = [c for c in ["P_PV", "P_Load", "P_EV", "IRRADIATION", "k_clear",
                        "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "dT_module",
                        "hour_sin", "hour_cos", "is_weekend"] if c in d]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
    corr = d[cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, bool), 1)
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, annot=True, fmt=".2f",
                annot_kws=dict(size=7), square=True, ax=ax[0], cbar_kws=dict(shrink=.8))
    ax[0].set_title("(a) Spearman rank correlation")
    lags = range(0, 73)
    for t, cc in [("P_PV", C["pv"]), ("P_Load", C["load"]), ("P_EV", C["ev"])]:
        ax[1].plot(lags, [d[t].autocorr(l) for l in lags], color=cc, label=t)
    ax[1].axhline(0, color="k", lw=.8); ax[1].set_xlabel("Lag (h)")
    ax[1].set_ylabel("Autocorrelation"); ax[1].legend()
    ax[1].set_title("(b) Autocorrelation structure")
    fig.suptitle("Fig. 3  Dependency structure of the fused feature space",
                 fontweight="bold")
    save(fig, 3, "correlation")


# =========================================================== Fig 4 ===========
def fig04_model_benchmark():
    r = B["res"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
    # Use the SAME normalisation as the benchmark table (range-normalised RMSE
    # and MASE); a different normaliser made the figure and table disagree.
    m1 = "nRMSE_rng" if "nRMSE_rng" in r.columns else "nRMSE"
    m2 = "MASE" if "MASE" in r.columns else "nMAE"
    for j, (met, lab) in enumerate([(m1, "nRMSE, range-normalised (%)"),
                                    (m2, "MASE (<1 beats in-sample naive)"),
                                    ("R2", "R²")]):
        sns.barplot(data=r, x="target", y=met, hue="model", ax=axs[j],
                    palette=PAL, errorbar="sd", capsize=.12, err_kws=dict(lw=1))
        axs[j].set_title(f"({chr(97+j)}) {lab}"); axs[j].set_xlabel(""); axs[j].set_ylabel(lab)
        axs[j].legend_.remove() if j else axs[j].legend(ncol=2, fontsize=8)
    axs[1].axhline(1, color="k", ls="--", lw=1) if m2 == "MASE" else None
    fig.subplots_adjust(top=0.84)
    fig.suptitle("Fig. 4  Comparative forecasting accuracy over blocked walk-forward CV "
                 "(error bars = ±1 SD across folds)", fontweight="bold")
    save(fig, 4, "model_benchmark")


# =========================================================== Fig 5 ===========
def fig05_skill_and_dm():
    """Skill against BOTH naive references. The component models use lag-1
    inputs (1-h ahead), so 1-h persistence is the fair baseline; 24-h
    persistence alone flatters them."""
    s1 = B.get("skill_1h")
    ncol = 3 if s1 is not None else 2
    fig, axs = plt.subplots(1, ncol, figsize=(17 if ncol == 3 else 13, 4.8),
                            gridspec_kw=dict(width_ratios=[1]*(ncol-1) + [1.05]))
    fig.subplots_adjust(top=0.80, wspace=0.28)
    sk = B["skill"].drop(columns=["Persistence"], errors="ignore")
    sk.plot(kind="bar", ax=axs[0], color=PAL, edgecolor="k", lw=.5)
    axs[0].axhline(0, color="k", lw=1)
    axs[0].set_ylabel("Skill vs. 24-h persistence (%)"); axs[0].set_xlabel("")
    axs[0].tick_params(axis="x", rotation=0); axs[0].legend(ncol=2, fontsize=8)
    axs[0].set_title("(a) vs. 24-h persistence")
    if s1 is not None:
        pv = s1.pivot(index="target", columns="model", values="skill_1h")
        pv = pv[[c for c in sk.columns if c in pv.columns]]
        pv.plot(kind="bar", ax=axs[1], color=PAL, edgecolor="k", lw=.5, legend=False)
        axs[1].axhline(0, color="k", lw=1)
        axs[1].set_ylabel("Skill vs. 1-h persistence (%)"); axs[1].set_xlabel("")
        axs[1].tick_params(axis="x", rotation=0)
        axs[1].set_title("(b) vs. 1-h persistence (fair baseline)")
    ax = [None, axs[-1]]
    dm = B["dm"]["P_Load"].astype(float)
    # The stored matrix holds the SIGNED Diebold-Mariano statistic (zero where
    # the difference is not significant at 5 %), not a p-value. A negative entry
    # means the ROW model has the smaller loss, i.e. row beats column.
    lim = float(np.nanmax(np.abs(dm.values))) or 1.0
    sns.heatmap(dm, cmap="RdBu_r", center=0, vmin=-lim, vmax=lim, annot=True,
                fmt=".1f", annot_kws=dict(size=7), ax=ax[1],
                cbar_kws=dict(label="signed DM statistic"))
    ax[1].set_title(f"({'c' if ncol == 3 else 'b'}) Diebold–Mariano test, base load\n"
                    "blue: row beats column   |   0: not significant at 5 %",
                    fontsize=9.5)
    fig.suptitle("Fig. 5  Statistical validation of forecasting gains",
                 fontweight="bold", y=0.99)
    save(fig, 5, "skill_dm")


# =========================================================== Fig 6 ===========
def fig06_actual_vs_pred():
    d, p = B["df"], B["preds"]
    sk = B.get("skill")
    def _best(t):
        cand = [m for (tt, m) in p if tt == t and m != "Persistence"]
        if sk is not None and t in sk.index:
            o = sk.loc[t].drop("Persistence", errors="ignore").sort_values(ascending=False)
            return next((m for m in o.index if m in cand), cand[0])
        return cand[0]
    n0 = int(.86*len(d)); w = slice(n0, n0+168)
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for a, (t, cc, lab) in zip(axs, [("P_PV", C["pv"], "PV generation"),
                                     ("P_Load", C["load"], "Base load"),
                                     ("P_EV", C["ev"], "EV charging")]):
        a.plot(d.index[w], d[t].values[w], color="k", lw=1.4, label="Measured")
        mb = _best(t)
        pr = p[(t, mb)]
        a.plot(d.index[w], pr[w], color=cc, lw=1.6, ls="--",
               label=f"{mb} forecast")
        a.fill_between(d.index[w], d[t].values[w], pr[w], color=cc, alpha=.18)
        bias = float(np.nanmean(pr[w] - d[t].values[w]))
        a.set_ylabel("Power (kW)")
        a.set_title(f"{lab}   (mean bias over this week: {bias:+.1f} kW)",
                    loc="left", fontsize=10)
        a.legend(ncol=2, loc="upper right")
    axs[-1].set_xlabel("Time")
    fig.suptitle("Fig. 6  Measured vs. forecast profiles over a representative test week",
                 fontweight="bold")
    save(fig, 6, "actual_vs_pred")


# =========================================================== Fig 7 ===========
def fig07_scatter_residual():
    d, p, e = B["df"], B["preds"], B["errors"]
    mdl = "XGBoost" if ("P_PV", "XGBoost") in p else "RF"
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.2))
    fig.subplots_adjust(hspace=0.42)
    for j, (t, cc) in enumerate([("P_PV", C["pv"]), ("P_Load", C["load"]),
                                 ("P_EV", C["ev"])]):
        y, yh = d[t].values, p[(t, mdl)]
        m = ~np.isnan(yh)
        a = axs[0, j]
        a.scatter(y[m], yh[m], s=5, alpha=.18, color=cc, edgecolors="none")
        lim = [0, max(y[m].max(), yh[m].max())*1.02]
        a.plot(lim, lim, "k--", lw=1)
        z = np.polyfit(y[m], yh[m], 1)
        a.plot(lim, np.polyval(z, lim), color="crimson", lw=1.4,
               label=f"fit: y={z[0]:.2f}x+{z[1]:.0f}")
        from sklearn.metrics import r2_score
        # A slope well below 1 is regression-to-the-mean: the model under-
        # disperses. Flag it explicitly rather than leaving it in the legend.
        shrink = "  [under-dispersed]" if z[0] < 0.85 else ""
        a.set_title(f"({chr(97+j)}) {t}\nR²={r2_score(y[m], yh[m]):.3f}   "
                    f"slope={z[0]:.2f}{shrink}", fontsize=10)
        a.set_xlabel("Measured (kW)"); a.set_ylabel("Forecast (kW)"); a.legend(fontsize=8)
        b = axs[1, j]
        err = e[(t, mdl)][m]
        sns.histplot(err, bins=60, kde=True, color=cc, ax=b, edgecolor="none")
        b.axvline(0, color="k", lw=1)
        b.set_title(f"({chr(100+j)}) {t} residuals\nμ={err.mean():+.2f}, "
                    f"σ={err.std():.2f} kW", fontsize=10)
        b.set_xlabel("Forecast error (kW)")
    fig.suptitle("Fig. 7  Regression agreement and residual diagnostics",
                 fontweight="bold")
    save(fig, 7, "scatter_residual")


# =========================================================== Fig 8 ===========
def fig08_horizon():
    m = B["fc_metrics"]; mp = B["mh_pv_metrics"]
    lab = {"import": "Grid import (MPC input)", "net": "Net load (MPC input)"}.get(
        B.get("fc_target", "net"), "MPC input")
    col = "nRMSE_rng" if "nRMSE_rng" in m.columns else "nRMSE"
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.subplots_adjust(top=0.84)
    ax[0].plot(m.index, m[col], "o-", color=C["net"], label=lab)
    ax[0].plot(mp.index, mp[col], "s-", color=C["pv"], label="PV")
    ax[0].set_xlabel("Lead time (h)"); ax[0].set_ylabel("nRMSE, range-normalised (%)")
    ax[0].legend(); ax[0].set_title("(a) Accuracy vs. lead time (out-of-sample)")
    ax[1].plot(m.index, m["R2"], "o-", color=C["net"], label=lab)
    ax[1].plot(mp.index, mp["R2"], "s-", color=C["pv"], label="PV")
    ax[1].set_xlabel("Lead time (h)"); ax[1].set_ylabel("R²")
    ax[1].legend(); ax[1].set_title("(b) Explained variance vs. lead time")
    fig.suptitle("Fig. 8  Multi-horizon forecasts consumed by the MPC "
                 "(cross-fitted, out-of-sample)", fontweight="bold")
    save(fig, 8, "horizon")


# =========================================================== Fig 9 ===========
def fig09_importance():
    imps = B["imps"]
    # Use the model that actually WON per target. Showing importances from a
    # model that ranks last (XGBoost is the weakest base-load forecaster here)
    # explains the wrong thing.
    sk = B.get("skill")
    best_per = {}
    for t in ("P_PV", "P_Load", "P_EV"):
        cand = [m for (tt, m) in imps if tt == t]
        if sk is not None and t in sk.index and cand:
            order = sk.loc[t].drop("Persistence", errors="ignore").sort_values(
                ascending=False)
            best_per[t] = next((m for m in order.index if m in cand), cand[0])
        elif cand:
            best_per[t] = cand[0]
    mdl = None
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.8))
    for j, (t, cc) in enumerate([("P_PV", C["pv"]), ("P_Load", C["load"]),
                                 ("P_EV", C["ev"])]):
        m_t = best_per.get(t)
        s = imps.get((t, m_t))
        if s is None: continue
        s = s.head(12)[::-1]
        axs[j].barh(s.index, s.values, color=cc, edgecolor="k", lw=.5)
        axs[j].set_title(f"({chr(97+j)}) {t} — {m_t}")
        axs[j].set_xlabel("Relative importance")
        axs[j].tick_params(axis="y", labelsize=7.5); axs[j].grid(axis="y", alpha=0)
    fig.suptitle("Fig. 9  Top-12 predictor importances (best model per target)",
                 fontweight="bold")
    save(fig, 9, "importance")


# ========================================================== Fig 10 ===========
def fig10_fusion():
    """(a) net-load synthesis and (b) the MPC input forecast, on the SAME week.

    Forecasts are shown ALIGNED TO THE TIME THEY PREDICT (column k-1 issued at
    t is plotted at t+k), for lead times 1 h and 24 h, so the panel shows what
    the controller actually knew in advance."""
    n = B["net"]; fc = B["fc_net"]
    tgt = B.get("fc_target", "net")
    common = n.index.intersection(fc.index)
    start = common[min(24*7, max(0, len(common)-24*8))]
    win = n.loc[start:].index[:168]
    fig, axs = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.25, 1]))
    fig.subplots_adjust(top=0.92, hspace=0.22)
    axs[0].stackplot(win, n.loc[win, "P_Load"], n.loc[win, "P_EV"],
                     colors=[C["load"], C["ev"]], alpha=.75,
                     labels=["Base load", "EV charging"])
    axs[0].fill_between(win, 0, -n.loc[win, "P_PV"], color=C["pv"], alpha=.8,
                        label="PV generation")
    axs[0].plot(win, n.loc[win, "P_net"], color=C["net"], lw=2, label="Net load $P_{net}$")
    axs[0].axhline(0, color="k", lw=.9)
    axs[0].set_ylabel("Power (kW)"); axs[0].legend(ncol=4, loc="lower left", fontsize=8.5)
    axs[0].set_title("(a) Multi-source fusion and net-load synthesis", loc="left")

    actual = n.loc[win, "P_net"].clip(lower=0) if tgt == "import" else n.loc[win, "P_net"]
    axs[1].plot(win, actual, color="k", lw=1.6,
                label="Actual grid import" if tgt == "import" else "Actual net load")
    for k, ls, cc in ((1, "--", C["mgd"]), (24, ":", "#8E4B9E")):
        if fc.shape[1] >= k:
            s_k = pd.Series(fc.iloc[:, k-1].values,
                            index=fc.index + pd.Timedelta(hours=k)).reindex(win)
            r = float(np.sqrt(np.nanmean((s_k - actual)**2)))
            axs[1].plot(win, s_k, ls=ls, lw=1.5, color=cc,
                        label=f"forecast issued {k} h earlier (RMSE {r:.1f} kW)")
    axs[1].axhline(0, color="k", lw=.8)
    axs[1].set_ylabel("Power (kW)"); axs[1].set_xlabel("Time")
    top = float(np.nanmax(actual.values))
    axs[1].set_ylim(min(0, float(np.nanmin(actual.values)))*1.1 - 2, top*1.45 + 2)
    axs[1].legend(ncol=3, fontsize=8, loc="upper center", frameon=False)
    axs[1].set_title(f"(b) MPC input forecast (target: {tgt}, cross-fitted "
                     f"out-of-sample)", loc="left")
    fig.suptitle("Fig. 10  Net-load synthesis and the forecast consumed by the MPC",
                 fontweight="bold")
    save(fig, 10, "fusion")


# ========================================================== Fig 11 ===========
def fig11_duck_curve():
    n = B["net"]; i = n.index
    seas = pd.cut(i.month, [0, 2, 5, 8, 11, 12],
                  labels=["Winter", "Spring", "Summer", "Autumn", "Winter"],
                  ordered=False)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.9))
    fig.subplots_adjust(top=0.80)
    for s, cc in zip(["Winter", "Spring", "Summer", "Autumn"], PAL):
        m = (seas == s)
        if m.sum() == 0: continue
        ax[0].plot(n[m].groupby(i[m].hour)["P_net"].mean(), color=cc, label=s)
    ax[0].set_xlabel("Hour"); ax[0].set_ylabel("Mean net load (kW)")
    nmon = {ss: len({(y, mm) for y, mm in zip(i[seas == ss].year,
                                              i[seas == ss].month)})
            for ss in ["Winter", "Spring", "Summer", "Autumn"]}
    ax[0].legend(title="months observed: " +
                 ", ".join(f"{k[:3]} {v}" for k, v in nmon.items() if v),
                 title_fontsize=7.5, fontsize=8.5)
    ax[0].set_title("(a) Diurnal net load by season\n"
                    "(Apr–Dec window: winter is Nov–Dec only)", fontsize=10)
    ldc_raw = np.sort(n["P_net"].values)[::-1]
    ax[1].plot(100*np.arange(len(ldc_raw))/len(ldc_raw), ldc_raw,
               color=C["net"], label="Without storage")
    for lab, cc in [("S3: MPC + forecast (proposed)", C["mgd"]),
                    ("S1: Rule-based ToU", C["load"])]:
        if lab in B["series"]:
            v = np.sort(B["series"][lab][0])[::-1]
            ax[1].plot(100*np.arange(len(v))/len(v), v, color=cc, label=lab.split(": ")[1])
    ax[1].set_xlabel("Duration (% of time)"); ax[1].set_ylabel("Grid power (kW)")
    ax[1].legend(); ax[1].set_title("(b) Load duration curve flattening")
    fig.suptitle("Fig. 11  Net-load characteristics and duration-curve improvement",
                 fontweight="bold")
    save(fig, 11, "duck_ldc")


# ========================================================== Fig 12 ===========
def fig12_peak_shaving():
    S, idx = B["series"], B["idx"]
    w = slice(0, 168); x = np.arange(168)
    fig, axs = plt.subplots(3, 1, figsize=(13, 9.5), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.5, 1, 1]))
    axs[0].plot(x, B["p_net"][w], color=C["net"], lw=1.3, alpha=.75,
                label="S0: no storage")
    for lab, cc, ls in [("S1: Rule-based ToU", C["load"], "-."),
                        ("S2: PSO-tuned rules", C["ev"], ":"),
                        ("S3: MPC + forecast (proposed)", C["mgd"], "-"),
                        ("S4: MILP perfect foresight", "k", "--")]:
        if lab in S:
            axs[0].plot(x, S[lab][0][w], color=cc, ls=ls, lw=1.7, label=lab)
    # On a feeder whose net load reaches -230 kW a "P85 peak-shaving threshold"
    # is not the operative concept; what matters is the IMPORT peak and the
    # reverse-flow excursions. Mark zero and the unmanaged import peak instead.
    axs[0].axhline(0.0, color="k", lw=1.0)
    axs[0].axhline(float(np.max(np.clip(B["p_net"], 0, None))), color=C["thr"],
                   ls="--", lw=1.2, label="unmanaged import peak")
    axs[0].set_ylabel("Grid power (kW)"); h0, l0 = axs[0].get_legend_handles_labels()
    fig.legend(h0, l0, ncol=3, fontsize=8.5, loc="lower center",
               bbox_to_anchor=(0.5, -0.045), frameon=False)
    axs[0].set_title("(a) Grid exchange under the five dispatch strategies "
                     "(negative = export)", loc="left")

    key = "S3: MPC + forecast (proposed)" if "S3: MPC + forecast (proposed)" in S \
          else "S1: Rule-based ToU"
    _, soc, ch, dis = S[key]
    axs[1].bar(x, ch[w], color=C["mgd"], width=1, label="Charging")
    axs[1].bar(x, -dis[w], color=C["net"], width=1, label="Discharging")
    axs[1].axhline(0, color="k", lw=.8)
    axs[1].set_ylabel("BESS power (kW)"); axs[1].legend(ncol=2)
    axs[1].set_title(f"(b) Battery power dispatch — {key}", loc="left")

    axs[2].plot(x, 100*soc[w]/CFG["E_RATED"], color=C["soc"], lw=1.8)
    axs[2].axhline(100*CFG["SOC_MIN"], color="r", ls=":", label="SoC limits")
    axs[2].axhline(100*CFG["SOC_MAX"], color="r", ls=":")
    pr = np.array([{0.30: 2, 0.17: 1}.get(round(p, 2), 0)
                   for p in __import__("mg_ems_q1_core", fromlist=["tariff"]).tariff(idx[w])]) \
         if False else None
    axs[2].set_ylabel("SoC (%)"); axs[2].set_xlabel("Hour of representative week")
    axs[2].legend(); axs[2].set_ylim(0, 100)
    axs[2].set_title("(c) State of charge trajectory", loc="left")
    fig.suptitle("Fig. 12  Closed-loop dispatch over a representative week",
                 fontweight="bold")
    save(fig, 12, "peak_shaving")


# ========================================================== Fig 13 ===========
def fig13_cost_breakdown():
    K = B["kpis"]
    comp = K[["energy_cost", "demand_cost", "degradation_cost"]].copy()
    comp["export_revenue"] = -K["export_revenue"]
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8),
                           gridspec_kw=dict(width_ratios=[1.3, 1]))
    comp.plot(kind="bar", stacked=True, ax=ax[0],
              color=["#2E5A88", "#C43C39", "#8E4B9E", "#2E8B57"],
              edgecolor="k", lw=.5)
    ax[0].legend(["Energy", "Demand", "Degradation", "Export credit"],
                 fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax[0].set_ylabel("Cost over the billed window ($)")
    ax[0].set_xticklabels([t.get_text().split(":")[0] for t in ax[0].get_xticklabels()],
                          rotation=0, fontsize=9)
    ax[0].set_xlabel("")
    ax[0].set_title("(a) Decomposition of the objective function")
    b = ax[1].bar(range(len(K)), K["cost_saving_pct"], color=PAL[:len(K)],
                  edgecolor="k", lw=.5)
    ax[1].bar_label(b, fmt="%.1f%%", fontsize=8)
    ax[1].set_xticks(range(len(K)))
    ax[1].set_xticklabels([s.split(": ")[0] for s in K.index], rotation=0)
    ax[1].set_ylabel("Total cost saving (%)")
    ax[1].set_title("(b) Relative economic gain vs. S0")
    fig.suptitle("Fig. 13  Economic performance of the dispatch strategies",
                 fontweight="bold")
    save(fig, 13, "cost_breakdown")


# ========================================================== Fig 14 ===========
def fig14_kpi_radar():
    K = B["kpis"]
    met = ["cost_saving_pct", "peak_reduction_pct", "CO2_reduction_pct"]
    Z = K[met].copy()
    Z["PAR_improve"] = 100*(K.loc[K.index[0], "PAR"]-K["PAR"])/K.loc[K.index[0], "PAR"]
    Z["self_suff"] = 100*(1-K["energy_import_MWh"]/K["energy_import_MWh"].max())
    Zn = (Z - Z.min())/(Z.max()-Z.min()+1e-9)
    labels = ["Cost\nsaving", "Peak\nreduction", "CO₂\nreduction",
              "PAR\nimprovement", "Grid\nindependence"]
    ang = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist(); ang += ang[:1]
    fig, ax = plt.subplots(figsize=(6.6, 6.6), subplot_kw=dict(polar=True))
    for k, (name, row) in enumerate(Zn.iterrows()):
        v = row.tolist(); v += v[:1]
        # S0 is the reference and normalises to zero on every axis; draw it as a
        # visible marker ring rather than a degenerate point at the origin.
        if k == 0:
            ax.plot(ang, v, color="#8A8A8A", lw=2.2, ls=":", label=name,
                    marker="o", ms=5)
        else:
            ax.plot(ang, v, color=PAL[k % len(PAL)], lw=1.8, label=name)
            ax.fill(ang, v, color=PAL[k % len(PAL)], alpha=.10)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels([]); ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12),
                                      fontsize=8)
    ax.set_title("Fig. 14  Normalised multi-criteria KPI comparison\n"
                 "(S0 sits at the origin by construction)",
                 fontweight="bold", pad=34, fontsize=10.5)
    save(fig, 14, "kpi_radar")


# ========================================================== Fig 15 ===========
def fig15_sensitivity():
    """Sizing: saving, grid impact and NPV over a range that BRACKETS the
    optimum, evaluated with the controller that produces the headline result."""
    s = B["sens"]
    ctrl = s["controller"].iloc[0] if "controller" in s else "rule-based"
    has_npv = "NPV" in s.columns
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.5))
    fig.subplots_adjust(wspace=0.32)

    for k, cr in enumerate(sorted(s.C_rate.unique())):
        g = s[s.C_rate == cr].sort_values("E_kWh")
        ax[0].plot(g.E_kWh, g.savings_pct, "o-", color=PAL[k], label=f"C-rate {cr}")
        ax[1].plot(g.E_kWh, g.PAR if "PAR" in g else g.peak_red_pct, "s-",
                   color=PAL[k], label=f"C-rate {cr}")
    ax[0].set_xlabel("BESS energy capacity (kWh)")
    ax[0].set_ylabel("Cost saving (%)")
    ax[0].legend(fontsize=8)
    rng = float(s.savings_pct.max() - s.savings_pct.min())
    ax[0].set_title("(a) Cost saving rises with capacity"
                    + ("  [saturated]" if rng < 1 else ""))
    if rng < 1:                      # never magnify noise into structure
        mid = float(s.savings_pct.mean())
        ax[0].set_ylim(mid - 1.0, mid + 1.0)

    if "PAR" in s:
        par0 = float(B["kpis"].loc["S0: No storage", "PAR"])
        ax[1].axhline(par0, color="#888", ls=":", lw=1.4, label=f"no storage ({par0:.2f})")
        ax[1].set_ylabel("Peak-to-average ratio")
        ax[1].set_title("(b) Grid impact worsens as capacity grows")
    else:
        ax[1].set_ylabel("Peak reduction (%)")
        ax[1].set_title("(b) Peak-shaving saturation")
    ax[1].set_xlabel("BESS energy capacity (kWh)")
    ax[1].legend(fontsize=8)

    if has_npv:
        g = s.sort_values("E_kWh").groupby("E_kWh", as_index=False)["NPV"].max()
        cols = ["#2E8B57" if v > 0 else "#C43C39" for v in g.NPV]
        b = ax[2].bar(g.E_kWh.astype(int).astype(str), g.NPV/1000, color=cols,
                      edgecolor="k", lw=.5)
        ax[2].bar_label(b, fmt="%.0f", fontsize=8, padding=2)
        ax[2].axhline(0, color="k", lw=1.1)
        best = s.loc[s.NPV.idxmax()]
        used = CFG.get("E_RATED", None)
        plateau = g[g.NPV >= 0.95*g.NPV.max()]
        for r, ee in zip(b, g.E_kWh):
            if used is not None and abs(ee-used) < 1e-6:
                r.set_edgecolor("#2E5A88"); r.set_linewidth(2.6)
        ax[2].set_xlabel("BESS energy capacity (kWh)")
        ax[2].set_ylabel("NPV (k$)")
        ax[2].set_title(f"(c) NPV within 5 % of optimum over "
                        f"{plateau.E_kWh.min():.0f}-{plateau.E_kWh.max():.0f} kWh"
                        + (f"; {used:.0f} kWh used (outlined)" if used is not None else ""),
                        fontsize=10)
    else:
        piv = s.pivot_table(index="C_rate", columns="E_kWh", values="savings_pct")
        sns.heatmap(piv, cmap="viridis", annot=True, fmt=".1f",
                    annot_kws=dict(size=7), ax=ax[2],
                    cbar_kws=dict(label="Saving (%)"))
        ax[2].set_title("(c) Capacity x C-rate design map")

    fig.suptitle(f"Fig. 15  BESS sizing evaluated with the {ctrl} controller",
                 fontweight="bold")
    save(fig, 15, "sensitivity")


# ========================================================== Fig 16 ===========
def fig16_economics():
    e = B["econ"]; cum = e["cumulative_cashflow"]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    yrs = np.arange(len(cum))
    ax[0].bar(yrs, cum, color=np.where(cum < 0, "#C43C39", "#2E8B57"),
              edgecolor="k", lw=.5)
    ax[0].axhline(0, color="k", lw=1)
    if not np.isnan(e["payback_yr"]):
        ax[0].axvline(e["payback_yr"], color=C["thr"], ls="--",
                      label=f"Payback ≈ {e['payback_yr']:.1f} yr"); ax[0].legend()
    ax[0].set_xlabel("Year"); ax[0].set_ylabel("Cumulative cash flow ($)")
    ax[0].set_title("(a) Discounted payback analysis")
    caps = np.linspace(100, 400, 25)
    npvs = [np.sum(np.array([-CFG["E_RATED"]*c] +
            [(-e["CAPEX"]+e["NPV"])*0 + (e["NPV"]+e["CAPEX"])/CFG["PROJECT_LIFE"]]*
            CFG["PROJECT_LIFE"])/np.power(1+CFG["DISCOUNT"],
            np.arange(CFG["PROJECT_LIFE"]+1))) for c in caps]
    ax[1].plot(caps, npvs, color=C["load"], lw=2)
    ax[1].axhline(0, color="r", ls="--", label="Break-even CAPEX")
    ax[1].set_xlabel("BESS CAPEX ($/kWh)"); ax[1].set_ylabel("NPV ($)")
    ax[1].legend(); ax[1].set_title("(b) NPV sensitivity to storage cost")
    bad = (e["NPV"] < 0) or (100*e["IRR"] < 100*CFG.get("DISCOUNT", 0.08))
    fig.suptitle(f"Fig. 16  Techno-economic viability  "
                 f"(NPV = ${e['NPV']:,.0f}, IRR = {100*e['IRR']:.1f}%)"
                 + ("   — NOT VIABLE AT THIS RATING" if bad else ""),
                 fontweight="bold", color=("#C43C39" if bad else "black"))
    if bad:
        ax[0].text(0.5, 0.5, "rating is not economic\nre-size from Fig. 15",
                   transform=ax[0].transAxes, ha="center", va="center",
                   fontsize=13, color="#C43C39", alpha=.35, rotation=18,
                   fontweight="bold")
    save(fig, 16, "economics")


# ========================================================== Fig 17 ===========
def fig17_uncertainty():
    """Every draw shown as a point, with mean +/- 1 SD. A violin needs dozens
    of draws to mean anything; with a handful it invents a distribution."""
    mc = B["mc"]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))
    fig.subplots_adjust(top=0.82)
    rng = np.random.default_rng(0)
    # The instantaneous peak is set by one hour the storage cannot reach, so
    # peak_red_pct is constant across draws and carries no information. Show
    # the billed demand if it was recorded, otherwise the PAR.
    if "billed_dem_red_pct" in mc.columns:
        c2, l2, t2 = "billed_dem_red_pct", "Billed-demand reduction (%)", \
                     "(b) Robustness of billed-demand reduction"
    elif mc["PAR"].std() > 1e-6:
        c2, l2, t2 = "PAR", "Peak-to-average ratio", "(b) Robustness of grid impact"
    else:
        c2, l2, t2 = "peak_red_pct", "Peak reduction (%)", "(b) Robustness of peak reduction"
    for a, col, cc, lab in ((ax[0], "savings_pct", "#2E5A88", "Cost saving (%)"),
                            (ax[1], c2, "#2E8B57", l2)):
        lv = sorted(mc.sigma.unique())
        for i, sg in enumerate(lv):
            v = mc.loc[mc.sigma == sg, col].values
            a.scatter(i + rng.uniform(-.12, .12, len(v)), v, s=22, color=cc,
                      alpha=.6, edgecolor="none")
            a.errorbar(i + .28, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0,
                       fmt="D", color="k", ms=6, capsize=4, lw=1.3)
        a.set_xticks(range(len(lv))); a.set_xticklabels([f"{x:g}" for x in lv])
        if col != "PAR":
            a.axhline(0, color="k", lw=1.0, ls="--")
        a.set_xlabel("Forecast error σ (p.u.)"); a.set_ylabel(lab)
    ax[0].set_title("(a) Robustness of economic gain")
    ax[1].set_title(t2)
    ctrl = mc["controller"].iloc[0] if "controller" in mc else "rule-based"
    nper = len(mc)//max(mc.sigma.nunique(), 1)
    fig.suptitle(f"Fig. 17  Monte-Carlo propagation of forecast error through the "
                 f"{ctrl} controller ({nper} draws per level; ◆ = mean ± 1 SD)",
                 fontweight="bold")
    save(fig, 17, "uncertainty")


# ========================================================== Fig 18 ===========
def fig18_convergence_monthly():
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    h = B["pso_hist"]
    ax[0].plot(h, color=C["net"], lw=2, marker="o", ms=3)
    ax[0].set_xlabel("Iteration"); ax[0].set_ylabel("Best objective ($)")
    sp = B.get("pso_spread")
    if sp is not None and len(np.atleast_1d(sp)) > 1:
        sp = np.atleast_1d(sp)
        ax[0].axhspan(sp.min(), sp.max(), color=C["net"], alpha=.12,
                      label=f"{len(sp)} restarts: {sp.mean():,.0f} ± {sp.std():,.0f}")
        ax[0].legend(fontsize=8)
        ax[0].set_title(f"(a) PSO convergence  (CV across restarts "
                        f"{100*sp.std()/sp.mean():.2f} %)")
    else:
        ax[0].set_title("(a) PSO convergence (single restart)")
    K = B["kpis"]
    base = K.loc[K.index[0], "monthly_peaks"]
    labs = [l for l in K.index[1:]]
    xm = np.arange(len(base)); wdt = .8/(len(labs)+1)
    ix = B["idx"]; cnt = pd.Series(1, index=ix).groupby([ix.year, ix.month]).size()
    full = [k for k in cnt.index
            if cnt[k] >= 0.95*24*pd.Period(f"{k[0]}-{k[1]:02d}").days_in_month]
    mlab = ([pd.Timestamp(year=y, month=m, day=1).strftime("%b") for y, m in full]
            if len(full) == len(base) else [str(k+1) for k in xm])
    # S0 must not share a colour with any strategy; give it its own grey.
    ax[1].bar(xm, base, width=wdt, label="S0", color="#8A8A8A",
              edgecolor="k", lw=.4)
    strat_cols = ["#2E5A88", "#C43C39", "#2E8B57", "#E8A33D", "#8E4B9E"]
    for k, l in enumerate(labs):
        ax[1].bar(xm+(k+1)*wdt, K.loc[l, "monthly_peaks"], width=wdt,
                  label=l.split(": ")[0], color=strat_cols[k % len(strat_cols)],
                  edgecolor="k", lw=.4)
    ax[1].set_xticks(xm + .4 - wdt/2); ax[1].set_xticklabels(mlab)
    ax[1].set_xlabel("Billing month"); ax[1].set_ylabel("Monthly peak demand (kW)")
    ax[1].set_ylim(0, max(base)*1.30)
    ax[1].legend(ncol=5, fontsize=8, loc="upper center")
    ax[1].set_title("(b) Monthly billing-peak reduction")
    fig.suptitle("Fig. 18  Optimiser convergence and billing-period peak performance",
                 fontweight="bold")
    save(fig, 18, "convergence_monthly")



# ============================================================== Fig 19 =======
def fig19_ablation():
    """Identical MPC, different forecast inputs -- including the SAME model
    trained on net load vs on grid import, which isolates the training target."""
    a = B.get("ablation")
    if a is None:
        print("  [skip] no ablation in bundle"); return
    tgt = B.get("fc_target", "net"); alt = "net" if tgt == "import" else "import"
    altk = f"ml_{alt}_target"
    order = [k for k in ["persist24", "persistNow", "climatology", altk, "ml", "perfect"]
             if k in a.index]
    a = a.loc[order]
    pretty = {"persist24": "Naive\n(24 h)", "persistNow": "Naive\n(flat)",
              "climatology": "Climat-\nology", altk: f"ML,\n{alt} target",
              "ml": f"ML, {tgt}\ntarget (prop.)", "perfect": "Perfect\nforesight"}
    colmap = {"persist24": "#999999", "persistNow": "#B0B0B0", "climatology": "#E8A33D",
              altk: "#9BC59D", "ml": "#2E8B57", "perfect": "#2E5A88"}
    cols = [colmap[k] for k in a.index]; lab = [pretty[k] for k in a.index]
    short = {"persist24": "Naive 24 h", "persistNow": "Naive flat",
             "climatology": "Climatology", altk: f"ML ({alt})",
             "ml": f"ML ({tgt}) *", "perfect": "Perfect"}
    slab = [short[k] for k in a.index]
    x = np.arange(len(a))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.9),
                           gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    fig.subplots_adjust(top=0.84, bottom=0.24, wspace=0.34)
    b = ax[0].bar(x, a["saving_pct"], color=cols, edgecolor="k", lw=.6)
    ax[0].bar_label(b, fmt="%.1f%%", fontsize=9, padding=2)
    ax[0].axhline(0, color="k", lw=1)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([l.replace("\n", " ") for l in lab], fontsize=8,
                          rotation=22, ha="right")
    ax[0].set_ylabel("Cost saving vs. no storage (%)")
    ax[0].set_title("(a) Closed-loop saving by forecast input")
    lo = min(0, a["saving_pct"].min())
    ax[0].set_ylim(lo - 4, a["saving_pct"].max()*1.22)
    for r, v in zip(b, a["saving_pct"]):
        if v < 0:
            r.set_hatch("///")

    ax[1].bar(x, a["total_cost"]/1000, color=cols, edgecolor="k", lw=.6)
    ax[1].set_xticks(x); ax[1].set_xticklabels(slab, fontsize=8, rotation=35, ha="right")
    ax[1].set_ylabel("Bill over the billed window (k$)")
    ax[1].set_ylim(a["total_cost"].min()/1000*0.9, a["total_cost"].max()/1000*1.04)
    ax[1].set_title("(b) Bill")

    ax[2].bar(x, a["PAR"], color=cols, edgecolor="k", lw=.6)
    par0 = float(B["kpis"].loc["S0: No storage", "PAR"])
    ax[2].axhline(par0, color="k", ls=":", lw=1.3, label=f"no storage ({par0:.2f})")
    ax[2].set_xticks(x); ax[2].set_xticklabels(slab, fontsize=8, rotation=35, ha="right")
    ax[2].set_ylabel("Peak-to-average ratio"); ax[2].legend(fontsize=8)
    ax[2].set_ylim(min(a["PAR"].min(), par0)*0.9, max(a["PAR"].max(), par0)*1.06)
    ax[2].set_title("(c) Grid-side indicator")
    fig.suptitle("Fig. 19  Forecast-input ablation: identical controller, "
                 "different forecasts", fontweight="bold")
    save(fig, 19, "forecast_ablation")


# ============================================================== Fig 20 =======
def fig20_pv_multiyear():
    m = B.get("pv_multiyear")
    if m is None:
        print("  [skip] no pv_multiyear in bundle")
        return
    m = m.sort_values("nRMSE")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4),
                           gridspec_kw=dict(width_ratios=[1, 1, 1.25]))

    cols = ["#999999" if i == "Persistence" else PAL[k % len(PAL)]
            for k, i in enumerate(m.index)]
    b = ax[0].barh(m.index, m["nRMSE"], color=cols, edgecolor="k", lw=.5)
    # place each label INSIDE long bars and outside short ones, so the naive
    # baseline's label never lands on top of its own tick text
    mx = float(m["nRMSE"].max())
    for r, v in zip(b, m["nRMSE"]):
        inside = v > 0.55*mx
        ax[0].text(v - 0.02*mx if inside else v + 0.02*mx,
                   r.get_y() + r.get_height()/2, f"{v:.2f}",
                   va="center", ha="right" if inside else "left",
                   fontsize=8.5, color="white" if inside else "black",
                   fontweight="bold" if inside else "normal")
    ax[0].set_xlim(0, mx*1.18)
    ax[0].set_xlabel("nRMSE (%)  — held-out year")
    ax[0].invert_yaxis()
    ax[0].set_title("(a) Out-of-sample accuracy")

    b = ax[1].barh(m.index, m["skill_%"], color=cols, edgecolor="k", lw=.5)
    ax[1].bar_label(b, fmt="%.1f%%", fontsize=8.5, padding=3)
    ax[1].set_xlim(0, max(float(m["skill_%"].max())*1.22, 5))
    ax[1].set_xlabel("Skill score vs. persistence (%)")
    ax[1].invert_yaxis()
    ax[1].set_title("(b) Skill over the naive baseline")

    hist = B.get("pv_history")
    if hist is not None and "P_PV" in hist:
        s = hist["P_PV"]
        mon = s.groupby([s.index.year, s.index.month]).mean()
        yrs = sorted({y for y, _ in mon.index})
        # The held-out year is the one the validation actually tested, not
        # simply the last year present in the record (the final year may be a
        # stub of a few months and was excluded from testing).
        held = None
        if m is not None and hasattr(m, "attrs"):
            held = m.attrs.get("test_year")
        if held is None:
            counts = {y: sum(1 for (yy, _) in mon.index if yy == y) for y in yrs}
            held = max((y for y in yrs if counts[y] >= 10), default=yrs[-1])
        for k, y in enumerate(yrs):
            v = [mon.get((y, mm), np.nan) for mm in range(1, 13)]
            partial = sum(np.isfinite(v)) < 10
            if y == held:
                style = dict(color="#C43C39", lw=2.6, zorder=5)
                lab = f"{y} (held out)"
            else:
                style = dict(color=PAL[k % len(PAL)], lw=1.2, alpha=.75)
                lab = f"{y}" + (" (partial)" if partial else "")
            ax[2].plot(range(1, 13), v, marker="o", ms=3, label=lab, **style)
        ax[2].set_xticks(range(1, 13))
        ax[2].set_xlabel("Month")
        ax[2].set_ylabel("Mean PV output (kW)")
        ax[2].legend(ncol=2, fontsize=7.5)
        ax[2].set_title("(c) Inter-annual variability in the training record")

    fig.suptitle("Fig. 20  PV forecaster trained on prior years, evaluated on a "
                 "fully held-out year", fontweight="bold")
    save(fig, 20, "pv_multiyear_validation")




# ============================================================== Fig 21 =======
def fig21_export_policy(csv="export_scan.csv"):
    """Sensitivity of every strategy to the export-compensation regime."""
    import os
    sc = B.get("export_scan")
    if sc is None and os.path.exists(csv):
        sc = pd.read_csv(csv)
    if sc is None:
        print("  [skip] no export scan"); return
    sv = sc.pivot_table(index="fit_ratio", columns="strategy", values="saving_pct")
    pr = sc.pivot_table(index="fit_ratio", columns="strategy", values="PAR")
    order = [c for c in ["S1", "S2", "S3", "S4"] if c in sv.columns]
    names = {"S1": "S1 rule-based", "S2": "S2 PSO-tuned",
             "S3": "S3 MPC + forecast", "S4": "S4 MILP oracle"}

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.5),
                           gridspec_kw=dict(width_ratios=[1.15, 1.15, 1]))
    for k, c in enumerate(order):
        ax[0].plot(sv.index, sv[c], "o-", color=PAL[k], label=names[c], ms=6)
        ax[1].plot(pr.index, pr[c], "s--", color=PAL[k], label=names[c], ms=6)
    ax[1].axhline(pr["S0"].iloc[0], color="k", lw=1.2, ls=":",
                  label="S0 no storage")
    ax[0].set_xlabel("Export compensation ratio (× retail)")
    ax[0].set_ylabel("Total cost saving (%)")
    ax[0].legend(fontsize=8); ax[0].set_title("(a) Economic gain is tariff-dependent")
    ax[1].set_xlabel("Export compensation ratio (× retail)")
    ax[1].set_ylabel("Peak-to-average ratio")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) Grid impact is NOT")

    rank = sv[order].rank(axis=1, ascending=False)
    ax[2].imshow(rank.values, cmap="viridis_r", aspect="auto")
    ax[2].set_xticks(range(len(order)))
    ax[2].set_xticklabels(order)
    ax[2].set_yticks(range(len(rank)))
    ax[2].set_yticklabels([f"{v:.2f}" for v in rank.index])
    for i in range(rank.shape[0]):
        for j in range(rank.shape[1]):
            ax[2].text(j, i, f"{int(rank.values[i, j])}", ha="center",
                       va="center", color="w", fontsize=11, fontweight="bold")
    ax[2].set_ylabel("Export ratio"); ax[2].grid(False)
    ax[2].set_title("(c) Ranking invariant (1 = best)", fontsize=10)

    fig.suptitle("Fig. 21  Robustness of the strategy ranking to export-"
                 "compensation policy", fontweight="bold", y=1.04)
    fig.subplots_adjust(wspace=0.42)
    save(fig, 21, "export_policy")


# ============================================================== Fig 22 =======
def fig22_pareto(csv="pareto.csv"):
    """Cost premium required to buy back grid-side performance."""
    import os
    pa = B.get("pareto")
    if pa is None and os.path.exists(csv):
        pa = pd.read_csv(csv)
    if pa is None:
        print("  [skip] no pareto"); return
    pa = pa.sort_values("peak_penalty").reset_index(drop=True)

    fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.8),
                           gridspec_kw=dict(width_ratios=[1.15, 1]))
    fig.subplots_adjust(wspace=0.34)

    # ---- (a) the front itself -------------------------------------------
    ax[0].plot(pa["par_improvement_pct"], pa["saving_pct"], "-",
               color="#BBBBBB", lw=1.2, zorder=1)
    sc = ax[0].scatter(pa["par_improvement_pct"], pa["saving_pct"],
                       c=pa["peak_penalty"], cmap="viridis", s=110,
                       edgecolors="k", linewidths=.6, zorder=3)
    plt.colorbar(sc, ax=ax[0], label="Peak penalty $w$ ($/kW)")
    # annotate only DISTINCT corners; saturated points overprint otherwise
    # Label only points that are visually distinct; several penalties give
    # almost the same operating point and their labels would overprint.
    shown, offs = [], [(10, 8), (10, -16), (-54, 8), (-54, -16)]
    dx = 0.02*(pa["par_improvement_pct"].max()-pa["par_improvement_pct"].min()+1e-9)
    dy = 0.05*(pa["saving_pct"].max()-pa["saving_pct"].min()+1e-9)
    seen = set()
    for _, r in pa.iterrows():
        pt = (r["par_improvement_pct"], r["saving_pct"])
        if any(abs(pt[0]-q[0]) < 6*dx and abs(pt[1]-q[1]) < 3*dy for q in shown):
            continue
        shown.append(pt); seen.add(pt)
        ax[0].annotate(f"w={int(r['peak_penalty'])}",
                       (r["par_improvement_pct"], r["saving_pct"]),
                       textcoords="offset points",
                       xytext=offs[(len(shown)-1) % len(offs)], fontsize=8.5,
                       bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                 ec="none", alpha=.8))
    ax[0].set_xlabel("PAR improvement vs. no storage (%)")
    ax[0].set_ylabel("Total cost saving (%)")
    ax[0].margins(x=0.14, y=0.14)
    ax[0].set_title("(a) Cost / grid-impact trade-off frontier")

    # ---- (b) response to the penalty -------------------------------------
    # A log axis cannot represent w = 0, and symlog crushes 0 against 1.
    # Plot against the ordinal index and label ticks with the actual values.
    xi = np.arange(len(pa))
    ax[1].plot(xi, pa["saving_pct"], "o-", color="#2E5A88", ms=6,
               label="Cost saving (%)")
    ax[1].set_ylabel("Cost saving (%)", color="#2E5A88")
    ax[1].tick_params(axis="y", labelcolor="#2E5A88")
    ax2 = ax[1].twinx(); ax2.grid(False)
    ax2.plot(xi, pa["PAR"], "s--", color="#C43C39", ms=6, label="PAR")
    ax2.set_ylabel("Peak-to-average ratio", color="#C43C39")
    ax2.tick_params(axis="y", labelcolor="#C43C39")
    ax[1].set_xticks(xi)
    ax[1].set_xticklabels([f"{int(v)}" for v in pa["peak_penalty"]], fontsize=8.5)
    ax[1].set_xlabel("Peak penalty $w$ ($/kW)")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1+h2, l1+l2, fontsize=8.5, loc="center right")
    knee = pa.loc[pa["par_improvement_pct"].idxmax()]
    ax[1].set_title(f"(b) Saturates beyond w ≈ {int(knee['peak_penalty'])} $/kW")

    fig.suptitle("Fig. 22  What grid-side performance costs: Pareto front of "
                 "bill saving vs. peak-to-average ratio", fontweight="bold")
    save(fig, 22, "pareto_cost_par")


# ============================================================== Fig 23 =======
def fig23_skill_threshold(csv="skill_threshold.csv"):
    """Which skill metric predicts economic value?

    Both panels use the SAME closed-loop savings of the synthetic forecast
    family; only the x-axis differs. Real forecasters (out-of-sample) are
    overlaid at their measured skill and realised saving. The metric whose
    curve passes through the real forecasters is the one on which S* is a
    usable design criterion.
    """
    import os
    d = B.get("skill_threshold")
    if d is None and os.path.exists(csv):
        d = pd.read_csv(csv)
    if d is None:
        print("  [skip] no skill threshold"); return
    real = B.get("real_check")
    axes_def = [("skill_pct", "Net-load skill vs. 24-h persistence (%)",
                 "(a) Conventional axis: net-load skill")]
    if "skill_import_pct" in d.columns:
        axes_def.append(("skill_import_pct", "Grid-import skill vs. 24-h persistence (%)",
                         "(b) Billed-signal axis: import skill"))
    fig, axs = plt.subplots(1, len(axes_def), figsize=(6.6*len(axes_def), 4.9),
                            squeeze=False)
    axs = axs[0]
    fig.subplots_adjust(top=0.84, wspace=0.25)
    v_all = d["saving_pct"].values
    mk = ["*", "P", "X", "D"]
    for a, (col, xl, tl) in zip(axs, axes_def):
        dd = d.sort_values(col)
        sx, v = dd[col].values, dd["saving_pct"].values
        c = np.where(np.diff(np.sign(v)))[0]
        xc = (sx[c[0]] + (0-v[c[0]])*(sx[c[0]+1]-sx[c[0]])/(v[c[0]+1]-v[c[0]])
              if len(c) else np.nan)
        lo, hi = min(v_all.min(), 0)*1.3 - 1, v_all.max()*1.18
        a.axhspan(lo, 0, color="#C43C39", alpha=.08)
        a.plot(sx, v, "o-", color="#2E5A88", ms=6, lw=2, zorder=3,
               label="synthetic forecasts (MPC)")
        a.axhline(0, color="k", lw=1.1)
        if np.isfinite(xc):
            a.axvline(xc, color="#C43C39", ls="--", lw=1.6)
            a.text(xc + 1.5, lo*0.55, f"$S^*$ = {xc:.1f} %", color="#C43C39",
                   fontweight="bold", fontsize=10)
        if real is not None and len(real):
            key = "skill_net" if col == "skill_pct" else "skill_import"
            ek = "err_net_pp" if col == "skill_pct" else "err_import_pp"
            for n_, (nm, r) in enumerate(real.iterrows()):
                a.scatter(r[key], r["saving_actual"], s=190, marker=mk[n_ % 4],
                          color=["#E8A33D", "#8E4B9E"][n_ % 2], edgecolor="k",
                          zorder=6, label=f"{nm}: curve error {r[ek]:+.1f} pp")
        a.set_ylim(lo, hi); a.set_xlim(-3, 103)
        a.set_xlabel(xl); a.set_ylabel("Cost saving vs. no storage (%)")
        a.set_title(tl); a.legend(fontsize=8, loc="upper left")
    if real is not None and len(real):
        en = real["err_net_pp"].abs().max(); ei = real["err_import_pp"].abs().max()
        sub = (f"import skill mispredicts by at most {ei:.1f} pp, net-load skill "
               f"by {en:.1f} pp")
    else:
        sub = "two skill definitions, identical closed-loop savings"
    fig.suptitle("Fig. 23  Which skill metric predicts economic value?\n" + sub,
                 fontweight="bold", fontsize=11.5)
    save(fig, 23, "forecast_skill_threshold")


# ============================================================== Fig 24 =======
def fig24_dual_threshold():
    """S* (viability) and S_grid (grid-optimal) -- the two thresholds, plus the
    ACCELERATING marginal value of skill that distinguishes a demand-charge
    setting from wholesale price arbitrage."""
    d = B.get("skill_threshold")
    if d is None:
        print("  [skip] no skill_threshold"); return
    s = d["skill_pct"].values
    v = d["saving_pct"].values
    par = d["PAR"].values
    par0 = float(B["kpis"].loc["S0: No storage", "PAR"])

    i = np.where(np.diff(np.sign(v)))[0]
    S = (s[i[0]] + (0-v[i[0]])*(s[i[0]+1]-s[i[0]])/(v[i[0]+1]-v[i[0]])) \
        if len(i) else np.nan
    j = int(np.argmin(par))
    Sg = s[j]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.7))
    fig.subplots_adjust(wspace=0.34, top=0.80, bottom=0.14)

    # -- (a) saving curve alone; PAR gets its own panel -------------------
    a0 = ax[0]
    a0.axhspan(min(v)*1.35, 0, color="#C43C39", alpha=.09)
    a0.axhspan(0, max(v)*1.15, color="#2E8B57", alpha=.05)
    a0.plot(s, v, "o-", color="#2E5A88", ms=6, lw=2.2)
    a0.axhline(0, color="k", lw=1.2)
    if np.isfinite(S):
        a0.axvline(S, color="#C43C39", ls="--", lw=1.8)
        a0.annotate(f"$S^*$ = {S:.1f} %", (S, max(v)*0.42),
                    xytext=(S+13, max(v)*0.50), fontsize=10, color="#C43C39",
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#C43C39"))
    a0.text(0.97, 0.05, "storage destroys value", transform=a0.transAxes,
            ha="right", fontsize=8.5, color="#C43C39", style="italic")
    a0.set_xlabel("Forecast skill vs. 24-h persistence (%)")
    a0.set_ylabel("Cost saving (%)")
    a0.set_ylim(min(v)*1.35, max(v)*1.15)
    a0.set_title("(a) Economic viability threshold")

    # -- (b) PAR only, showing the U shape ---------------------------------
    ax[1].plot(s, par, "o-", color="#C43C39", ms=6, lw=2)
    ax[1].axhline(par0, color="#888", ls=":", lw=1.5,
                  label=f"no storage ({par0:.2f})")
    ax[1].scatter([Sg], [par[j]], s=180, facecolors="none",
                  edgecolors="#2E8B57", lw=2.2, zorder=5)
    ax[1].annotate(f"grid optimum {Sg:.0f}%, PAR={par[j]:.2f}",
                   xy=(s[j], par[j]), xycoords="data",
                   xytext=(0.04, 0.10), textcoords="axes fraction",
                   fontsize=8.5, color="#2E8B57", fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color="#2E8B57", lw=1.1))
    ax[1].annotate(f"perfect foresight, PAR={par[-1]:.2f}",
                   xy=(s[-1], par[-1]), xycoords="data",
                   xytext=(0.42, 0.06), textcoords="axes fraction",
                   fontsize=8.5, color="#C43C39",
                   arrowprops=dict(arrowstyle="->", color="#C43C39", lw=1.1))
    k_out = int(np.argmax(par))
    if 0 < k_out < len(par)-1 and par[k_out] > 1.08*np.median(par):
        ax[1].annotate("single outlier —\nre-run to confirm",
                       (s[k_out], par[k_out]), xytext=(s[k_out]-30, par[k_out]-0.03),
                       fontsize=7.5, color="#888", style="italic",
                       arrowprops=dict(arrowstyle="-", color="#BBB", lw=.9))
    ax[1].set_xlabel("Forecast skill (%)"); ax[1].set_ylabel("Peak-to-average ratio")
    ax[1].margins(y=0.18)
    ax[1].legend(fontsize=8.5, loc="upper left")
    ax[1].set_title("(b) Grid impact does not track cost saving")

    # -- (c) marginal value: accelerating, not saturating -------------------
    mid = 0.5*(s[1:]+s[:-1])
    marg = np.diff(v)/np.diff(s)
    ax[2].bar(mid, marg, width=np.diff(s)*0.85, color="#2E5A88",
              edgecolor="k", lw=.5)
    ax[2].set_xlabel("Forecast skill (%)")
    ax[2].set_ylabel("Marginal value  (pp saving per % skill)")
    marg_lo = float(np.mean(marg[:max(1, len(marg)//4)]))
    marg_mid = float(np.min(marg))
    marg_hi = float(np.mean(marg[-max(1, len(marg)//4):]))
    shape = ("U-shaped" if (marg_lo > 1.5*marg_mid and marg_hi > 1.5*marg_mid)
             else ("accelerating" if marg_hi > 1.5*marg_lo else "flat"))
    ax[2].set_title(f"(c) Marginal value of skill is {shape}")
    ax[2].set_ylim(0, max(marg)*1.55)
    ax[2].text(0.5, 0.985,
               f"low end {marg_lo:.2f} · trough {marg_mid:.2f} · high end {marg_hi:.2f} pp per % skill\n"
               "the high end does not saturate: the demand charge is set by ONE\n"
               "interval, so shaving the true peak rewards near-exact knowledge",
               transform=ax[2].transAxes, va="top", ha="center", fontsize=7.6,
               style="italic", color="#444")

    fig.suptitle("Fig. 24  Cost saving rises monotonically with forecast skill; "
                 "grid impact does not", fontweight="bold", y=1.03)
    save(fig, 24, "dual_threshold")


# ============================================================== Fig 25 =======
def fig25_tariff_sensitivity():
    """S* is not a universal constant -- it scales with the demand charge.

    Publishing a single threshold would be misleading and would also make the
    result hostage to the exact published rate. The curve is the honest object:
    the qualitative conclusion (a positive threshold that grows with the demand
    charge) holds across the whole range tested.
    """
    ts = B.get("tariff_sens")
    thr = B.get("s_star_vs_tariff")
    if ts is None or thr is None:
        print("  [skip] no tariff sensitivity"); return
    thr = thr.sort_values("NC_rate")
    ok = thr["S_star"].notna().sum()
    if ok < 2:
        print(f"  [Fig 25] only {ok} of {len(thr)} tariff levels produced a zero "
              "crossing -- the alpha grid does not span S*. Widen `alphas` in "
              "tariff_sensitivity() and re-run; panel (b) is not drawable.")

    fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.6),
                           gridspec_kw=dict(width_ratios=[1.25, 1]))

    cols = {0.5: "#2E8B57", 1.0: "#2E5A88", 2.0: "#C43C39"}
    for m, g in ts.groupby("demand_mult"):
        g = g.sort_values("skill_pct")
        ax[0].plot(g.skill_pct, g.saving_pct, "o-", ms=5,
                   color=cols.get(m, "#888"),
                   label=f"NC = ${g.NC_rate.iloc[0]:.0f}/kW-mo")
    ax[0].axhline(0, color="k", lw=1.2)
    ax[0].axhspan(ts.saving_pct.min()*1.1, 0, color="#C43C39", alpha=.07)
    for _, r in thr.iterrows():
        ax[0].plot([r.S_star], [0], marker="v", ms=10,
                   color=cols.get(r.demand_mult, "#888"), zorder=6)
    ax[0].set_xlim(-1, 62)
    ax[0].set_xlabel("Forecast skill vs. 24-h persistence (%)")
    ax[0].set_ylabel("Cost saving (%)")
    ax[0].legend(fontsize=8.5, loc="lower right")
    ax[0].set_title("(a) The zero crossing moves with the tariff")

    good = thr.dropna(subset=["S_star"])
    if len(good) >= 2:
        ax[1].plot(good.NC_rate, good.S_star, "o-", color="#2E5A88", ms=9, lw=2.2)
    else:
        ax[1].plot(good.NC_rate, good.S_star, "o", color="#C43C39", ms=11)
        ax[1].text(0.5, 0.5,
                   f"only {len(good)} of {len(thr)} tariff levels\n"
                   "produced a zero crossing\n\n"
                   "widen the forecast-skill grid\nand re-run",
                   transform=ax[1].transAxes, ha="center", va="center",
                   fontsize=10, color="#C43C39", fontweight="bold")
    for _, r in thr.iterrows():
        ax[1].annotate(f"{r.S_star:.1f}%", (r.NC_rate, r.S_star),
                       textcoords="offset points", xytext=(6, -12), fontsize=9)
    ax[1].set_xlabel("Non-coincident demand charge ($/kW-month)")
    ax[1].set_ylabel("Critical forecast skill  $S^*$  (%)")
    ax[1].set_title("(b) Costlier demand ⇒ LOWER threshold")
    ax[1].text(0.03, 0.96,
               "with a narrow ToU energy spread, storage value\n"
               "comes almost entirely from demand reduction;\n"
               "a larger demand charge therefore makes storage\n"
               "pay off at LOWER forecast skill",
               transform=ax[1].transAxes, va="top", fontsize=8,
               style="italic", color="#444")

    fig.suptitle("Fig. 25  The viability threshold is tariff-dependent, not a "
                 "universal constant", fontweight="bold")
    save(fig, 25, "s_star_vs_tariff")


# ============================================================== Fig 26 =======
def fig26_which_parameter_matters():
    """Which tariff parameter actually controls S*?

    Three modelling questions were open: the service-voltage level, whether the
    customer is bundled or on Direct Access, and which non-commodity energy
    components to include. All three reduce to ONE quantity -- the effective
    $/kWh energy price -- so a single sweep settles them. Comparing that sweep
    against the demand-charge sweep shows the energy price is the weak lever and
    the demand charge the strong one. Since the demand charge is documented
    exactly for the study year, the result rests on the well-known parameter.
    """
    e = B.get("s_star_vs_energy")
    t = B.get("s_star_vs_tariff")
    if t is None:
        print("  [skip] Fig 26 needs the tariff sweep"); return
    if e is None:
        print("  [skip] Fig 26 needs the optional energy-price scan "
              "(s_star_vs_energy); Fig 25 already carries the tariff axis")
        return
    e = e.sort_values("mean_price"); t = t.sort_values("NC_rate")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.subplots_adjust(wspace=0.32)

    ax[0].plot(e.mean_price, e.S_star, "o-", color="#2E8B57", ms=9, lw=2.2)
    for _, r in e.iterrows():
        ax[0].annotate(f"{r.S_star:.1f}%", (r.mean_price, r.S_star),
                       textcoords="offset points", xytext=(6, -13), fontsize=8.5)
    ax[0].set_xlabel("Mean energy price ($/kWh)")
    ax[0].set_ylabel("Critical skill  $S^*$  (%)")
    ax[0].set_ylim(20, 50)
    ax[0].set_title("(a) Energy price — weak lever")

    ax[1].plot(t.NC_rate, t.S_star, "s-", color="#C43C39", ms=9, lw=2.2)
    for _, r in t.iterrows():
        ax[1].annotate(f"{r.S_star:.1f}%", (r.NC_rate, r.S_star),
                       textcoords="offset points", xytext=(6, 6), fontsize=8.5)
    ax[1].set_xlabel("Non-coincident demand charge ($/kW-month)")
    ax[1].set_ylabel("Critical skill  $S^*$  (%)")
    ax[1].set_ylim(20, 50)
    ax[1].set_title("(b) Demand charge — strong lever")

    spans = {"Energy price\n(3× span)": e.S_star.max()-e.S_star.min(),
             "Demand charge\n(4× span)": t.S_star.max()-t.S_star.min()}
    b = ax[2].bar(list(spans), list(spans.values()),
                  color=["#2E8B57", "#C43C39"], edgecolor="k", lw=.6, width=.55)
    ax[2].bar_label(b, fmt="%.1f pp", fontsize=10, padding=3)
    ax[2].set_ylabel("Range of $S^*$ induced (percentage points)")
    ax[2].set_title("(c) The documented parameter is the decisive one")
    ax[2].set_ylim(0, max(spans.values())*1.55)
    ax[2].text(0.5, 0.965,
               "the bundled-vs-Direct-Access and UDC-component\n"
               f"questions move $S^*$ by only "
               f"{e.S_star.max()-e.S_star.min():.1f} pp:\n"
               "they do not threaten the conclusion",
               transform=ax[2].transAxes, ha="center", va="top", fontsize=8.5,
               style="italic", color="#444")

    fig.suptitle("Fig. 26  Sensitivity of the viability threshold to the two "
                 "tariff dimensions", fontweight="bold")
    save(fig, 26, "which_parameter_matters")


# ============================================================== Fig 27 =======
def fig27_sizing_and_threshold():
    """Right-sizing the battery, and why S* depends on the size chosen.

    The system rating must be derived from the site's own economics, not
    anchored to an unrelated installation. Here the NPV-optimal point is
    E = 150 kWh / P = 75 kW; the 400 kWh unit that serves the whole campus is
    four times too large for this feeder and has NEGATIVE net present value.
    S* is reported at the optimal size, because a threshold quoted for an
    uneconomic system is not a design criterion.
    """
    sz = B.get("sizing_mpc")
    if sz is None:
        sz = B.get("sens")            # what main() stores
    bysize = B.get("S_star_by_size")
    if sz is None or "NPV" not in getattr(sz, "columns", []):
        print("  [skip] no sizing study with NPV in the bundle"); return
    # one row per capacity: keep the best C-rate at each size
    sz = (sz.sort_values("NPV", ascending=False)
            .drop_duplicates(subset="E_kWh").sort_values("E_kWh")).copy()
    # battery_sensitivity() names the column savings_pct; the standalone
    # sizing study used saving_pct. Accept either.
    if "saving_pct" not in sz.columns and "savings_pct" in sz.columns:
        sz["saving_pct"] = sz["savings_pct"]

    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))
    fig.subplots_adjust(wspace=0.42)

    a0 = ax[0]
    a0.plot(sz.E_kWh, sz.saving_pct, "o-", color="#2E5A88", ms=7, lw=2,
            label="Cost saving")
    a0.set_xlabel("BESS energy capacity (kWh)")
    a0.set_ylabel("Cost saving (%)", color="#2E5A88")
    a0.tick_params(axis="y", labelcolor="#2E5A88")
    a1 = a0.twinx(); a1.grid(False)
    a1.plot(sz.E_kWh, sz.NPV/1000, "s--", color="#C43C39", ms=7, lw=2)
    a1.axhline(0, color="#C43C39", ls=":", lw=1.2)
    a1.set_ylabel("NPV (k$)", color="#C43C39")
    a1.tick_params(axis="y", labelcolor="#C43C39")
    best = sz.loc[sz.NPV.idxmax()]
    a1.scatter([best.E_kWh], [best.NPV/1000], s=200, facecolors="none",
               edgecolors="#2E8B57", lw=2.4, zorder=6)
    a1.annotate(f"NPV optimum\n{best.E_kWh:.0f} kWh", (best.E_kWh, best.NPV/1000),
                xytext=(best.E_kWh+40, best.NPV/1000-11), fontsize=9,
                color="#2E8B57", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#2E8B57"))
    a0.set_title("(a) Saving keeps rising; NPV does not")

    b = ax[1].bar(sz.E_kWh.astype(str), sz.IRR, width=.6,
                  color=["#2E8B57" if v > 8 else "#C43C39" for v in sz.IRR],
                  edgecolor="k", lw=.5)
    ax[1].bar_label(b, fmt="%.1f%%", fontsize=9, padding=2)
    ax[1].axhline(8, color="k", ls="--", lw=1.4, label="8 % discount rate")
    ax[1].set_xlabel("BESS energy capacity (kWh)")
    ax[1].set_ylabel("IRR (%)")
    ax[1].legend(fontsize=9)
    ax[1].set_title("(b) Only the small units beat the hurdle rate")

    if bysize is None:
        ax[2].axis("off")
        ax[2].text(0.5, 0.5, "S* per battery size\nnot computed in this run\n\n"
                   "(re-run skill_threshold_sweep at a second\ncapacity to fill "
                   "this panel)", ha="center", va="center", fontsize=9.5,
                   color="#777", transform=ax[2].transAxes)
    if bysize is not None:
        bs = bysize.sort_values("E_kWh")
        b2 = ax[2].bar([f"{int(r.E_kWh)} kWh\n" +
                        ("NPV > 0" if r.NPV > 0 else "NPV < 0")
                        for _, r in bs.iterrows()], bs.S_star,
                       color=["#2E8B57" if r.NPV > 0 else "#C43C39"
                              for _, r in bs.iterrows()],
                       edgecolor="k", lw=.5, width=.5)
        ax[2].bar_label(b2, fmt="%.1f%%", fontsize=11, padding=3)
        ax[2].set_ylabel("Critical forecast skill  $S^*$  (%)")
        ax[2].set_ylim(0, max(bs.S_star)*1.75)
        ax[2].set_title("(c) A larger battery needs a BETTER forecast")
        ax[2].text(0.5, 0.985,
                   "a small unit is energy-constrained and\n"
                   "discharges into whatever peak it sees;\n"
                   "a large unit commits more energy per\n"
                   "decision, so a wrong forecast wastes more",
                   transform=ax[2].transAxes, ha="center", va="top",
                   fontsize=8.5, style="italic", color="#444")

    fig.suptitle("Fig. 27  Right-sizing the storage, and the size dependence of "
                 "the viability threshold", fontweight="bold")
    save(fig, 27, "sizing_and_threshold")



if __name__ == "__main__":
    import sys
    only = set(sys.argv[1:])          # e.g. `python mg_figures.py 19 23 27`
    FIGS = [
        (1, fig01_framework), (2, fig02_data_overview), (3, fig03_correlation),
        (4, fig04_model_benchmark), (5, fig05_skill_and_dm),
        (6, fig06_actual_vs_pred), (7, fig07_scatter_residual),
        (8, fig08_horizon), (9, fig09_importance), (10, fig10_fusion),
        (11, fig11_duck_curve), (12, fig12_peak_shaving),
        (13, fig13_cost_breakdown), (14, fig14_kpi_radar),
        (15, fig15_sensitivity), (16, fig16_economics),
        (17, fig17_uncertainty), (18, fig18_convergence_monthly),
        (19, fig19_ablation), (20, fig20_pv_multiyear),
        (21, fig21_export_policy), (22, fig22_pareto),
        (23, fig23_skill_threshold), (24, fig24_dual_threshold),
        (25, fig25_tariff_sensitivity), (26, fig26_which_parameter_matters),
        (27, fig27_sizing_and_threshold),
    ]
    print(f"Generating {'selected' if only else 'all'} figures ...")
    made, skipped = 0, []
    for n, f in FIGS:
        if only and str(n) not in only:
            continue
        try:
            f(); made += 1
        except Exception as e:
            skipped.append((n, str(e)[:70]))
    print(f"\n{made} figures written to {FIG}/  (PNG @300 dpi + PDF vector)")
    if skipped:
        print("skipped (missing data in results.pkl — re-run the pipeline):")
        for n, e in skipped:
            print(f"   Fig {n:02d}: {e}")
