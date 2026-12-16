"""
mg_studies.py -- Sweep studies: ablation, S* threshold, tariff/export/size sensitivity.

Part of the microgrid EMS pipeline. Import through mg_run.py, which wires
the modules together and owns the shared CFG.
"""
from mg_config import *
from mg_data import *
from mg_forecast import *
from mg_ems import *


def _parallel_map(fn, jobs, n_jobs=None, desc=""):
    """Run independent sweep evaluations, reporting progress as they finish.

    Defaults to SERIAL. A joblib worker is a separate process whose stdout is
    not connected to the notebook cell, so parallel sweeps look like a hang: no
    output appears for tens of minutes even though the work is proceeding. In a
    notebook the honest default is one process with a live progress line; set
    CFG["N_JOBS"] > 1 only from a terminal.
    """
    import time as _t
    n_jobs = CFG.get("N_JOBS", 1) if n_jobs is None else n_jobs
    n = len(jobs)
    t0 = _t.time()

    if n_jobs and n_jobs != 1 and n > 1:
        try:
            from joblib import Parallel, delayed
            import os
            w = (os.cpu_count() or 1) if n_jobs in (-1, None) else int(n_jobs)
            print(f"  [parallel] {n} {desc or 'jobs'} on {w} workers "
                  f"(child output is suppressed; expect no prints until done)",
                  flush=True)
            out = Parallel(n_jobs=w, backend="loky")(delayed(fn)(j) for j in jobs)
            print(f"  [parallel] done in {_t.time()-t0:.0f} s", flush=True)
            return out
        except Exception as e:
            print(f"  [parallel] unavailable ({e}); running serially", flush=True)

    out = []
    for i, j in enumerate(jobs, 1):
        out.append(fn(j))
        el = _t.time() - t0
        eta = el/i*(n-i)
        print(f"  [{desc or 'sweep'}] {i}/{n} done | {el:5.0f}s elapsed | "
              f"~{eta:5.0f}s left", flush=True)
    return out


def _subsample(p_net, index, fc_mat=None, stride=None):
    """Optionally evaluate a sweep on every Nth hour.

    Sweeps answer comparative questions -- does S* move, does NPV peak here --
    and those answers are stable under sub-sampling, whereas the headline case
    must use every hour. Returns the full series when stride == 1.
    """
    st = int(CFG.get("SWEEP_STRIDE", 1) if stride is None else stride)
    if st <= 1:
        return p_net, index, fc_mat
    _warn_once("stride", f"  [sweep] [!] SWEEP_STRIDE={st} sub-samples the time "
               "axis. The SoC recursion assumes consecutive hours, so results "
               "are NOT comparable to the headline case. Use PRESET instead.")
    print(f"  [sweep] stride {st}: {len(p_net)} -> {len(p_net[::st])} steps")
    return (p_net[::st], index[::st],
            None if fc_mat is None else fc_mat[::st])


def forecast_ablation(p_net, index, fc_ml, horizon=None, extra=None):
    """DECISIVE TEST: does the ML forecast actually drive the MPC's advantage?

    A high Value-of-Forecasting number is meaningless if a naive forecast, or
    even a constant one, produces the same closed-loop result. Under a
    deterministic ToU schedule with a small battery, most of the optimiser's
    value can come from the PRICE CALENDAR and the CURRENT measurement rather
    than from any predictive skill. This ablation isolates that.

    Feeds five forecast qualities into the identical controller:
      perfect     -- future net load known exactly (upper bound)
      ml          -- the trained multi-horizon model
      persist24   -- y_hat(t+k) = y(t+k-24)             (naive seasonal)
      persistNow  -- y_hat(t+k) = y(t)                  (flat / no model)
      climatology -- y_hat(t+k) = mean by (dow, hour)   (no recent info at all)

    If `persist24` or `climatology` lands within a few percent of `ml`, the
    "forecast-informed" claim is NOT supported and must be dropped or the
    forecaster must be improved. Report this table in the paper either way --
    a negative ablation honestly reported is far stronger than an unexamined
    VoF number.
    """
    H = horizon or CFG["MPC_HORIZON"]
    T = len(p_net)
    s = pd.Series(p_net, index=index)

    def shift_mat(fn):
        cols = []
        for k in range(1, H):
            cols.append(fn(k))
        return np.column_stack(cols) if cols else np.zeros((T, 0))

    perfect = shift_mat(lambda k: np.roll(p_net, -k))
    persist24 = shift_mat(lambda k: pd.Series(p_net, index=index)
                          .shift(24).bfill().values if k < 24
                          else np.roll(p_net, -(k-24)))
    persist_now = shift_mat(lambda k: p_net.copy())
    clim_lut = s.groupby([index.dayofweek, index.hour]).mean()
    clim = pd.DataFrame({"d": index.dayofweek, "h": index.hour})              .join(clim_lut.rename("v"), on=["d", "h"])["v"].ffill().bfill().values
    climatology = shift_mat(lambda k: np.roll(clim, -k))

    variants = [("perfect", perfect), ("ml", fc_ml[:, :max(H-1, 0)]),
                ("persist24", persist24), ("persistNow", persist_now),
                ("climatology", climatology)]
    # additional REAL forecasters, e.g. the same model trained on net load
    # instead of grid import -- isolates the effect of the training target
    for nm, f in (extra or {}).items():
        variants.insert(2, (nm, np.asarray(f)[:, :max(H-1, 0)]))

    base = evaluate(p_net, index, label="S0")
    rows = []
    for name, fc in variants:
        if fc.shape[1] < H-1:
            fc = np.pad(fc, ((0, 0), (0, H-1-fc.shape[1])), mode="edge")
        pg, so, c, d = mpc_controller(p_net, fc, index, horizon=H)
        k = evaluate(pg, index, so, c, d, label=name)
        rows.append(dict(forecast=name, total_cost=k["total_cost"],
                         peak_kW=k["peak_kW"], PAR=k["PAR"],
                         saving_pct=100*(base["total_cost"]-k["total_cost"])
                                    / base["total_cost"]))
    out = pd.DataFrame(rows).set_index("forecast")
    ml, p24 = out.loc["ml", "saving_pct"], out.loc["persist24", "saving_pct"]
    out["gain_over_naive_pp"] = out["saving_pct"] - p24
    print(out.round(3).to_string())
    print(f"\n  >>> ML forecast beats 24-h persistence by {ml-p24:+.2f} "
          f"percentage points of total cost.")
    if abs(ml - p24) < 1.0:
        print("  >>> [!] The ML forecast adds <1 pp over a naive one. The "
              "'forecast-informed' framing is NOT supported by this result.\n"
              "      Either improve the net-load forecaster, lengthen the MPC\n"
              "      horizon, enlarge the battery, or reframe the contribution\n"
              "      around the tariff-aware optimiser instead of the forecast.")
    return out


def skill_threshold_sweep(p_net, index, alphas=(0.0, 0.05, 0.10, 0.15, 0.20,
                                                0.30, 0.40, 0.50, 0.60, 0.70,
                                                0.85, 1.00), horizon=None,
                          real=None):
    """Locate S*, the forecast skill below which storage DESTROYS value.

    Synthetic forecasts f_a = a*y_true + (1-a)*y_persist24 are fed to the MPC.
    Skill is MEASURED on each blend on two axes:

      skill_net     RMSE skill on net load (the conventional definition)
      skill_import  RMSE skill on grid import max(P_net, 0) -- the only part of
                    the signal the demand charge prices

    `real` = {name: (fc_matrix, closed_loop_saving_pct)} places actual
    forecasters on both axes and reports how well each curve PREDICTS their
    realised value. On this PV-saturated feeder a third of hours export, so
    net-load RMSE is dominated by error the bill barely prices; the import
    axis is expected to be the predictive one. This is the check that turns
    S* from a property of synthetic blends into a usable design criterion.
    """
    H = horizon or CFG["MPC_HORIZON"]
    ps, ix, _ = _subsample(p_net, index)
    truth = np.column_stack([np.roll(ps, -k) for k in range(1, H)])
    ser = pd.Series(ps, index=ix)
    naive = np.column_stack([
        np.roll(ps, -(k-24)) if k >= 24 else ser.shift(24).bfill().values
        for k in range(1, H)])
    m = slice(0, len(ps)-H)                 # drop wrap-around rows of np.roll
    imp = lambda a: np.clip(a, 0, None)

    def _sk(f):
        e_n = np.sqrt(np.mean((f[m]-truth[m])**2))
        b_n = np.sqrt(np.mean((naive[m]-truth[m])**2))
        e_i = np.sqrt(np.mean((imp(f[m])-imp(truth[m]))**2))
        b_i = np.sqrt(np.mean((imp(naive[m])-imp(truth[m]))**2))
        return 100*(1-e_n/b_n), 100*(1-e_i/b_i)

    base = evaluate(ps, ix, label="S0")

    def _eval_skill(a):
        fc = a*truth + (1-a)*naive
        sk_n, sk_i = _sk(fc)
        pg, so, c, d = mpc_controller(ps, fc, ix, horizon=H)
        k = evaluate(pg, ix, so, c, d, label="x")
        return dict(alpha=a, skill_pct=sk_n, skill_import_pct=sk_i,
                    saving_pct=100*(base["total_cost"]-k["total_cost"])
                               / base["total_cost"],
                    par_improve_pct=100*(base["PAR"]-k["PAR"])/base["PAR"],
                    peak_kW=k["peak_kW"], PAR=k["PAR"],
                    total_cost=k["total_cost"])

    rows = _parallel_map(_eval_skill, list(alphas), desc="skill levels")
    df = pd.DataFrame(rows).sort_values("alpha").reset_index(drop=True)
    for r in df.itertuples():
        print(f"  [skill] alpha={r.alpha:.2f}  net-skill={r.skill_pct:6.1f}%  "
              f"import-skill={r.skill_import_pct:6.1f}%  saving={r.saving_pct:7.2f}%")

    def _cross(x):
        o = np.argsort(x); x, v = np.asarray(x)[o], df.saving_pct.values[o]
        c = np.where(np.diff(np.sign(v)))[0]
        if not len(c):
            return float("nan")
        j = c[0]
        return float(x[j] + (0-v[j])*(x[j+1]-x[j])/(v[j+1]-v[j]))

    df.attrs["s_star"] = _cross(df.skill_pct.values)
    df.attrs["s_star_import"] = _cross(df.skill_import_pct.values)
    print(f"\n  >>> S* (net-load skill)    = {df.attrs['s_star']:.1f} %")
    print(f"  >>> S* (import skill)      = {df.attrs['s_star_import']:.1f} %")

    checks = []
    for nm, (f, sv) in (real or {}).items():
        f = np.asarray(f)[:len(ps), :H-1]
        sk_n, sk_i = _sk(f)
        pn = float(np.interp(sk_n, *zip(*sorted(zip(df.skill_pct, df.saving_pct)))))
        pi = float(np.interp(sk_i, *zip(*sorted(zip(df.skill_import_pct, df.saving_pct)))))
        checks.append(dict(forecaster=nm, skill_net=sk_n, skill_import=sk_i,
                           saving_actual=sv, pred_from_net=pn, pred_from_import=pi,
                           err_net_pp=sv-pn, err_import_pp=sv-pi))
    if checks:
        ck = pd.DataFrame(checks).set_index("forecaster")
        print("\n  --- does the curve predict REAL forecasters? (error in pp) ---")
        print(ck.round(2).to_string())
        df.attrs["real_check"] = ck
    return df


def tariff_sensitivity(p_net, index, multipliers=(0.5, 1.0, 2.0),
                       alphas=(0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60),
                       horizon=None):
    """How does the viability threshold S* move with the demand-charge level?

    S* is NOT a universal constant: it is set by the ratio of the demand
    component to the energy component of the bill. Publishing a single S* would
    be misleading and would make the result hostage to the exact published rate,
    so the whole curve is reported. The alpha grid must span the crossing at
    EVERY level -- a grid that stops short returns NaN and the panel becomes
    undrawable.
    """
    H = horizon or CFG["MPC_HORIZON"]
    keep = {k: CFG[k] for k in ("DEMAND_ONPEAK_S", "DEMAND_ONPEAK_W",
                                "DEMAND_ONPEAK", "DEMAND_NONCOINC")}
    ps, ix, _ = _subsample(p_net, index)
    truth = np.column_stack([np.roll(ps, -k) for k in range(1, H)])
    ser = pd.Series(ps, index=ix)
    naive = np.column_stack([
        np.roll(ps, -(k-24)) if k >= 24 else ser.shift(24).bfill().values
        for k in range(1, H)])
    rmse_n = float(np.sqrt(np.mean((naive-truth)**2)))

    def _eval_tariff(job):
        m, a = job
        for k_, v_ in keep.items():
            CFG[k_] = v_*m
        b = evaluate(ps, ix, label="S0")
        fc = a*truth + (1-a)*naive
        sk = 100*(1 - float(np.sqrt(np.mean((fc-truth)**2)))/rmse_n)
        pg, so, c, d = mpc_controller(ps, fc, ix, horizon=H)
        k = evaluate(pg, ix, so, c, d, label="x")
        out = dict(demand_mult=m, NC_rate=keep["DEMAND_NONCOINC"]*m,
                   skill_pct=sk, PAR=k["PAR"],
                   saving_pct=100*(b["total_cost"]-k["total_cost"])/b["total_cost"])
        for k_, v_ in keep.items():
            CFG[k_] = v_
        return out

    jobs = [(m, a) for m in multipliers for a in alphas]
    rows = _parallel_map(_eval_tariff, jobs, desc="tariff x skill points")
    for k_, v_ in keep.items():
        CFG[k_] = v_

    df = pd.DataFrame(rows)
    out = []
    for m, g in df.groupby("demand_mult"):
        g = g.sort_values("skill_pct")
        sv, sk = g.saving_pct.values, g.skill_pct.values
        i = np.where(np.diff(np.sign(sv)))[0]
        if len(i):
            S = sk[i[0]] + (0-sv[i[0]])*(sk[i[0]+1]-sk[i[0]])/(sv[i[0]+1]-sv[i[0]])
        else:
            S = np.nan
            print(f"  [tariff-sens] [!] no sign change at demand x{m}: saving "
                  f"spans {sv.min():.2f}..{sv.max():.2f}% over skill "
                  f"{sk.min():.0f}-{sk.max():.0f}%. Widen `alphas`.")
        out.append(dict(demand_mult=m, NC_rate=g.NC_rate.iloc[0], S_star=S))
    thr = pd.DataFrame(out)
    print(thr.round(2).to_string(index=False))
    df.attrs["thresholds"] = thr
    return df, thr


def export_policy_scan(p_net, index, fc_mat=None,
                       ratios=(0.0, 0.25, 0.50, 1.00), theta=None):
    """Re-run the full strategy set under several export-compensation regimes.

    The credit paid for exported PV dominates the economics of a PV-saturated
    site: at FIT_RATIO = 0.5 the export credit offsets well over half the
    energy charge, so the percentage saving is measured against a nearly
    cancelled baseline and becomes unstable. California NEM-2 credits exports
    at retail less non-bypassable charges and nets them annually; NEM-3 uses
    hourly avoided-cost values; many commercial microgrids operate under a
    strict zero-export interconnection agreement. Rather than assert one, the
    paper should report the whole range.

    METHODS WORDING:
      "Because export compensation is a tariff choice rather than a physical
       property of the site, all strategies were evaluated under export
       ratios from 0 (zero-export interconnection) to 1.0 (full retail
       netting). The qualitative ranking of strategies is invariant; only the
       absolute saving shifts."
    """
    keep = CFG["FIT_RATIO"]
    p_net, index, fc_mat = _subsample(p_net, index, fc_mat)
    rows = []
    for r in ratios:
        CFG["FIT_RATIO"] = r
        base = evaluate(p_net, index, label="S0")
        rows.append(dict(fit_ratio=r, strategy="S0", **_slim(base), saving_pct=0.0))

        pg, so, c, d = rule_based(p_net, index)
        k = evaluate(pg, index, so, c, d, label="S1")
        rows.append(dict(fit_ratio=r, strategy="S1", **_slim(k),
                         saving_pct=_sv(base, k)))

        if theta is not None:
            pg, so, c, d = rule_based(p_net, index, *theta)
            k = evaluate(pg, index, so, c, d, label="S2")
            rows.append(dict(fit_ratio=r, strategy="S2", **_slim(k),
                             saving_pct=_sv(base, k)))

        if fc_mat is not None:
            pg, so, c, d = mpc_controller(p_net, fc_mat, index)
            k = evaluate(pg, index, so, c, d, label="S3")
            rows.append(dict(fit_ratio=r, strategy="S3", **_slim(k),
                             saving_pct=_sv(base, k)))

        pg, so, c, d = milp_perfect_foresight(p_net, index)
        k = evaluate(pg, index, so, c, d, label="S4")
        rows.append(dict(fit_ratio=r, strategy="S4", **_slim(k),
                         saving_pct=_sv(base, k)))
        print(f"  [export] FIT_RATIO={r:.2f} done")
    CFG["FIT_RATIO"] = keep
    return pd.DataFrame(rows)


def _slim(k):
    return dict(total_cost=k["total_cost"], energy_cost=k["energy_cost"],
                export_revenue=k["export_revenue"], demand_cost=k["demand_cost"],
                peak_kW=k["peak_kW"], PAR=k["PAR"])


def _sv(base, k):
    return 100*(base["total_cost"]-k["total_cost"])/abs(base["total_cost"])


def pareto_cost_vs_par(p_net, index, weights=(0, 2, 5, 10, 20, 50, 100, 200, 500)):
    """Trace the cost / peak-to-average trade-off.

    The central finding of this study is that a purely cost-optimal schedule
    under a two-part demand tariff moves load OUT of the billed on-peak window
    without flattening the physical profile: the bill falls while PAR rises.
    Adding an explicit penalty on the instantaneous grid peak recovers the
    grid-side objective at a quantifiable cost premium. The resulting front
    tells an operator exactly what PAR improvement costs.

    `w` is a $/kW penalty applied to the within-window maximum import, on top
    of the tariff's own demand charges.
    """
    keep = CFG["DEMAND_NONCOINC"]
    base = evaluate(p_net, index, label="S0")
    rows = []
    for w in weights:
        CFG["DEMAND_NONCOINC"] = keep + w
        pg, so, c, d = milp_perfect_foresight(p_net, index)
        CFG["DEMAND_NONCOINC"] = keep          # bill at the TRUE tariff
        k = evaluate(pg, index, so, c, d, label=f"w={w}")
        rows.append(dict(peak_penalty=w, total_cost=k["total_cost"],
                         peak_kW=k["peak_kW"], PAR=k["PAR"],
                         saving_pct=_sv(base, k),
                         par_improvement_pct=100*(base["PAR"]-k["PAR"])/base["PAR"]))
        print(f"  [pareto] w={w:>4} -> saving {rows[-1]['saving_pct']:6.2f}%  "
              f"PAR {k['PAR']:.2f}")
    CFG["DEMAND_NONCOINC"] = keep
    df = pd.DataFrame(rows)
    dom = []
    for i, r in df.iterrows():
        better = ((df.saving_pct >= r.saving_pct) &
                  (df.par_improvement_pct >= r.par_improvement_pct) &
                  ((df.saving_pct > r.saving_pct) |
                   (df.par_improvement_pct > r.par_improvement_pct)))
        dom.append(not better.any())
    df["on_front"] = dom
    return df


def battery_sensitivity(p_net, index, e_list=None, cr_list=(0.3, 0.5, 0.8),
                        fc_mat=None):
    """Sweep sizes that BRACKET the optimum, with the SAME controller that
    produces the headline result.

    Two traps this avoids. A sweep starting above the optimum shows only the
    saturated branch, where the saving varies by a fraction of a point and the
    plot renders noise as structure; for a 140 kW feeder the interesting range
    is tens of kWh. And sizing evaluated with the rule-based heuristic does not
    describe a system that will be operated by MPC, because the marginal value
    of capacity is far higher under optimisation. Pass `fc_mat` to size against
    the proposed controller.
    """
    if e_list is None:
        e_list = [25, 50, 75, 100, 150, 200, 300, 400]
    base = evaluate(p_net, index, label="S0")
    yrs = max((index[-1] - index[0]).total_seconds() / (3600 * 8760), 1e-9)
    e0, p0 = CFG["E_RATED"], CFG["P_RATED"]
    ctrl = "MPC" if fc_mat is not None else "rule-based"
    print(f"  [sizing] controller = {ctrl}")
    ps, ix, fcm = _subsample(p_net, index, fc_mat)
    base = evaluate(ps, ix, label="S0")

    def _eval_size(job):
        E, cr = job
        CFG["E_RATED"], CFG["P_RATED"] = float(E), float(E*cr)
        if fcm is not None:
            pg, so, c, d = mpc_controller(ps, fcm, ix)
        else:
            pg, so, c, d = rule_based(ps, ix)
        k = evaluate(pg, ix, so, c, d, label="size")
        ann = (base["total_cost"] - k["total_cost"]) / yrs
        ec = economics(ann, E)
        CFG["E_RATED"], CFG["P_RATED"] = e0, p0
        return dict(
            E_kWh=E, C_rate=cr, controller=ctrl,
            savings_pct=100*(base["total_cost"]-k["total_cost"])/base["total_cost"],
            peak_red_pct=100*(base["peak_kW"]-k["peak_kW"])/base["peak_kW"],
            PAR=k["PAR"], cycles=k["cycles"], total_cost=k["total_cost"],
            ann_saving=ann, CAPEX=ec["CAPEX"], NPV=ec["NPV"],
            IRR=100*ec["IRR"], payback=ec["payback_yr"])

    rows = _parallel_map(_eval_size, [(E, cr) for E in e_list for cr in cr_list],
                         desc="size points")
    CFG["E_RATED"], CFG["P_RATED"] = e0, p0
    df = pd.DataFrame(rows)
    best = df.loc[df.NPV.idxmax()]
    print(f"  [sizing] NPV optimum: E={best.E_kWh:.0f} kWh, C-rate={best.C_rate}, "
          f"NPV=${best.NPV:,.0f}, IRR={best.IRR:.1f}%")
    if abs(float(best.E_kWh) - CFG["E_RATED"]) > 1e-6:
        print(f"  [sizing] [!] CFG E_RATED={CFG['E_RATED']:.0f} kWh is NOT the "
              f"optimum -- re-run the headline case at {best.E_kWh:.0f} kWh.")
    return df


def monte_carlo_forecast_error(p_net, index, sigma_levels=(0.02, 0.05, 0.10, 0.15),
                               n_draw=30, fc_mat=None, seeds=(1, 2, 3)):
    """Robustness of the closed-loop result to forecast error.

    Perturbs the signal the CONTROLLER SEES while the physics still follows the
    realised net load, and repeats over several RNG seeds so the reported spread
    is the spread of the system rather than of one arbitrary draw. Pass `fc_mat`
    to perturb the proposed MPC instead of the rule-based baseline: the two
    respond differently, because the optimiser commits energy on the strength of
    the forecast whereas the heuristic reacts to the present measurement.
    """
    base = evaluate(p_net, index, label="S0")
    ctrl = "MPC" if fc_mat is not None else "rule-based"
    per = max(1, n_draw // max(1, len(seeds)))
    print(f"  [monte-carlo] controller = {ctrl}, seeds = {list(seeds)}, "
          f"{per} draws per seed per level")
    ps, ix, fcm = _subsample(p_net, index, fc_mat)
    base = evaluate(ps, ix, label="S0")

    def _eval_mc(job):
        sd, sg, rep = job
        rng = np.random.default_rng(int(sd)*10007 + rep)
        if fcm is not None:
            noisy = fcm * (1 + rng.normal(0, sg, fcm.shape))
            pg, so, c, d = mpc_controller(ps, noisy, ix)
        else:
            noisy = ps * (1 + rng.normal(0, sg, len(ps)))
            pg, so, c, d = rule_based(noisy, ix)
            pg = ps + np.asarray(c) - np.asarray(d)
        k = evaluate(pg, ix, so, c, d, label="MC")
        return dict(seed=sd, sigma=sg, controller=ctrl,
            savings_pct=100*(base["total_cost"]-k["total_cost"])/base["total_cost"],
            peak_red_pct=100*(base["peak_kW"]-k["peak_kW"])/base["peak_kW"],
            PAR=k["PAR"])

    jobs = [(sd, sg, r) for sd in seeds for sg in sigma_levels for r in range(per)]
    rows = _parallel_map(_eval_mc, jobs, desc="MC draws")
    df = pd.DataFrame(rows)
    print(df.groupby("sigma")["savings_pct"].agg(["mean", "std"]).round(2).to_string())
    return df

def forecaster_panel(df, net, p_net, index, models=None, targets=("import", "net")):
    """Train several REAL forecasters, run each through the MPC, and report
    the skill of each on both axes together with its realised saving.

    The threshold curve of skill_threshold_sweep() is built from synthetic
    blends of truth and persistence. A design criterion derived from synthetic
    forecasts is only credible if it also predicts the value of forecasters
    that a practitioner would actually build, and a single model cannot
    establish that. This panel places several architecture families -- linear,
    two tree ensembles, a multilayer perceptron and, where PyTorch is
    available, a recurrent network -- on the same axes, so the predictive
    content of each metric is tested against a spread of error structures
    rather than against one.
    """
    import time
    if models is None:
        models = CFG.get("PANEL_MODELS", ["RF", "ET", "Ridge", "MLP", "LSTM"])
    H = CFG["MPC_HORIZON"]
    truth = np.column_stack([np.roll(p_net, -k) for k in range(1, H)])
    ser = pd.Series(p_net, index=index)
    naive = np.column_stack([
        np.roll(p_net, -(k-24)) if k >= 24 else ser.shift(24).bfill().values
        for k in range(1, H)])
    m = slice(0, len(p_net)-H)
    imp = lambda a: np.clip(a, 0, None)
    base = evaluate(p_net, index, label="S0")
    keep = CFG.get("NET_FC_TARGET", "import")
    rows, mats = [], {}
    for tgt in targets:
        for name in models:
            CFG["NET_FC_TARGET"] = tgt
            t0 = time.time()
            try:
                fc, _, _ = direct_net_forecast(df, net, H, name)
            except Exception as e:
                print(f"  [panel] {name}/{tgt} skipped: {type(e).__name__}: {e}")
                continue
            f = fc.reindex(index).ffill().bfill().values
            sk_n = 100*(1 - np.sqrt(np.mean((f[m, :H-1]-truth[m])**2))
                        / np.sqrt(np.mean((naive[m]-truth[m])**2)))
            sk_i = 100*(1 - np.sqrt(np.mean((imp(f[m, :H-1])-imp(truth[m]))**2))
                        / np.sqrt(np.mean((imp(naive[m])-imp(truth[m]))**2)))
            pg, so, c, d = mpc_controller(p_net, f, index)
            k = evaluate(pg, index, so, c, d, label="panel")
            sv = 100*(base["total_cost"]-k["total_cost"])/base["total_cost"]
            bd = 100*(np.sum(base["monthly_peaks"])-np.sum(k["monthly_peaks"])) \
                 / np.sum(base["monthly_peaks"])
            lab = f"{name} ({tgt} target)"
            rows.append(dict(forecaster=lab, model=name, target=tgt,
                             skill_net=sk_n, skill_import=sk_i,
                             saving_actual=sv, billed_demand_red=bd,
                             peak_kW=k["peak_kW"], PAR=k["PAR"]))
            mats[lab] = f
            print(f"  [panel] {lab:22s} skill net {sk_n:5.1f}% import {sk_i:5.1f}% "
                  f"-> saving {sv:6.2f}%  [{time.time()-t0:.0f}s]", flush=True)
    CFG["NET_FC_TARGET"] = keep
    df_out = pd.DataFrame(rows)
    if len(df_out):
        print(df_out[["forecaster", "skill_net", "skill_import",
                      "saving_actual"]].round(2).to_string(index=False))
    return df_out, mats

