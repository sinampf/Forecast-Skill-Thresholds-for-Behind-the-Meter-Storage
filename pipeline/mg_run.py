"""
mg_run.py -- entry point. Run this.

    python mg_run.py draft     # ~3 min   sanity check
    python mg_run.py fast      # ~14 min  all findings, coarser sweeps
    python mg_run.py full      # ~33 min  submission run

Or from a notebook:
    from mg_run import main
    BUNDLE = main("fast")

The pipeline is split across five modules so a change to one stage does not
force a re-read of the whole file:
    mg_config.py    imports, CFG, tariff and system parameters
    mg_data.py      loading, feature engineering, presets
    mg_forecast.py  forecasting benchmark and net-load fusion
    mg_ems.py       tariff model, KPIs, the five dispatch strategies
    mg_studies.py   sweep studies (ablation, S*, sensitivities)
    mg_fast_lp.py   HiGHS inner solver (optional, 2.4x faster)
"""
from mg_config import *
from mg_data import *
from mg_forecast import *
from mg_ems import *
from mg_studies import *


def main(preset=None):
    import sys, time as _t
    _T0 = _t.time()
    # Notebook front-ends buffer stdout; without this the run looks frozen.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    enable_fast_lp()
    apply_preset(preset)
    print("\n" + "="*70 + "\n  PHASE 1  |  data harmonisation\n" + "="*70)
    raw = build_dataset()
    df = engineer(raw)
    print(f"  feature matrix: {df.shape}")

    print("\n" + "="*70 + "\n  PHASE 2  |  forecasting benchmark\n" + "="*70)
    res, summary, skill, preds, errors, imps = run_forecast_benchmark(df)
    print(summary.to_string())
    print("\n  Forecast skill score vs. 24-h persistence [%]:")
    print(skill.round(2).to_string())
    skill_1h = skill_vs_1h(df, preds)

    print("\n  --- building-load stationarity diagnosis ---")
    load_stationarity_report(df, "P_Load")

    pv_my = None
    if PV_HISTORY is not None and len(PV_HISTORY) > 24*400:
        print("\n  --- PV multi-year out-of-sample validation ---")
        pv_my = pv_multiyear_validation(PV_HISTORY)

    models = sorted({m for (_, m) in preds})
    dm = {t: dm_matrix(errors, t, models) for t in ("P_PV", "P_Load", "P_EV")}

    best = "XGBoost" if ("P_PV", "XGBoost") in preds else "RF"
    # Multi-horizon heads use RF: it fits all 24 lead times in ONE forest
    # (native multi-output), ~20x faster than wrapping a booster per horizon.
    mh_pv, mh_pv_metrics, _ = multi_horizon_forecast(df, "P_PV", CFG["MPC_HORIZON"], "RF")

    print("\n" + "="*70 + "\n  PHASE 3  |  data fusion\n" + "="*70)
    net = build_net_load(df, preds, best)
    tgt = CFG.get("NET_FC_TARGET", "import")
    print(f"  MPC input forecaster: model = {CFG.get('FC_MODEL','ET')}, target = {tgt}, mode = "
          f"{CFG.get('FC_OOS','crossfit')}")
    fc_net, fc_metrics, split = direct_net_forecast(df, net, CFG["MPC_HORIZON"])
    # the same model trained on the OTHER target, for the ablation
    alt = "net" if tgt == "import" else "import"
    CFG["NET_FC_TARGET"] = alt
    fc_alt, _, _ = direct_net_forecast(df, net, CFG["MPC_HORIZON"])
    CFG["NET_FC_TARGET"] = tgt
    for hh in (1, 6, 24):
        if hh in fc_metrics.index:
            r = fc_metrics.loc[hh]
            print(f"  {tgt} forecast {hh:2d} h ahead: "
                  f"nRMSE(range)={r['nRMSE_rng']:.2f}%  CVRMSE={r['CVRMSE']:.1f}%  "
                  f"MASE={r['MASE']:.3f}  R2={r['R2']:.3f}")

    print("\n" + "="*70 + "\n  PHASE 4  |  energy management\n" + "="*70)
    idx = fc_net.index
    if CFG.get("N_HOURS"):
        n = int(CFG["N_HOURS"])
        print(f"  [!] N_HOURS={n} -- SMOKE TEST ONLY, not publishable results")
        idx, fc_net = idx[:n], fc_net.iloc[:n]
    p_net = net.loc[idx, "P_net"].values
    fc_mat = fc_net.values
    fc_alt_mat = fc_alt.reindex(idx).ffill().bfill().values

    kpis, series = [], {}
    kpis.append(evaluate(p_net, idx, label="S0: No storage"))
    series["S0: No storage"] = (p_net, None, None, None)

    pg1, s1, c1, d1 = rule_based(p_net, idx)
    kpis.append(evaluate(pg1, idx, s1, c1, d1, label="S1: Rule-based ToU"))
    series["S1: Rule-based ToU"] = (pg1, s1, c1, d1)

    theta, pso_hist, pso_spread = tune_rule_pso_repeated(
        p_net, idx, seeds=tuple(CFG.get("PSO_SEEDS", (1,2,3,4,5))))
    pg2, s2, c2, d2 = rule_based(p_net, idx, *theta)
    kpis.append(evaluate(pg2, idx, s2, c2, d2, label="S2: PSO-tuned rules"))
    series["S2: PSO-tuned rules"] = (pg2, s2, c2, d2)
    print(f"  PSO optimum theta = {np.round(theta,3)}")

    import time
    try:
        if not CFG.get("RUN_MPC", True):
            raise ImportError("RUN_MPC disabled")
        t0 = time.time()
        pg3, s3, c3, d3 = mpc_controller(p_net, fc_mat, idx)
        dt_mpc = time.time()-t0
        print(f"  MPC: {len(idx)} closed-loop steps in {dt_mpc:.0f} s "
              f"({1000*dt_mpc/len(idx):.0f} ms/step -- report this as the "
              f"real-time feasibility metric)")
        kpis.append(evaluate(pg3, idx, s3, c3, d3, label="S3: MPC + forecast (proposed)"))
        series["S3: MPC + forecast (proposed)"] = (pg3, s3, c3, d3)

        if not CFG.get("RUN_MILP", True):
            raise ImportError("RUN_MILP disabled")
        pg4, s4, c4, d4 = milp_perfect_foresight(p_net, idx)
        kpis.append(evaluate(pg4, idx, s4, c4, d4, label="S4: MILP perfect foresight"))
        series["S4: MILP perfect foresight"] = (pg4, s4, c4, d4)
    except ImportError as e:
        print(f"  [!] skipping S3/S4 ({e}).  If pulp is missing: pip install pulp")

    abl = None
    if "S3: MPC + forecast (proposed)" in series:
        print("\n  --- forecast-quality ablation (does the model actually help?) ---")
        try:
            abl = forecast_ablation(p_net, idx, fc_mat,
                                    extra={f"ml_{alt}_target": fc_alt_mat})
        except Exception as e:
            print(f"  [ablation skipped: {e}]")

    skl = None
    if "S3: MPC + forecast (proposed)" in series:
        print("\n  --- forecast-skill viability threshold ---")
        try:
            panel, panel_mats = (None, {})
            if CFG.get("RUN_PANEL", True):
                print("\n  --- real-forecaster panel (several architectures) ---")
                panel, panel_mats = forecaster_panel(df, net, p_net, idx,
                                                     models=CFG.get("PANEL_MODELS"))
            real = {}
            if abl is not None:
                real[f"ML ({tgt} target)"] = (fc_mat, abl.loc["ml", "saving_pct"])
                if f"ml_{alt}_target" in abl.index:
                    real[f"ML ({alt} target)"] = (fc_alt_mat,
                                                  abl.loc[f"ml_{alt}_target", "saving_pct"])
            if panel is not None and len(panel):
                for _, rr in panel.iterrows():
                    real[rr["forecaster"]] = (panel_mats[rr["forecaster"]],
                                              rr["saving_actual"])
            skl = skill_threshold_sweep(p_net, idx,
                                    alphas=CFG.get("SKILL_ALPHAS",
                                        (0.0,0.05,0.10,0.15,0.20,0.30,
                                         0.40,0.50,0.60,0.70,0.85,1.0)),
                                    real=real)
        except Exception as e:
            print(f"  [skipped: {e}]")

    K = pd.DataFrame(kpis).set_index("strategy")
    base = K.loc["S0: No storage"]
    K["cost_saving_pct"] = 100*(base.total_cost - K.total_cost)/base.total_cost
    K["peak_reduction_pct"] = 100*(base.peak_kW - K.peak_kW)/base.peak_kW
    K["CO2_reduction_pct"] = 100*(base.CO2_ton - K.CO2_ton)/base.CO2_ton
    K["billed_demand_reduction_pct"] = \
        100*(base.billed_demand_kW - K.billed_demand_kW)/base.billed_demand_kW
    print("\n", K[["total_cost", "energy_cost", "demand_cost",
                   "billed_demand_kW", "peak_kW", "PAR", "cost_saving_pct",
                   "billed_demand_reduction_pct",
                   "peak_reduction_pct"]].round(2).to_string())

    # value of forecasting
    if "S4: MILP perfect foresight" in K.index and "S3: MPC + forecast (proposed)" in K.index:
        gain_mpc = base.total_cost - K.loc["S3: MPC + forecast (proposed)", "total_cost"]
        gain_pf = base.total_cost - K.loc["S4: MILP perfect foresight", "total_cost"]
        gain_rb = base.total_cost - K.loc["S1: Rule-based ToU", "total_cost"]
        print(f"\n  >>> Value of forecasting (VoF) = "
              f"{100*(gain_mpc-gain_rb)/max(gain_pf-gain_rb,1e-9):.1f}% of the "
              f"perfect-information gap recovered")

    print("\n" + "="*70 + "\n  PHASE 5  |  sensitivity / economics / uncertainty\n" + "="*70)
    if not CFG.get("RUN_SWEEPS", True):
        print("\n  [draft preset] sweep studies skipped")
        tsens = tthr = expscan = pareto = None
    else:
     print("\n  --- tariff-level sensitivity of S* ---")
    try:
        tsens, tthr = tariff_sensitivity(p_net, idx,
            multipliers=CFG.get("TARIFF_MULTS", (0.5,1.0,2.0)),
            alphas=CFG.get("TARIFF_ALPHAS", (0.0,0.1,0.2,0.3,0.4,0.5,0.6)))
    except Exception as e:
        tsens = tthr = None; print(f"  [skipped: {e}]")

    print("\n  --- export-policy scan ---")
    try:
        expscan = export_policy_scan(p_net, idx, fc_mat, theta=theta,
            ratios=CFG.get("EXPORT_RATIOS", (0.0,0.25,0.5,1.0)))
    except Exception as e:
        expscan = None; print(f"  [skipped: {e}]")

    print("\n  --- cost / PAR Pareto front ---")
    try:
        pareto = pareto_cost_vs_par(p_net, idx,
            weights=CFG.get("PARETO_W", (0,2,5,10,20,50,100,200,500)))
    except Exception as e:
        pareto = None; print(f"  [skipped: {e}]")

    sens = battery_sensitivity(p_net, idx, fc_mat=fc_mat,
        e_list=list(CFG.get("SIZE_E", [25,50,75,100,150,200,300,400])),
        cr_list=tuple(CFG.get("SIZE_CR", (0.3,0.5,0.8))))
    yrs = (idx[-1]-idx[0]).total_seconds()/(3600*8760)
    # use the REALISABLE strategy (S3), never the perfect-foresight oracle
    realisable = "S3: MPC + forecast (proposed)" if \
        "S3: MPC + forecast (proposed)" in K.index else K["total_cost"].idxmin()
    ann = (base.total_cost - K.loc[realisable, "total_cost"])/max(yrs, 1e-9)
    econ = economics(ann, CFG["E_RATED"])
    if econ["NPV"] < 0:
        print(f"  [!] NPV is NEGATIVE at E={CFG['E_RATED']:.0f} kWh. The rating "
              f"is not economic; re-run at the NPV optimum from "
              f"battery_sensitivity() before reporting.")
    print(f"  annualised saving = ${ann:,.0f} | NPV = ${econ['NPV']:,.0f} | "
          f"IRR = {100*econ['IRR']:.1f}% | payback = {econ['payback_yr']:.1f} yr")
    mc = monte_carlo_forecast_error(p_net, idx, fc_mat=fc_mat,
        n_draw=CFG.get("MC_DRAWS", 30),
        seeds=tuple(CFG.get("MC_SEEDS", (1,2,3))))

    bundle = dict(df=df, net=net, res=res, summary=summary, skill=skill,
                  preds=preds, errors=errors, imps=imps, dm=dm,
                  mh_pv=mh_pv, mh_pv_metrics=mh_pv_metrics,
                  fc_net=fc_net, fc_metrics=fc_metrics, split=split,
                  fc_alt=fc_alt, skill_1h=skill_1h, fc_target=tgt,
                  real_check=(skl.attrs.get('real_check') if skl is not None else None),
                  panel=panel,
                  kpis=K, series=series, idx=idx, p_net=p_net,
                  sens=sens, econ=econ, mc=mc, pso_hist=pso_hist,
                  pso_spread=pso_spread, cfg=CFG,
                  pv_multiyear=pv_my, pv_history=PV_HISTORY,
                  ablation=abl, export_scan=expscan, pareto=pareto,
                  skill_threshold=skl, tariff_sens=tsens,
                  s_star_vs_tariff=tthr)
    with open(os.path.join(CFG["OUT_DIR"], "results.pkl"), "wb") as f:
        pickle.dump(bundle, f)
    K.to_csv(os.path.join(CFG["OUT_DIR"], "table_kpis.csv"))
    summary.to_csv(os.path.join(CFG["OUT_DIR"], "table_forecast.csv"))
    sens.to_csv(os.path.join(CFG["OUT_DIR"], "table_sensitivity.csv"), index=False)
    print(f"\n  saved -> {CFG['OUT_DIR']}/results.pkl  (feed this to the figure script)")
    return bundle


if __name__ == "__main__":
    import sys as _s
    BUNDLE = main(_s.argv[1] if len(_s.argv) > 1 else "fast")
