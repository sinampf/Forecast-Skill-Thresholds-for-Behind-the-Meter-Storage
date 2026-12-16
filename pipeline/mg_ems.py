"""
mg_ems.py -- Tariff model, KPI evaluation, and the five dispatch strategies.

Part of the microgrid EMS pipeline. Import through mg_run.py, which wires
the modules together and owns the shared CFG.
"""
from mg_config import *
from mg_data import *


def tariff(index):
    """SDG&E Schedule AL-TOU energy price ($/kWh)."""
    return tariff_altou(index, CFG)


def tariff_altou(index, C):
    """Energy price ($/kWh) per timestep under SDG&E Schedule AL-TOU."""
    h = index.hour.values
    wd = index.dayofweek.values < 5
    summer = np.isin(index.month.values, [6, 7, 8, 9, 10])

    on = wd & (h >= 16) & (h < 21)                 # 4-9 pm weekdays, all year
    soff = (h >= 0) & (h < 6)                      # overnight super off-peak
    soff |= summer & ~wd & (h >= 10) & (h < 14)    # weekend solar hours

    p = np.where(summer, C["PRICE_OFF_S"], C["PRICE_OFF_W"])
    p = np.where(soff, np.where(summer, C["PRICE_SOFF_S"], C["PRICE_SOFF_W"]), p)
    p = np.where(on, np.where(summer, C["PRICE_ON_S"], C["PRICE_ON_W"]), p)
    return (p + C.get("UDC_ENERGY_ADDER", 0.0)) * C.get("ENERGY_LEVEL", 1.0)


def onpeak_mask(index):
    h = index.hour.values
    return (index.dayofweek.values < 5) & (h >= 16) & (h < 21)


def demand_charges(imp, index, C):
    """SDG&E has TWO demand components and the second one caps the achievable
    saving -- omitting it overstates storage value:
      1) on-peak demand      : max import within 16:00-21:00 weekdays, monthly
      2) non-coincident (NC) : max(monthly max, 50 % of annual max), any hour
    Returns (total_$, monthly_onpeak_kW, monthly_nc_kW)."""
    s = pd.Series(imp, index=index)
    ym = [index.year, index.month]
    # A stub month (e.g. a window ending at 00:00 on the 1st) would still incur
    # a full non-coincident ratchet charge, inflating every strategy's cost by
    # one phantom billing period. Keep only months with >=80 % coverage.
    hrs = s.groupby(ym).size()
    exp = pd.Series({k: pd.Period(f"{k[0]}-{k[1]:02d}").days_in_month*24
                     for k in hrs.index})
    full = hrs[(hrs/exp) >= 0.80].index
    if len(full) < len(hrs):
        drop = [k for k in hrs.index if k not in set(full)]
        # This runs inside every optimiser evaluation; printing it each time
        # produced hundreds of identical lines. Emit once per distinct drop set.
        _warn_once(f"tariff:{drop}",
                   f"  [tariff] dropping partial billing month(s) {drop} "
                   f"({[int(hrs[k]) for k in drop]} h) -- reported once")
        s = s[[ (y, m) in set(full) for y, m in zip(index.year, index.month) ]]
        index = s.index
        imp = s.values
        ym = [index.year, index.month]
    on = pd.Series(np.where(onpeak_mask(index), imp, 0.0), index=index)

    m_on = on.groupby(ym).max()
    # seasonal on-peak rate, applied per billing month
    summer_month = np.array([mo in (6, 7, 8, 9, 10) for (_, mo) in m_on.index])
    on_rate = np.where(summer_month, C.get("DEMAND_ONPEAK_S", C["DEMAND_ONPEAK"]),
                       C.get("DEMAND_ONPEAK_W", C["DEMAND_ONPEAK"]))
    m_max = s.groupby(ym).max()
    annual_max = float(s.max())
    m_nc = np.maximum(m_max.values, C["NONCOINC_RATCHET"]*annual_max)

    total = float(np.sum(m_on.values*on_rate) + m_nc.sum()*C["DEMAND_NONCOINC"])
    return total, m_on.values, m_nc


def evaluate(p_grid, index, soc_hist=None, ch=None, dis=None, label=""):
    """Full economic + technical KPI set, including MONTHLY demand charges."""
    price = tariff(index)
    imp = np.clip(p_grid, 0, None)
    exp = np.clip(-p_grid, 0, None)
    dt = CFG["DT"]

    energy_cost = float(np.sum(imp*price*dt))
    export_rev = float(np.sum(exp*price*CFG["FIT_RATIO"]*dt))

    demand_cost, m_onpeak, monthly_peak = demand_charges(imp, index, CFG)
    billed_demand = float(np.sum(m_onpeak) + np.sum(monthly_peak))

    deg_cost = 0.0
    if ch is not None:
        deg_cost = float(CFG["C_DEG"]*np.sum((np.asarray(ch)+np.asarray(dis))*dt))

    total = energy_cost - export_rev + demand_cost + deg_cost
    pv_used = None
    return dict(
        strategy=label,
        energy_cost=energy_cost, export_revenue=export_rev,
        demand_cost=demand_cost, degradation_cost=deg_cost, total_cost=total,
        peak_kW=float(imp.max()), mean_kW=float(imp.mean()),
        PAR=float(imp.max()/max(imp.mean(), 1e-9)),
        energy_import_MWh=float(imp.sum()*dt/1000),
        energy_export_MWh=float(exp.sum()*dt/1000),
        CO2_ton=float(imp.sum()*dt*CFG["CO2_FACTOR"]/1000),
        cycles=(float(np.sum(np.asarray(dis))*dt/CFG["E_RATED"]) if dis is not None else 0.0),
        monthly_peaks=np.asarray(monthly_peak),
        monthly_onpeak_kW=np.asarray(m_onpeak),
        onpeak_peak_kW=float(np.max(np.where(onpeak_mask(index), imp, 0.0))),
        # THE tariff-relevant peak metric. `peak_kW` is the raw maximum import,
        # which SDG&E does not bill directly; billed_demand_kW is the sum of the
        # monthly on-peak and non-coincident demands actually charged.
        billed_demand_kW=billed_demand,
    )


def rule_based(p_net, index, thr_pct=85, ch_rate=0.30, dis_rate=0.50,
               soc_target_day=0.85):
    """Corrected heuristic: explicit dt, round-trip efficiency, energy units."""
    dt, E = CFG["DT"], CFG["E_RATED"]
    smin, smax = CFG["SOC_MIN"]*E, CFG["SOC_MAX"]*E
    soc = CFG["SOC_0"]*E
    thr = np.percentile(p_net, thr_pct)
    price = tariff(index); h = index.hour.values
    Pg, S, CH, DIS = [], [], [], []

    for t in range(len(p_net)):
        pn, pc, hr = p_net[t], price[t], h[t]
        c = d = 0.0
        if pn > thr and soc > smin:                                  # peak shave
            d = min(CFG["P_RATED"]*dis_rate, (soc-smin)*CFG["ETA_DIS"]/dt, pn-thr)
        elif 18 <= hr < 22 and soc > smin and pn > 0:                # ToU arbitrage
            d = min(CFG["P_RATED"]*dis_rate, (soc-smin)*CFG["ETA_DIS"]/dt, pn)
        elif pc <= CFG["PRICE_OFF"] and soc < smax:                  # off-peak charge
            c = min(CFG["P_RATED"]*ch_rate, (smax-soc)/(CFG["ETA_CH"]*dt),
                    max(0.0, thr-pn))
        elif pn < 0 and soc < smax:                                  # absorb PV surplus
            c = min(CFG["P_RATED"], (smax-soc)/(CFG["ETA_CH"]*dt), -pn)
        elif 10 <= hr < 16 and soc < soc_target_day*E:               # midday top-up
            c = min(CFG["P_RATED"]*ch_rate, (smax-soc)/(CFG["ETA_CH"]*dt),
                    max(0.0, thr-pn))
        soc += (CFG["ETA_CH"]*c - d/CFG["ETA_DIS"])*dt
        soc = float(np.clip(soc, smin, smax))
        Pg.append(pn + c - d); S.append(soc); CH.append(c); DIS.append(d)
    return map(np.asarray, (Pg, S, CH, DIS))


def tune_rule_pso(p_net, index, n_particles=20, n_iter=25):
    """Lightweight PSO over (thr_pct, ch_rate, dis_rate, soc_target_day)."""
    # A pinned optimum means the true optimum lies OUTSIDE the box, so the
    # search space must cover the full admissible range of each parameter.
    # thr_pct is a PERCENTILE of net load. On a PV-saturated feeder the net
    # load is negative a third of the time, so the useful discharge threshold
    # can sit far below the median -- the lower bound must reach down to ~1.
    # ch_rate / dis_rate multiply P_RATED: an optimum AT 1.0 is the physical
    # converter limit, not a binding search box, and must not be "widened".
    lo = np.array([1.0, 0.02, 0.02, 0.15]); hi = np.array([99.9, 1.00, 1.00, 0.95])
    PHYSICAL_HI = np.array([False, True, True, False])   # 1.0 = converter rating
    X = lo + np.random.rand(n_particles, 4)*(hi-lo)
    V = np.zeros_like(X)

    def cost(p):
        pg, s, c, d = rule_based(p_net, index, *p)
        return evaluate(pg, index, s, c, d)["total_cost"]

    pbest, pbest_f = X.copy(), np.array([cost(x) for x in X])
    g = pbest[pbest_f.argmin()].copy(); gf = pbest_f.min()
    hist = [gf]
    for it in range(n_iter):
        w = 0.9 - 0.5*it/n_iter
        r1, r2 = np.random.rand(*X.shape), np.random.rand(*X.shape)
        V = w*V + 1.5*r1*(pbest-X) + 1.5*r2*(g-X)
        X = np.clip(X+V, lo, hi)
        f = np.array([cost(x) for x in X])
        imp = f < pbest_f
        pbest[imp], pbest_f[imp] = X[imp], f[imp]
        if pbest_f.min() < gf:
            gf, g = pbest_f.min(), pbest[pbest_f.argmin()].copy()
        hist.append(gf)
    tol = 0.01*(hi-lo)
    pinned = [i for i in range(len(g)) if g[i] <= lo[i]+tol[i] or g[i] >= hi[i]-tol[i]]
    if pinned:
        names = ["thr_pct", "ch_rate", "dis_rate", "soc_target_day"]
        print(f"  [pso] [!] parameters pinned at the search bounds: "
              f"{[names[i] for i in pinned]} -> widen lo/hi and re-run before "
              f"reporting S2.")
    return g, np.array(hist)


def tune_rule_pso_repeated(p_net, index, n_particles=20, n_iter=25,
                           seeds=(1, 2, 3, 4, 5)):
    """Restart the swarm from several seeds and report the spread.

    A metaheuristic result quoted from a single run is not reproducible
    evidence: a reviewer cannot tell whether the reported optimum is the
    algorithm's typical behaviour or one lucky draw. The paper should state the
    mean and standard deviation of the objective across restarts alongside the
    best parameter vector actually used.
    """
    best_t, best_h, best_f, allf = None, None, np.inf, []
    for sd in seeds:
        np.random.seed(int(sd))
        t, h = tune_rule_pso(p_net, index, n_particles, n_iter)
        f = float(h[-1])
        allf.append(f)
        if f < best_f:
            best_f, best_t, best_h = f, t, h
    allf = np.asarray(allf)
    print(f"  [pso] {len(seeds)} restarts: objective {allf.mean():,.0f} "
          f"+/- {allf.std():,.0f}  (best {allf.min():,.0f}, "
          f"CV {100*allf.std()/max(allf.mean(),1e-9):.2f} %)")
    if 100*allf.std()/max(allf.mean(), 1e-9) > 2.0:
        print("  [pso] [!] spread above 2 % -- increase n_particles or n_iter "
              "before reporting S2 as converged.")
    return best_t, best_h, allf


def _solve_window(pnet_fc, price, dt, soc0, peak_ref, e_rated, p_rated,
                  terminal_soc=None, demand_w=1.0, onpeak=None, nc_floor=0.0,
                  season_summer=True):
    """LP/MILP for one scheduling window. Returns (ch, dis, soc, p_imp, p_exp)."""
    import pulp
    T = len(pnet_fc)
    m = pulp.LpProblem("ems", pulp.LpMinimize)
    smin, smax = CFG["SOC_MIN"]*e_rated, CFG["SOC_MAX"]*e_rated

    ch = [pulp.LpVariable(f"c{t}", 0, p_rated) for t in range(T)]
    ds = [pulp.LpVariable(f"d{t}", 0, p_rated) for t in range(T)]
    im = [pulp.LpVariable(f"i{t}", 0, CFG["P_GRID_MAX"]) for t in range(T)]
    ex = [pulp.LpVariable(f"e{t}", 0, CFG["P_GRID_MAX"]) for t in range(T)]
    so = [pulp.LpVariable(f"s{t}", smin, smax) for t in range(T)]
    # SDG&E AL-TOU bills TWO demand components. The optimiser MUST price both,
    # otherwise it under-values peak reduction and the closed-loop result is
    # worse on peak than a trivial heuristic.
    if onpeak is None:
        onpeak = np.ones(T, dtype=bool)
    # the on-peak demand rate the optimiser prices must match the season of the
    # window being solved, otherwise winter windows are over-penalised by 2.5x
    on_rate_w = (CFG.get("DEMAND_ONPEAK_S", CFG["DEMAND_ONPEAK"])
                 if season_summer else
                 CFG.get("DEMAND_ONPEAK_W", CFG["DEMAND_ONPEAK"]))
    pk_nc = pulp.LpVariable("pk_nc", max(peak_ref, nc_floor), CFG["P_GRID_MAX"])
    pk_on = pulp.LpVariable("pk_on", 0, CFG["P_GRID_MAX"])

    m += (pulp.lpSum(im[t]*price[t]*dt for t in range(T))
          - pulp.lpSum(ex[t]*price[t]*CFG["FIT_RATIO"]*dt for t in range(T))
          + pulp.lpSum(CFG["C_DEG"]*(ch[t]+ds[t])*dt for t in range(T))
          + demand_w*(CFG["DEMAND_NONCOINC"]*pk_nc
                      + on_rate_w*pk_on))

    for t in range(T):
        m += im[t] - ex[t] == pnet_fc[t] + ch[t] - ds[t]          # power balance
        m += pk_nc >= im[t]                                       # any hour
        if onpeak[t]:
            m += pk_on >= im[t]                                   # 16:00-21:00 wd
        prev = soc0 if t == 0 else so[t-1]
        m += so[t] == prev + (CFG["ETA_CH"]*ch[t] - ds[t]/CFG["ETA_DIS"])*dt
    if terminal_soc is not None:
        m += so[T-1] >= terminal_soc

    m.solve(pulp.PULP_CBC_CMD(msg=0))
    val = lambda v: np.array([x.value() if x.value() is not None else 0.0 for x in v])
    return val(ch), val(ds), val(so), val(im), val(ex)


def milp_perfect_foresight(p_net, index):
    """S4 -- monthly sub-problems with SoC continuity (tractable + matches the
    monthly demand-charge billing period)."""
    dt = CFG["DT"]
    soc = CFG["SOC_0"]*CFG["E_RATED"]
    PG, S, CH, DIS = [], [], [], []
    # the 50 % annual ratchet is a hard floor on every month's NC demand; with
    # perfect foresight we can anticipate it from the unmanaged annual maximum
    nc_floor = CFG["NONCOINC_RATCHET"]*float(np.max(np.clip(p_net, 0, None)))
    for (yr, mo), grp in pd.Series(p_net, index=index).groupby([index.year, index.month]):
        c, d, s, i, e = _solve_window(grp.values, tariff(grp.index), dt, soc,
                                      peak_ref=0.0, e_rated=CFG["E_RATED"],
                                      p_rated=CFG["P_RATED"],
                                      terminal_soc=CFG["SOC_0"]*CFG["E_RATED"],
                                      onpeak=onpeak_mask(grp.index),
                                      nc_floor=nc_floor,
                                      season_summer=bool(mo in (6,7,8,9,10)))
        soc = s[-1]
        PG.append(i-e); S.append(s); CH.append(c); DIS.append(d)
    return (np.concatenate(PG), np.concatenate(S),
            np.concatenate(CH), np.concatenate(DIS))


def mpc_controller(p_net_true, p_net_fc, index, horizon=None):
    """S3 -- receding-horizon control driven by the ML forecasts.
    p_net_fc[t, k] = forecast of p_net at t+k+1 issued at time t."""
    H = horizon or CFG["MPC_HORIZON"]
    dt = CFG["DT"]
    soc = CFG["SOC_0"]*CFG["E_RATED"]
    smin, smax = CFG["SOC_MIN"]*CFG["E_RATED"], CFG["SOC_MAX"]*CFG["E_RATED"]
    T = len(p_net_true)
    PG, S, CH, DIS = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    running_peak, cur_month = 0.0, (index[0].year, index[0].month)
    # causal estimate of the annual ratchet: the largest import seen SO FAR.
    # A real operator has no future knowledge, so this grows over the year.
    running_annual = 0.0
    nc_floor = 0.0

    for t in range(T):
        ym = (index[t].year, index[t].month)
        if ym != cur_month:
            running_peak, cur_month = 0.0, ym
        nc_floor = CFG["NONCOINC_RATCHET"]*running_annual
        k = min(H, T-t)
        fc = np.concatenate([[p_net_true[t]], p_net_fc[t, :k-1]]) if k > 1 \
             else np.array([p_net_true[t]])
        pr = tariff(index[t:t+k])
        opk = onpeak_mask(index[t:t+k])
        summer = bool(index[t].month in (6, 7, 8, 9, 10))
        c, d, s, i, e = _solve_window(fc, pr, dt, soc, running_peak,
                                      CFG["E_RATED"], CFG["P_RATED"],
                                      onpeak=opk, nc_floor=nc_floor,
                                      season_summer=summer)
        # apply only the first control action (receding horizon)
        c0, d0 = float(c[0]), float(d[0])
        soc = float(np.clip(soc + (CFG["ETA_CH"]*c0 - d0/CFG["ETA_DIS"])*dt, smin, smax))
        pg = p_net_true[t] + c0 - d0
        running_peak = max(running_peak, max(pg, 0.0))
        running_annual = max(running_annual, max(pg, 0.0))
        PG[t], S[t], CH[t], DIS[t] = pg, soc, c0, d0
    return PG, S, CH, DIS


def economics(annual_saving, e_rated, capex_per_kwh=None):
    capex = e_rated*(capex_per_kwh or CFG["BESS_CAPEX"])
    r, N = CFG["DISCOUNT"], CFG["PROJECT_LIFE"]
    cf = np.array([-capex] + [annual_saving]*N)
    npv = float(np.sum(cf/np.power(1+r, np.arange(N+1))))
    cum = np.cumsum(cf)
    payback = float(np.argmax(cum > 0)) if (cum > 0).any() else np.nan
    try:
        import numpy_financial as npf; irr = float(npf.irr(cf))
    except Exception:
        rr = np.linspace(-0.5, 1.0, 3000)
        v = [np.sum(cf/np.power(1+x, np.arange(N+1))) for x in rr]
        irr = float(rr[np.argmin(np.abs(v))])
    return dict(CAPEX=capex, NPV=npv, IRR=irr, payback_yr=payback,
                cumulative_cashflow=cum)


def enable_fast_lp():
    """Route the MPC inner LP through HiGHS if mg_fast_lp.py is present.

    Measured on the 6 241-step closed loop: 43.8 s with PuLP/CBC -> 18.6 s with
    HiGHS, identical dispatch to 1e-7 kW. The gain is all overhead removal --
    PuLP wrote an MPS file and forked a CBC process once per simulated hour.
    """
    try:
        import mg_fast_lp
        import mg_ems
        mg_fast_lp.patch(mg_ems)
        return True
    except ImportError:
        print("  [fast-lp] mg_fast_lp.py not found -- using PuLP/CBC "
              "(about 2.4x slower)")
        return False
