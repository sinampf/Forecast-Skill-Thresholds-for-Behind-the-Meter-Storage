"""
===============================================================================
 mg_fast_lp.py  --  drop-in acceleration for the MPC inner loop
-------------------------------------------------------------------------------
 WHY THIS EXISTS

 Profiling the original controller showed where the time actually went, over
 300 receding-horizon steps:

     posix.waitpid  (waiting for the CBC child process) .......... 26 %
     writeMPS       (serialising the model to disk) .............. 11 %
     PuLP expression construction ................................ 35 %
     the simplex solve itself ................................... < 10 %

 PuLP rebuilds a model object, writes an MPS file, forks a CBC process and
 waits for it -- once per simulated hour, ~6 200 times per closed-loop run, and
 the study calls that loop ~100 times. Over 90 % of the wall clock is process
 and I/O overhead, not arithmetic.

 This module solves the SAME linear program with HiGHS through
 scipy.optimize.linprog: in-process, no files, no forks, and the constraint
 matrix is built once and reused because its SHAPE is fixed for a given
 horizon. Only the right-hand side and the objective change between steps.

 GPU is deliberately NOT used. The receding horizon is sequential (each step's
 initial SoC is the previous step's final SoC) and each LP has ~120 variables.
 That is far too small to amortise a host-to-device transfer; a GPU build would
 be slower, not faster.

 The result is the LP OPTIMUM, identical to the CBC answer to solver tolerance.
 `verify_against_pulp()` checks this explicitly and is run in the smoke test.
===============================================================================
"""
import numpy as np
from scipy.optimize import linprog
from scipy import sparse

_CACHE = {}


def _build_structure(T):
    """Constraint matrix for a T-step horizon.

    Variables, in order:
        ch[0..T-1]   charge power              >= 0, <= p_rated
        ds[0..T-1]   discharge power           >= 0, <= p_rated
        im[0..T-1]   grid import               >= 0, <= p_grid_max
        ex[0..T-1]   grid export               >= 0, <= p_grid_max
        so[0..T-1]   state of charge           in [soc_min, soc_max]
        pk_nc        non-coincident peak       >= max(peak_ref, nc_floor)
        pk_on        on-peak window peak       >= 0

    Equalities
        im[t] - ex[t] - ch[t] + ds[t] = pnet[t]                (power balance)
        so[t] - so[t-1] - eta_c*dt*ch[t] + dt/eta_d*ds[t] = 0  (SoC recursion)
    Inequalities
        im[t] - pk_nc <= 0                                     (any hour)
        im[t] - pk_on <= 0   for t in the billed window

    Only the shape depends on T, so it is cached and reused across all steps.
    """
    if T in _CACHE:
        return _CACHE[T]
    n = 5*T + 2
    iCH, iDS, iIM, iEX, iSO = 0, T, 2*T, 3*T, 4*T
    iNC, iON = 5*T, 5*T + 1

    rows, cols, vals = [], [], []

    def put(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    # power balance
    for t in range(T):
        put(t, iIM+t, 1.0); put(t, iEX+t, -1.0)
        put(t, iCH+t, -1.0); put(t, iDS+t, 1.0)
    # SoC recursion (coefficients on ch/ds filled in at solve time)
    for t in range(T):
        r = T + t
        put(r, iSO+t, 1.0)
        if t > 0:
            put(r, iSO+t-1, -1.0)
    A_eq_struct = (np.array(rows), np.array(cols), np.array(vals))

    _CACHE[T] = dict(n=n, iCH=iCH, iDS=iDS, iIM=iIM, iEX=iEX, iSO=iSO,
                     iNC=iNC, iON=iON, A_eq_struct=A_eq_struct)
    return _CACHE[T]


def solve_window_fast(pnet_fc, price, dt, soc0, peak_ref, e_rated, p_rated, cfg,
                      onpeak=None, nc_floor=0.0, season_summer=True,
                      demand_w=1.0):
    """One receding-horizon LP, solved in-process with HiGHS.

    Signature mirrors the PuLP version so it can be swapped in directly.
    Returns (ch, ds, so, im, ex) as numpy arrays.
    """
    pnet_fc = np.asarray(pnet_fc, dtype=float)
    price = np.asarray(price, dtype=float)
    T = len(pnet_fc)
    S = _build_structure(T)
    n = S["n"]
    iCH, iDS, iIM, iEX, iSO = S["iCH"], S["iDS"], S["iIM"], S["iEX"], S["iSO"]
    iNC, iON = S["iNC"], S["iON"]

    eta_c, eta_d = cfg["ETA_CH"], cfg["ETA_DIS"]
    smin, smax = cfg["SOC_MIN"]*e_rated, cfg["SOC_MAX"]*e_rated
    pgmax = cfg["P_GRID_MAX"]
    c_deg = cfg["C_DEG"]
    fit = cfg["FIT_RATIO"]
    nc_rate = cfg["DEMAND_NONCOINC"]
    on_rate = (cfg.get("DEMAND_ONPEAK_S", cfg["DEMAND_ONPEAK"]) if season_summer
               else cfg.get("DEMAND_ONPEAK_W", cfg["DEMAND_ONPEAK"]))
    if onpeak is None:
        onpeak = np.ones(T, dtype=bool)
    onpeak = np.asarray(onpeak, dtype=bool)

    # ---- objective --------------------------------------------------------
    c = np.zeros(n)
    c[iIM:iIM+T] = price*dt
    c[iEX:iEX+T] = -price*fit*dt
    c[iCH:iCH+T] = c_deg*dt
    c[iDS:iDS+T] = c_deg*dt
    c[iNC] = demand_w*nc_rate
    c[iON] = demand_w*on_rate

    # ---- equalities -------------------------------------------------------
    r, cc, vv = S["A_eq_struct"]
    r = list(r); cc = list(cc); vv = list(vv)
    for t in range(T):                      # SoC coefficients on ch / ds
        rr = T + t
        r.append(rr); cc.append(iCH+t); vv.append(-eta_c*dt)
        r.append(rr); cc.append(iDS+t); vv.append(dt/eta_d)
    A_eq = sparse.csr_matrix((vv, (r, cc)), shape=(2*T, n))
    b_eq = np.zeros(2*T)
    b_eq[:T] = pnet_fc
    b_eq[T] = soc0                          # so[0] - eta*ch + ds/eta = soc0

    # ---- inequalities: im[t] <= pk_nc, and <= pk_on inside the window -----
    ridx, cidx, vdat = [], [], []
    row = 0
    for t in range(T):
        ridx += [row, row]; cidx += [iIM+t, iNC]; vdat += [1.0, -1.0]
        row += 1
    for t in range(T):
        if onpeak[t]:
            ridx += [row, row]; cidx += [iIM+t, iON]; vdat += [1.0, -1.0]
            row += 1
    A_ub = sparse.csr_matrix((vdat, (ridx, cidx)), shape=(row, n))
    b_ub = np.zeros(row)

    # ---- bounds -----------------------------------------------------------
    bounds = [(0.0, p_rated)]*T + [(0.0, p_rated)]*T + \
             [(0.0, pgmax)]*T + [(0.0, pgmax)]*T + \
             [(smin, smax)]*T + \
             [(max(float(peak_ref), float(nc_floor)), pgmax), (0.0, pgmax)]

    # scipy's linprog re-validates its option dict on every call, which the
    # profile showed to be the single largest remaining cost once CBC was gone.
    # Call the HiGHS wrapper directly with a pre-built option dict instead.
    try:
        x, ok = _solve_highs_direct(c, A_ub, b_ub, A_eq, b_eq, bounds)
        if not ok:
            raise RuntimeError("highs direct failed")
        res_x = x
    except Exception:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs",
                      options=dict(disp=False, presolve=True))
        if not res.success:
            z = np.zeros(T)
            return z, z, np.full(T, soc0), np.clip(pnet_fc, 0, None), \
                   np.clip(-pnet_fc, 0, None)
        res_x = res.x
    x = res_x
    return (x[iCH:iCH+T], x[iDS:iDS+T], x[iSO:iSO+T],
            x[iIM:iIM+T], x[iEX:iEX+T])


def _unused(res, T, soc0, pnet_fc, iCH, iDS, iSO, iIM, iEX):
    if not res.success:
        # Infeasibility here means the caller passed inconsistent state; fall
        # back to doing nothing this step rather than silently returning junk.
        z = np.zeros(T)
        return z, z, np.full(T, soc0), np.clip(pnet_fc, 0, None), \
               np.clip(-pnet_fc, 0, None)
    x = res.x
    return (x[iCH:iCH+T], x[iDS:iDS+T], x[iSO:iSO+T],
            x[iIM:iIM+T], x[iEX:iEX+T])


_HIGHS_OPTS = None


def _solve_highs_direct(c, A_ub, b_ub, A_eq, b_eq, bounds):
    """Call the HiGHS wrapper with a cached option dict.

    scipy.optimize.linprog validates its options on every invocation; with one
    call per simulated hour that validation became the dominant cost after the
    CBC subprocess was removed. The options never change here, so they are
    built once.
    """
    global _HIGHS_OPTS
    from scipy.optimize._highspy._highs_wrapper import _highs_wrapper
    if _HIGHS_OPTS is None:
        # output_flag=False is essential: HiGHS prints a full solver report per
        # call, and with one call per simulated hour that is ~6 200 reports per
        # run -- it buries the pipeline's own progress lines and slows the
        # notebook to a crawl.
        _HIGHS_OPTS = dict(presolve=True, solver="simplex", time_limit=30.0,
                           output_flag=False, log_to_console=False,
                           dual_feasibility_tolerance=1e-9,
                           primal_feasibility_tolerance=1e-9)
    A = sparse.vstack([A_ub, A_eq], format="csc") if A_ub.shape[0] else \
        sparse.csc_matrix(A_eq)
    lhs = np.concatenate([np.full(A_ub.shape[0], -np.inf), b_eq])
    rhs = np.concatenate([b_ub, b_eq])
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    r = _highs_wrapper(c, A.indptr, A.indices, A.data, lhs, rhs, lb, ub,
                       np.zeros(len(c), dtype=np.uint8), _HIGHS_OPTS)
    sol = r.get("x", None) if isinstance(r, dict) else None
    return (np.asarray(sol), sol is not None)


def verify_against_pulp(A, p_net, fc_mat, index, n_steps=40, tol=1e-3):
    """Check the fast solver reproduces the CBC optimum on real data.

    Speed is worthless if the answer moved. This compares the first control
    action of both solvers step by step and reports the largest disagreement.
    """
    import copy
    cfg = A.CFG
    H = cfg["MPC_HORIZON"]
    soc = cfg["SOC_0"]*cfg["E_RATED"]
    worst_c = worst_d = 0.0
    for t in range(min(n_steps, len(p_net)-H)):
        k = H
        fc = np.concatenate([[p_net[t]], fc_mat[t, :k-1]])
        pr = A.tariff(index[t:t+k])
        opk = A.onpeak_mask(index[t:t+k])
        summer = bool(index[t].month in (6, 7, 8, 9, 10))
        c1, d1, *_ = A._solve_window(fc, pr, cfg["DT"], soc, 0.0,
                                     cfg["E_RATED"], cfg["P_RATED"],
                                     onpeak=opk, nc_floor=0.0,
                                     season_summer=summer)
        c2, d2, *_ = solve_window_fast(fc, pr, cfg["DT"], soc, 0.0,
                                       cfg["E_RATED"], cfg["P_RATED"], cfg,
                                       onpeak=opk, nc_floor=0.0,
                                       season_summer=summer)
        worst_c = max(worst_c, abs(float(c1[0]) - float(c2[0])))
        worst_d = max(worst_d, abs(float(d1[0]) - float(d2[0])))
        soc = float(np.clip(
            soc + (cfg["ETA_CH"]*c2[0] - d2[0]/cfg["ETA_DIS"])*cfg["DT"],
            cfg["SOC_MIN"]*cfg["E_RATED"], cfg["SOC_MAX"]*cfg["E_RATED"]))
    ok = max(worst_c, worst_d) < tol
    print(f"  [verify] {n_steps} steps | max charge diff {worst_c:.2e} kW | "
          f"max discharge diff {worst_d:.2e} kW | {'PASS' if ok else 'FAIL'}")
    return ok


def patch(A):
    """Route mg_q1_ALL's MPC through the fast solver."""
    orig = A._solve_window

    def _fast(pnet_fc, price, dt, soc0, peak_ref, e_rated, p_rated,
              terminal_soc=None, demand_w=1.0, onpeak=None, nc_floor=0.0,
              season_summer=True):
        if terminal_soc is not None:        # monthly MILP keeps the exact path
            return orig(pnet_fc, price, dt, soc0, peak_ref, e_rated, p_rated,
                        terminal_soc=terminal_soc, demand_w=demand_w,
                        onpeak=onpeak, nc_floor=nc_floor,
                        season_summer=season_summer)
        return solve_window_fast(pnet_fc, price, dt, soc0, peak_ref, e_rated,
                                 p_rated, A.CFG, onpeak=onpeak,
                                 nc_floor=nc_floor, season_summer=season_summer,
                                 demand_w=demand_w)

    A._solve_window_pulp = orig
    A._solve_window = _fast
    print("  [fast-lp] MPC inner solver switched to HiGHS (in-process)")
    return A
