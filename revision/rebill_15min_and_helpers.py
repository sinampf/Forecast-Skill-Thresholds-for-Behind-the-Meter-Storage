"""
rebill_15min_and_helpers.py — stand-alone reference implementations of the
analyses added during peer review (Supplementary Tables S1 and S4–S8, S13).

The functions operate on plain NumPy / pandas objects and document the
definitions used in the paper:
  1. monthly_bill / rebill_15min    -> causal 50% ratchet (Eq. 11) and billing on
                                       the 15-min record (Table S5 rows F-G, Table S13)
  2. terminal_soc_row               -> terminal state-of-charge constraint (Table S5 row C)
  3. causal_crossfit                -> strictly causal forecasting protocol (Table S4)
  4. skill / crossing / alpha_sweep -> Eqs. (15)-(16), densified sweep and
                                       alternative error families (Tables S7-S8)
  5. monthly_block_bootstrap        -> uncertainty across billing months (Table S6)
  6. influence                      -> influence diagnostics (Table S1)

Running this file performs a smoke test on synthetic data; it does not
reproduce the study. The scripts listed in revision/README.md produce the
reported numbers from the pipeline's results bundle.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Tariff (Table 3, SDG&E AL-TOU secondary, eff. 1 June 2019)
# --------------------------------------------------------------------------
TARIFF = dict(
    energy={  # USD/kWh incl. +0.01457 non-commodity adder
        ("summer", "on"): 0.12534 + 0.01457, ("summer", "off"): 0.10431 + 0.01457,
        ("summer", "sop"): 0.08321 + 0.01457, ("winter", "on"): 0.11064 + 0.01457,
        ("winter", "off"): 0.09819 + 0.01457, ("winter", "sop"): 0.08439 + 0.01457},
    lam_on={"summer": 17.42, "winter": 17.07},   # USD/kW-month
    lam_nc=24.23,                                 # USD/kW-month
    ratchet=0.5, rho=0.5,
)


def season(ts: pd.DatetimeIndex) -> np.ndarray:
    """Summer = 1 June – 31 October (SDG&E)."""
    return np.where((ts.month >= 6) & (ts.month <= 10), "summer", "winter")


def is_on_peak(ts: pd.DatetimeIndex, weekdays_only: bool = True,
               holidays: list | None = None) -> np.ndarray:
    """16:00–21:00 local prevailing time. `ts` MUST be local prevailing time
    (tz-aware 'America/Los_Angeles' converted, or naive local). If the source
    files are UTC-8 all year, convert first:
        ts_local = ts.tz_localize('Etc/GMT+8').tz_convert('America/Los_Angeles')
    The paper applies the window on weekdays, federal holidays included (Section 3.1)."""
    h = ts.hour
    on = (h >= 16) & (h < 21)
    if weekdays_only:
        wd = ts.dayofweek < 5
        if holidays is not None:
            wd &= ~pd.Index(ts.normalize()).isin(pd.to_datetime(holidays))
        on &= wd
    return np.asarray(on)


# --------------------------------------------------------------------------
# 1. Billing with causal ratchet, optional 15-min resolution
# --------------------------------------------------------------------------
def monthly_bill(P_imp: pd.Series, P_exp: pd.Series, price: pd.Series,
                 on_mask: pd.Series, complete_months: list,
                 ratchet_init_kW: float, dt_h: float, tariff=TARIFF) -> pd.DataFrame:
    """Utility bill by calendar month with the CAUSAL 50% ratchet.

    R_m = max monthly demand over the prior 11 billing months; months before the
    window are filled with `ratchet_init_kW` (manuscript: unmanaged max monthly
    demand of the first observed month, identical for all strategies).
    Demand charges are computed only for `complete_months` (Period objects).
    Returns one row per month: energy, export_credit, P_nc_max, R, P_nc_billed,
    P_on, demand, bill, ratchet_binds.
    """
    df = pd.DataFrame({"imp": P_imp, "exp": P_exp, "pi": price, "on": on_mask})
    df["m"] = df.index.to_period("M")
    rows, history = [], []
    for m, g in df.groupby("m"):
        energy = float((g.pi * g.imp).sum() * dt_h)
        credit = float((tariff["rho"] * g.pi * g.exp).sum() * dt_h)
        pmax = float(g.imp.max())
        prev = history[-11:]
        pad = [ratchet_init_kW] * max(0, 11 - len(prev))
        R = max(prev + pad) if (prev + pad) else 0.0
        pnc = max(pmax, tariff["ratchet"] * R)
        pon = float(g.imp[g.on].max()) if g.on.any() else 0.0
        seas = "summer" if 6 <= m.month <= 10 else "winter"
        complete = m in complete_months
        demand = (tariff["lam_nc"] * pnc + tariff["lam_on"][seas] * pon) if complete else 0.0
        rows.append(dict(month=str(m), complete=complete, energy=energy, export_credit=credit,
                         P_nc_max=pmax, R=R, P_nc_billed=pnc, P_on=pon, demand=demand,
                         bill=energy - credit + demand,
                         ratchet_binds=complete and tariff["ratchet"] * R > pmax))
        history.append(pmax)
    return pd.DataFrame(rows).set_index("month")


def rebill_15min(net15: pd.Series, P_c_h: pd.Series, P_d_h: pd.Series, **kw) -> pd.DataFrame:
    """Table S5 row D. Re-bill an HOURLY dispatch on the 15-min net-load record,
    holding battery power constant within each hour (P_c, P_d indexed hourly).
    Import/export are formed per 15-min interval; exports are NOT netted
    against imports for demand (SDG&E Rule 1)."""
    pc = P_c_h.reindex(net15.index, method="ffill")
    pd_ = P_d_h.reindex(net15.index, method="ffill")
    pg = net15 + pc - pd_
    imp, exp = pg.clip(lower=0), (-pg).clip(lower=0)
    s = season(net15.index)
    tou = kw.pop("tou_period_fn")(net15.index)     # returns 'on'/'off'/'sop' per stamp
    price = pd.Series([TARIFF["energy"][(a, b)] for a, b in zip(s, tou)], index=net15.index)
    on = pd.Series(tou == "on", index=net15.index)
    return monthly_bill(imp, exp, price, on, dt_h=0.25, **kw)


# --------------------------------------------------------------------------
# 2. Terminal SoC constraint for the horizon LP (scipy linprog / HiGHS)
# --------------------------------------------------------------------------
def terminal_soc_row(H: int, n_var: int, idx_E_last: int, E_term: float):
    """Return (A_ub_row, b_ub) implementing  E(t+H|t) >= E_term  as
    -E_last <= -E_term. Append to A_ub/b_ub of each horizon problem.
    If the LP keeps E as a variable for k=1..H, idx_E_last is its column.
    If E is eliminated, express E_last = E0 + sum_k (eta_c Pc_k - Pd_k/eta_d) dt
    and pass the corresponding coefficient row instead."""
    row = np.zeros(n_var)
    row[idx_E_last] = -1.0
    return row, -E_term


# --------------------------------------------------------------------------
# 3. Causal (forward-only) cross-fitting
# --------------------------------------------------------------------------
def causal_crossfit(X: np.ndarray, Y: np.ndarray, make_model, K: int = 5,
                    purge: int = 48, naive24: np.ndarray | None = None) -> np.ndarray:
    """Table S4. Block k is predicted by a model trained ONLY on blocks < k,
    with `purge` hours removed at the end of the training data. Block 0 falls
    back to 24-h persistence (`naive24`, same shape as Y) — report results both
    including and excluding block 0."""
    n = len(X)
    edges = np.linspace(0, n, K + 1).astype(int)
    out = np.full_like(Y, np.nan, dtype=float)
    for k in range(K):
        a, b = edges[k], edges[k + 1]
        if k == 0:
            if naive24 is not None:
                out[a:b] = naive24[a:b]
            continue
        tr_end = max(0, a - purge)
        m = make_model()
        m.fit(X[:tr_end], Y[:tr_end])
        out[a:b] = m.predict(X[a:b])
    return out


# --------------------------------------------------------------------------
# 4. Skill metrics, thresholds, dense alpha sweep
# --------------------------------------------------------------------------
def skill(F: np.ndarray, truth: np.ndarray, naive: np.ndarray, billed: bool) -> float:
    """Eq. (15). Norms over all hours and lead times."""
    if billed:
        F, naive, truth = np.maximum(F, 0), np.maximum(naive, 0), np.maximum(truth, 0)
    return 100 * (1 - np.linalg.norm(F - truth) / np.linalg.norm(naive - truth))


def crossing(S: np.ndarray, V: np.ndarray, target: float = 0.0) -> float:
    """Eq. (16) generalised: skill at which saving V reaches `target`
    (0 -> S*, V_S1 -> S*_S1, V_S2 -> S*_S2). Uses the LAST bracketing pair."""
    S, V = np.asarray(S), np.asarray(V)
    o = np.argsort(S); S, V = S[o], V[o]
    j = np.where((V[:-1] < target) & (V[1:] >= target))[0]
    if len(j) == 0:
        return np.nan
    j = j[-1]
    return S[j] + (target - V[j]) / (V[j + 1] - V[j]) * (S[j + 1] - S[j])


DENSE_ALPHAS = np.r_[0, .05, .10, .15, .20, np.arange(.21, .30, .01), .30, .40, .50, .60,
                     .70, .725, .75, .775, .80, .825, .85, 1.0]


def alpha_sweep(run_closed_loop, P_true_mat, naive_mat, cfg, S0_cost,
                alphas=DENSE_ALPHAS, family="scaled", clip_input=False, rng=None):
    """Table S7 (family='scaled', clip_input False/True) and Table S8
    (family='dayshift' or 'ar1'). Returns a DataFrame with alpha, S_net, S_imp,
    saving. Matched-RMSE families keep the RMSE of the scaled family at each alpha.
    """
    rng = rng or np.random.default_rng(0)
    E0 = naive_mat - P_true_mat                           # persistence error
    rows = []
    for a in alphas:
        if family == "scaled":
            err = (1 - a) * E0
        elif family == "dayshift":
            sh = 24 * rng.integers(1, 30)                 # whole days
            err = (1 - a) * np.roll(E0, sh, axis=0)
        elif family == "ar1":
            e = E0.ravel()
            phi = np.corrcoef(e[:-1], e[1:])[0, 1]
            z = np.empty_like(e); z[0] = rng.normal()
            for i in range(1, len(e)):
                z[i] = phi * z[i - 1] + np.sqrt(1 - phi ** 2) * rng.normal()
            err = (1 - a) * (z / z.std() * e.std()).reshape(E0.shape)
        else:
            raise ValueError(family)
        F = P_true_mat + err
        Fin = np.maximum(F, 0) if clip_input else F
        res = run_closed_loop(Fin, cfg)
        rows.append(dict(alpha=a, S_net=skill(F, P_true_mat, naive_mat, False),
                         S_imp=skill(F, P_true_mat, naive_mat, True),
                         saving=100 * (1 - res["cost"] / S0_cost)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 5. Monthly moving-block bootstrap
# --------------------------------------------------------------------------
def monthly_block_bootstrap(bills: pd.DataFrame, sq_err_imp: pd.DataFrame,
                            sq_err_naive: pd.DataFrame, block: int = 2,
                            B: int = 2000, seed: int = 1) -> dict:
    """Table S6.
    bills          : index = complete months, columns = 'S0','S1','S2','S3', and one
                     column per forecaster (e.g. 'RF-imp', ..., 'MLP-net'); total cost.
    sq_err_imp     : same months x forecasters, sum of squared IMPORT errors
                     (max(F,0)-P_imp)^2 over all hours and lead times of the month.
    sq_err_naive   : months x 1 column 'naive' (same, for 24-h persistence).
    Moving blocks of `block` consecutive months are drawn with replacement
    (block=1 gives the ordinary monthly bootstrap; report both).
    Returns percentile 95% intervals.
    """
    rng = np.random.default_rng(seed)
    M = len(bills); fc = [c for c in bills.columns if c not in ("S0", "S1", "S2", "S3", "S4")]
    starts = np.arange(M - block + 1)
    stats = {k: [] for k in ["save_S3", "save_S2", "margin_S3_S2", "r_imp", "mae_gap"]}
    for _ in range(B):
        idx = np.concatenate([np.arange(s, s + block) for s in
                              rng.choice(starts, int(np.ceil(M / block)))])[:M]
        b = bills.iloc[idx].sum(); se = sq_err_imp.iloc[idx].sum(); sn = sq_err_naive.iloc[idx].sum().iloc[0]
        sav = lambda c: 100 * (1 - b[c] / b["S0"])
        stats["save_S3"].append(sav("S3")); stats["save_S2"].append(sav("S2"))
        stats["margin_S3_S2"].append(sav("S3") - sav("S2"))
        s_imp = np.array([100 * (1 - np.sqrt(se[c] / sn)) for c in fc])
        v = np.array([sav(c) for c in fc])
        stats["r_imp"].append(np.corrcoef(s_imp, v)[0, 1])
    q = lambda x: tuple(np.nanpercentile(x, [2.5, 50, 97.5]).round(3))
    return {k: q(v) for k, v in stats.items() if v}
    # S* interval: rerun alpha_sweep's monthly bills and apply crossing() per draw.


# --------------------------------------------------------------------------
# 6. Influence diagnostics for Table 13 (already computed; reproduced here)
# --------------------------------------------------------------------------
def influence(skill_imp, saving):
    from scipy import stats
    x, y = np.asarray(skill_imp, float), np.asarray(saving, float)
    X = np.c_[np.ones_like(x), x]
    b = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ b
    h = np.diag(X @ np.linalg.inv(X.T @ X) @ X.T); p = 2; s2 = res @ res / (len(x) - p)
    cook = res ** 2 / (p * s2) * h / (1 - h) ** 2
    loo = [stats.pearsonr(np.delete(x, i), np.delete(y, i)) for i in range(len(x))]
    return pd.DataFrame({"leverage": h, "cook": cook,
                         "r_without": [r.statistic for r in loo],
                         "p_without": [r.pvalue for r in loo]})


if __name__ == "__main__":
    # Smoke test on synthetic data (does not reproduce the study).
    imp = [74.31, 74.89, 63.21, 71.93, 70.87, 72.19, 26.81, 63.58]
    sav = [17.38, 16.99, 15.77, 17.64, 14.10, 14.02, -11.30, 11.24]
    print(influence(imp, sav).round(3))
    S = [0, 7.25, 13.56, 18.75, 22.64, 27.48, 30.82, 33.94, 37.54, 42.85, 65.29, 100]
    V = [-5.06, -2.62, -1.13, -.95, -.71, .80, 1.65, 2.34, 4.31, 8.16, 17.91, 26.84]
    print("S* =", round(crossing(S, V), 2), " S*_S1 =", round(crossing(S, V, 13.63), 2),
          " S*_S2 =", round(crossing(S, V, 16.85), 2))
    idx = pd.date_range("2019-05-01", "2019-12-31 23:00", freq="h")
    rng = np.random.default_rng(0)
    imp_ = pd.Series(np.clip(rng.normal(40, 15, len(idx)), 0, None), idx)
    exp_ = pd.Series(np.clip(rng.normal(-10, 30, len(idx)), 0, None), idx)
    pri = pd.Series(0.12, idx); on = pd.Series(is_on_peak(idx), idx)
    cm = list(pd.period_range("2019-05", "2019-12", freq="M"))
    print(monthly_bill(imp_, exp_, pri, on, cm, ratchet_init_kW=77.5, dt_h=1.0)[["P_nc_max", "R", "P_nc_billed", "ratchet_binds"]].head(3))
    months = [str(m) for m in cm]
    bills = pd.DataFrame({c: rng.normal(3500 - 300 * i, 50, 8) for i, c in enumerate(["S0", "S1", "S2", "S3"])}, index=months)
    for j, c in enumerate(["A", "B", "C", "D"]):
        bills[c] = rng.normal(3000 + 50 * j, 60, 8)
    se = pd.DataFrame({c: rng.uniform(1, 3, 8) for c in "ABCD"}, index=months)
    sn = pd.DataFrame({"naive": rng.uniform(4, 6, 8)}, index=months)
    print(monthly_block_bootstrap(bills, se, sn, B=300))
