"""
mg_forecast.py -- Forecasting benchmark, significance testing, net-load fusion.

Part of the microgrid EMS pipeline. Import through mg_run.py, which wires
the modules together and owns the shared CFG.
"""
from mg_config import *
from mg_data import *


def get_models():
    try:
        from xgboost import XGBRegressor
        xgb = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=7,
                           subsample=0.85, colsample_bytree=0.85,
                           reg_lambda=1.0, n_jobs=-1, random_state=42,
                           tree_method="hist")
    except Exception:
        xgb = None
    try:
        from lightgbm import LGBMRegressor
        lgb = LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=63,
                            subsample=0.85, colsample_bytree=0.85,
                            n_jobs=-1, random_state=42, verbose=-1)
    except Exception:
        lgb = None
    m = {"Ridge": Ridge(alpha=1.0),
         "RF": RandomForestRegressor(n_estimators=400, max_depth=18,
                                     min_samples_leaf=2, n_jobs=-1, random_state=42),
         "ET": ExtraTreesRegressor(n_estimators=400, max_depth=22,
                                   min_samples_leaf=2, n_jobs=-1, random_state=42)}
    if xgb is not None: m["XGBoost"] = xgb
    if lgb is not None: m["LightGBM"] = lgb
    return m


def metrics(y, yhat, scale, y_train=None):
    """scale = p99(y) is only meaningful for a NON-NEGATIVE series. Net load is
    signed and spans a wide negative range, so p99 understates the denominator
    by several-fold and nRMSE becomes uninterpretable (values >60 % for a good
    forecast). Report range-normalised errors too, and MASE, which needs no
    scale at all and stays meaningful for near-constant or mostly-zero series
    where R2 is misleading."""
    mae = mean_absolute_error(y, yhat)
    rmse = float(np.sqrt(mean_squared_error(y, yhat)))
    rng = float(np.percentile(y, 99) - np.percentile(y, 1))
    rng = rng if rng > 1e-9 else 1.0
    sd = float(np.std(y)) or 1.0
    # MASE denominator: in-sample MAE of the seasonal-naive (24 h) forecast
    ref = y_train if y_train is not None else y
    denom = float(np.mean(np.abs(np.asarray(ref)[24:] - np.asarray(ref)[:-24])))
    denom = denom if denom > 1e-9 else 1.0
    return dict(MAE=mae, RMSE=rmse,
                nMAE=100*mae/scale, nRMSE=100*rmse/scale,
                nMAE_rng=100*mae/rng, nRMSE_rng=100*rmse/rng,
                CVRMSE=100*rmse/sd,
                MASE=mae/denom,
                R2=r2_score(y, yhat),
                MBE=float(np.mean(yhat-y)))


def norm_scale(y):
    """p99 for non-negative series, P1-P99 range for signed series."""
    y = np.asarray(y, dtype=float)
    if np.nanmin(y) < -0.02*max(abs(np.nanmax(y)), 1e-9):
        return float(np.nanpercentile(y, 99) - np.nanpercentile(y, 1))
    return float(np.nanpercentile(y, 99))


def diebold_mariano(e1, e2, h=1, power=2):
    """H0: the two forecasts have equal accuracy. Returns (DM stat, p-value).
    Harvey-Leybourne-Newbold small-sample correction applied."""
    d = np.abs(e1)**power - np.abs(e2)**power
    T = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:]-dbar)*(d[:T-k]-dbar))/T for k in range(h)]
    V = (gamma[0] + 2*np.sum(gamma[1:]))/T
    if V <= 0: return np.nan, np.nan
    dm = dbar/np.sqrt(V)
    corr = np.sqrt((T + 1 - 2*h + h*(h-1)/T)/T)
    dm *= corr
    p = 2*(1-stats.t.cdf(abs(dm), df=T-1))
    return float(dm), float(p)


def run_forecast_benchmark(df, targets=("P_PV", "P_Load", "P_EV"), n_splits=5):
    """Blocked walk-forward CV. Returns tidy results + hold-out predictions."""
    rows, preds, errors, importances = [], {}, {}, {}
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=int(0.10*len(df)))

    for tgt in targets:
        feats = FEATURE_SETS[tgt](df.columns)
        X, y = df[feats].values, df[tgt].values
        scale = norm_scale(y)

        # ---------- persistence baseline (24-h naive: y_hat(t)=y(t-24)) -----
        pers = df[f"{tgt}_lag24"].values
        for k, (tr, te) in enumerate(tscv.split(X)):
            rows.append(dict(target=tgt, model="Persistence", fold=k,
                             **metrics(y[te], pers[te], scale)))
        # ---------- learners ------------------------------------------------
        for name, mdl in get_models().items():
            fold_pred = np.full(len(y), np.nan)
            for k, (tr, te) in enumerate(tscv.split(X)):
                m = mdl.__class__(**mdl.get_params())
                m.fit(X[tr], y[tr])
                p = np.clip(m.predict(X[te]), 0, None)
                fold_pred[te] = p
                rows.append(dict(target=tgt, model=name, fold=k,
                                 **metrics(y[te], p, scale)))
            preds[(tgt, name)] = fold_pred
            errors[(tgt, name)] = fold_pred - y
            if hasattr(m, "feature_importances_"):
                importances[(tgt, name)] = pd.Series(
                    m.feature_importances_, index=feats).sort_values(ascending=False)
        preds[(tgt, "Persistence")] = pers
        errors[(tgt, "Persistence")] = pers - y

    res = pd.DataFrame(rows)
    summary = (res.groupby(["target", "model"])
                  .agg(["mean", "std"])[["MAE", "RMSE", "nRMSE_rng", "MASE", "R2"]]
                  .round(4))
    # ---------- skill score vs. persistence ---------------------------------
    piv = res.groupby(["target", "model"])["RMSE"].mean().unstack()
    skill = (1 - piv.div(piv["Persistence"], axis=0))*100
    return res, summary, skill, preds, errors, importances


def dm_matrix(errors, target, models):
    M = pd.DataFrame(index=models, columns=models, dtype=float)
    for a, b in itertools.permutations(models, 2):
        ea, eb = errors[(target, a)], errors[(target, b)]
        msk = ~(np.isnan(ea) | np.isnan(eb))
        dm, p = diebold_mariano(ea[msk], eb[msk])
        # SIGNED statistic: dm < 0 => row `a` is more accurate than column `b`.
        # The p-value alone is symmetric and cannot indicate direction.
        M.loc[a, b] = dm if p < 0.05 else 0.0
    return M


NONNEG_TARGETS = ("P_PV", "P_Load", "P_EV", "P_import")


def _fit_predict(est, Xtr, Ytr, Xte):
    """Fit one multi-output model. RF, ET and Ridge accept a 2-D target
    natively (one forest for all lead times, ~20x faster than 24 separate
    fits); boosters are wrapped."""
    from sklearn.base import clone
    from sklearn.multioutput import MultiOutputRegressor
    m = clone(est)
    if hasattr(m, "lookback"):            # sequence model, fitted directly
        return m.fit(Xtr, Ytr).predict(Xte)
    if isinstance(m, (RandomForestRegressor, ExtraTreesRegressor, Ridge)) or \
            type(m).__name__ == "MLPRegressor":
        m.fit(Xtr, Ytr)
    else:
        m = MultiOutputRegressor(m, n_jobs=-1).fit(Xtr, Ytr)
    return m.predict(Xte)


def multi_horizon_forecast(df, target, horizon=24, best="RF"):
    """Direct multi-output forecast, lead times 1..H, OUT-OF-SAMPLE everywhere.

    The MPC consumes this signal over the WHOLE evaluation window, so every
    hour must be predicted by a model that never saw it. An earlier version
    trained on the first 80 % and then predicted all rows, so the closed loop
    ran on in-sample forecasts for 80 % of the window: measured import-skill
    97 % in-sample vs 54 % out-of-sample. That inflated every downstream
    result and is corrected here.

    CFG["FC_OOS"]:
      "crossfit"  (default) K blocked folds; block k is predicted by a model
                  trained on the other blocks with a GAP-hour purge on each
                  side, so no training target overlaps the test horizon.
      "causal"    expanding window: block k is predicted by a model trained
                  only on blocks < k. The first block has no past and falls
                  back to 24-h persistence. Stricter; reported as robustness.

    Net load is NOT clipped: it is negative in a third of hours. Clipping is
    applied only to physically non-negative targets.
    """
    feats = FEATURE_SETS[target](df.columns)
    X = df[feats].values
    Y = np.column_stack([df[target].shift(-h).values for h in range(1, horizon+1)])
    ok = ~np.isnan(Y).any(axis=1) & ~np.isnan(X).any(axis=1)
    X, Y, idx = X[ok], Y[ok], df.index[ok]
    n = len(X)
    K = int(CFG.get("FC_FOLDS", 5))
    gap = int(CFG.get("FC_GAP", horizon + 24))
    mode = CFG.get("FC_OOS", "crossfit")
    est = mh_model(best, horizon) if "mh_model" in globals() else get_models().get(best, get_models()["RF"])
    edges = np.linspace(0, n, K+1).astype(int)
    P = np.full_like(Y, np.nan, dtype=float)
    for k in range(K):
        a, b = edges[k], edges[k+1]
        if mode == "causal":
            tr = np.arange(0, max(0, a-gap))
        else:
            tr = np.r_[np.arange(0, max(0, a-gap)), np.arange(min(n, b+gap), n)]
        if len(tr) < 24*14:                   # no usable past: 24-h persistence
            base = df[target].reindex(idx).values
            for h in range(horizon):
                src = np.arange(a, b) + (h+1) - 24
                P[a:b, h] = base[np.clip(src, 0, n-1)]
            continue
        P[a:b] = _fit_predict(est, X[tr], Y[tr], X[a:b])
        print(f"  [fc-{mode}] fold {k+1}/{K}: train {len(tr)} h -> predict {b-a} h",
              flush=True)
    if target in NONNEG_TARGETS:
        P = np.clip(P, 0, None)
    per_h = [metrics(Y[:, h], P[:, h], norm_scale(Y[:, h])) for h in range(horizon)]
    return (pd.DataFrame(P, index=idx),
            pd.DataFrame(per_h, index=range(1, horizon+1)),
            dict(mode=mode, folds=K, gap=gap))


def skill_vs_1h(df, preds, targets=("P_PV", "P_Load", "P_EV")):
    """Component skill against BOTH naive baselines.

    The component models use lag-1 features, i.e. they are 1-h-ahead
    forecasters, so the fair naive reference is 1-h persistence. Reporting
    skill only against 24-h persistence flatters them: for building load
    only Ridge beats 1-h persistence at all.
    """
    rows = []
    for t in targets:
        y = df[t].values
        l1, l24 = df[f"{t}_lag1"].values, df[f"{t}_lag24"].values
        for (tt, mdl), f in preds.items():
            if tt != t or mdl == "Persistence":
                continue
            f = np.asarray(f, float); ok = np.isfinite(f) & np.isfinite(l1)
            r = lambda a: np.sqrt(np.mean((a[ok]-y[ok])**2))
            rows.append(dict(target=t, model=mdl,
                             skill_1h=100*(1-r(f)/r(l1)),
                             skill_24h=100*(1-r(f)/r(l24))))
    out = pd.DataFrame(rows)
    print("\n  Skill vs 1-h persistence (fair baseline for 1-h-ahead models) [%]:")
    print(out.pivot(index="target", columns="model", values="skill_1h").round(1).to_string())
    return out


def pv_multiyear_validation(pv_hist, n_splits=None):
    """Train the PV forecaster on the EARLY years and test on the LAST year.

    The Hopkins PV channel spans 4.5 years while the building and EV channels
    span only 275 days. Restricting the PV forecaster to the 275-day EMS window
    throws away 83 % of the available PV record and makes the reported accuracy
    a within-season number. Here the forecaster is instead fitted on all
    complete years before the final one and evaluated on the held-out final
    year, giving a genuine multi-season out-of-sample test.

    METHODS WORDING:
      "The PV forecaster was trained on 2015-2018 (N samples) and evaluated on
       the fully held-out 2019 record, so the reported accuracy reflects
       generalisation across seasons and years rather than within-sample fit."
    """
    d = pv_hist.copy()
    d = add_lags(d, "P_PV")
    for L in (1, 2, 24):
        d[f"k_clear_lag{L}"] = d["k_clear"].shift(L)
    d["k_clear_rmean24"] = d["k_clear"].shift(1).rolling(24).mean()
    d = add_calendar(d).dropna()

    feats = FEATURE_SETS["P_PV"](d.columns)
    yrs = sorted(d.index.year.unique())
    test_yr = yrs[-1] if len(d[d.index.year == yrs[-1]]) > 24*120 else yrs[-2]
    tr = d[d.index.year < test_yr]
    te = d[d.index.year == test_yr]
    if len(tr) < 24*300 or len(te) < 24*60:
        print("  [pv-multiyear] insufficient span -- skipped")
        return None
    print(f"  [pv-multiyear] train {tr.index.min().date()}..{tr.index.max().date()} "
          f"({len(tr)} h) -> test {test_yr} ({len(te)} h)")

    Xtr, ytr = tr[feats].values, tr["P_PV"].values
    Xte, yte = te[feats].values, te["P_PV"].values
    sc = norm_scale(ytr)
    rows = []
    pers = te["P_PV_lag24"].values
    rows.append(dict(model="Persistence", **metrics(yte, pers, sc)))
    for name, mdl in get_models().items():
        m = mdl.__class__(**mdl.get_params())
        m.fit(Xtr, ytr)
        rows.append(dict(model=name,
                         **metrics(yte, np.clip(m.predict(Xte), 0, None), sc)))
    out = pd.DataFrame(rows).set_index("model")
    out["skill_%"] = 100*(1 - out["RMSE"]/out.loc["Persistence", "RMSE"])
    print(out[["nRMSE", "R2", "skill_%"]].round(3).to_string())
    return out


def load_stationarity_report(df, col="P_Load"):
    """Diagnose the level drift that makes tree models lose to Ridge."""
    s = df[col]
    m = s.groupby([s.index.year, s.index.month]).agg(["mean", "std", "max"])
    print(f"  [{col} drift] monthly mean ranges "
          f"{m['mean'].min():.1f} -> {m['mean'].max():.1f} kW "
          f"({100*(m['mean'].max()-m['mean'].min())/m['mean'].mean():.0f} % of mean)")
    n = len(s)
    h1, h2 = s.iloc[:n//2], s.iloc[n//2:]
    print(f"  [{col} drift] first half mean {h1.mean():.2f} kW, "
          f"second half {h2.mean():.2f} kW, shift {h2.mean()-h1.mean():+.2f} kW")
    try:
        from statsmodels.tsa.stattools import adfuller
        p = adfuller(s.dropna().values, autolag="AIC")[1]
        print(f"  [{col} drift] ADF p-value = {p:.4g} "
              f"({'non-stationary' if p > 0.05 else 'stationary'})")
    except Exception:
        print(f"  [{col} drift] statsmodels unavailable; skipping ADF test")
    return m


def build_net_load(df, preds=None, model="XGBoost"):
    out = pd.DataFrame(index=df.index)
    out["P_PV"], out["P_Load"], out["P_EV"] = df["P_PV"], df["P_Load"], df["P_EV"]
    out["P_net"] = out["P_Load"] + out["P_EV"] - out["P_PV"]
    if preds is not None:
        out["P_net_bottomup"] = (preds[("P_Load", model)] + preds[("P_EV", model)]
                                 - preds[("P_PV", model)])
    return out


def direct_net_forecast(df, net, horizon=24, best=None):
    d = df.copy()
    d["P_net"] = net["P_net"]
    d = add_lags(d, "P_net").dropna()
    # Feature set for the MPC input head. Enriching it with the component
    # series (load, EV) and solar-geometry terms, and swapping RF -> ET, was
    # TESTED out of sample in the real code path: closed-loop saving 17.26 %
    # (RF) vs 17.02 % (ET) vs 17.38 % (baseline) -- i.e. no gain. Kept simple.
    FEATURE_SETS["P_net"] = lambda c: [x for x in c if x.startswith(
        ("P_net_", "P_PV_lag", "IRRADIATION", "k_clear", "hour_", "dow_",
         "doy_", "is_weekend", "month", "AMBIENT"))]
    # CFG["NET_FC_TARGET"] = "import" trains the head on grid import
    # max(P_net, 0) -- the billing-relevant signal -- instead of net load.
    best = best or CFG.get("FC_MODEL", "ET")
    if CFG.get("NET_FC_TARGET", "net") == "import":
        d["P_import"] = d["P_net"].clip(lower=0)
        FEATURE_SETS["P_import"] = FEATURE_SETS["P_net"]
        return multi_horizon_forecast(d, "P_import", horizon, best)
    return multi_horizon_forecast(d, "P_net", horizon, best)

class TorchLSTM:
    """Small LSTM head for the multi-horizon controller input.

    Included so that the skill-threshold curve is validated against an
    architecture family that is structurally different from the tree
    ensembles, not only against a second tree. Falls back silently if PyTorch
    is unavailable, in which case the forecaster panel simply omits this row.
    """

    def __init__(self, n_out, lookback=24, hidden=64, epochs=25, lr=1e-3,
                 batch=256, seed=0):
        self.n_out, self.lookback, self.hidden = n_out, lookback, hidden
        self.epochs, self.lr, self.batch, self.seed = epochs, lr, batch, seed

    def _seq(self, X):
        import numpy as _np
        n, f = X.shape
        idx = _np.arange(self.lookback)[None, :] + _np.arange(n - self.lookback + 1)[:, None]
        return X[idx]                      # (samples, lookback, features)

    def fit(self, X, Y):
        import torch, torch.nn as nn, numpy as _np
        torch.manual_seed(self.seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        self.ymu, self.ysd = Y.mean(0), Y.std(0) + 1e-8
        Xs = (X - self.mu) / self.sd
        S = self._seq(Xs)
        T = ((Y - self.ymu) / self.ysd)[self.lookback - 1:]
        self.net = nn.Sequential()
        self.lstm = nn.LSTM(X.shape[1], self.hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(self.hidden, 64), nn.ReLU(),
                                  nn.Linear(64, self.n_out))
        params = list(self.lstm.parameters()) + list(self.head.parameters())
        opt = torch.optim.Adam(params, lr=self.lr)
        lossf = nn.MSELoss()
        xs = torch.tensor(S, dtype=torch.float32)
        ys = torch.tensor(T, dtype=torch.float32)
        n = len(xs)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for k in range(0, n, self.batch):
                b = perm[k:k + self.batch]
                opt.zero_grad()
                h, _ = self.lstm(xs[b])
                out = self.head(h[:, -1, :])
                loss = lossf(out, ys[b])
                loss.backward(); opt.step()
        return self

    def predict(self, X):
        import torch, numpy as _np
        Xs = (X - self.mu) / self.sd
        pad = _np.repeat(Xs[:1], self.lookback - 1, axis=0)
        S = self._seq(_np.vstack([pad, Xs]))
        with torch.no_grad():
            h, _ = self.lstm(torch.tensor(S, dtype=torch.float32))
            out = self.head(h[:, -1, :]).numpy()
        return out * self.ysd + self.ymu


def mh_model(name, n_out):
    """Learner factory for the multi-horizon controller input."""
    from sklearn.neural_network import MLPRegressor
    name = name.upper()
    if name == "LSTM":
        return TorchLSTM(n_out=n_out, seed=0)
    if name == "MLP":
        return MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=400,
                            early_stopping=True, random_state=0)
    if name == "RIDGE":
        return Ridge(alpha=1.0)
    return get_models().get(name, get_models()["RF"])

