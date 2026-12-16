"""
mg_data.py -- Data loading, feature engineering, run-control presets.

Part of the microgrid EMS pipeline. Import through mg_run.py, which wires
the modules together and owns the shared CFG.
"""
from mg_config import *



def _all_csvs(root=ROOT):
    """Enumerate every CSV under `root`.

    Kaggle mounts attached datasets as SYMLINKS under /kaggle/input. os.walk
    does not descend into symlinked directories unless followlinks=True, so a
    naive walk silently reports an empty tree. Belt and braces: walk with
    followlinks AND glob recursively, then de-duplicate by real path.
    """
    seen, out = set(), []
    def _add(p):
        if not p.lower().endswith((".csv", ".tsv")):
            return
        try:
            key = os.path.realpath(p)
        except Exception:
            key = p
        if key not in seen:
            seen.add(key)
            out.append(p)
    try:
        for r, _, fs in os.walk(root, followlinks=True):
            for f in fs:
                _add(os.path.join(r, f))
    except Exception:
        pass
    for pat in ("*.csv", "*/*.csv", "*/*/*.csv", "*/*/*/*.csv",
                "*/*/*/*/*.csv", "**/*.csv"):
        try:
            for p in glob.glob(os.path.join(root, pat), recursive=True):
                _add(p)
        except Exception:
            pass
    return sorted(out)


def find_file(*patterns, root=ROOT, exclude=()):
    """Return the first CSV whose full path matches ALL regex patterns."""
    for p in _all_csvs(root):
        low = p.lower()
        if any(re.search(x.lower(), low) for x in exclude):
            continue
        if all(re.search(pat.lower(), low) for pat in patterns):
            return p
    return None


def list_inputs(root=ROOT):
    """Print every CSV the pipeline can see. Call this when a file is 'missing'."""
    f = _all_csvs(root)
    print(f"  {len(f)} CSV files visible under {root}:")
    for p in f:
        try:
            mb = os.path.getsize(p)/1e6
            print(f"    {mb:7.1f} MB  {p}")
        except Exception:
            print(f"        ?     {p}")
    return f


def _freq(f):
    """pandas >=2.2 deprecated 'H' in favour of 'h'; pandas 3 removed it.
    Normalise so the same script runs on any Kaggle image."""
    from pandas.tseries.frequencies import to_offset
    for cand in (f, str(f).replace("H", "h"), str(f).replace("h", "H")):
        try:
            to_offset(cand)
            return cand
        except Exception:
            continue
    return "1h"


def _align_calendar(src, index):
    """Project an external series onto `index` preserving its (month, dow, hour)
    signature. Declare this explicitly in the Methodology section."""
    src = src.dropna()
    if len(src) == 0:
        raise ValueError("empty series after parsing")
    if src.index.min() <= index.min() and src.index.max() >= index.max():
        out = src.reindex(index.union(src.index)).interpolate().reindex(index)
        if out.notna().mean() > 0.95:
            print("      (direct overlap -- no calendar projection needed)")
            return out.interpolate().bfill().ffill()
    k = pd.DataFrame({"v": src.values}, index=src.index)
    k["m"], k["d"], k["h"] = k.index.month, k.index.dayofweek, k.index.hour
    lut = k.groupby(["m", "d", "h"])["v"].mean()
    resid = k.groupby(["m", "d", "h"])["v"].std().mean()
    t = pd.DataFrame(index=index)
    t["m"], t["d"], t["h"] = index.month, index.dayofweek, index.hour
    out = t.join(lut.rename("v"), on=["m", "d", "h"])["v"]
    if out.isna().mean() > 0.3:                       # sparse -> fall back to (dow,hour)
        lut2 = k.groupby(["d", "h"])["v"].mean()
        out = out.fillna(t.join(lut2.rename("v2"), on=["d", "h"])["v2"])
    out = out.interpolate().bfill().ffill()
    out += np.random.normal(0, 0.15 * (resid if np.isfinite(resid) else 0), len(out))
    print(f"      (calendar projection applied, residual sd={resid:.1f})")
    return out


def read_pvgis_any(path):
    """Read a PVGIS hourly series from either our cache format or the raw CSV
    exported by the PVGIS web tool. Returns None if the file is not PVGIS.

    The web export carries ~10 metadata lines, then a header row beginning with
    'time', then the data block, then a trailer of loss percentages.
    """
    # -- our own cache ---------------------------------------------------
    try:
        d = pd.read_csv(path, index_col=0, parse_dates=True, nrows=5)
        if {"P_PV", "IRRADIATION", "AMBIENT_TEMPERATURE"} <= set(d.columns):
            return pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception:
        pass

    # -- raw PVGIS export -------------------------------------------------
    with open(path, "r", errors="ignore") as f:
        lines = f.readlines()
    hdr = next((i for i, l in enumerate(lines[:60])
                if l.strip().lower().startswith("time,")), None)
    if hdr is None:
        return None
    end = len(lines)
    for i in range(hdr + 2, len(lines)):
        if not lines[i].strip() or not lines[i][:4].isdigit():
            end = i
            break
    from io import StringIO
    d = pd.read_csv(StringIO("".join(lines[hdr:end])))
    d.columns = [c.strip() for c in d.columns]
    if "time" not in d.columns:
        return None

    d["time"] = pd.to_datetime(d["time"], format="%Y%m%d:%H%M", errors="coerce")
    d = d.dropna(subset=["time"]).set_index("time").sort_index()
    d.index = d.index.floor("h")

    gcol = next((c for c in d.columns if c.startswith("G(i)") or c == "G(i)"), None)
    tcol = next((c for c in d.columns if c.startswith("T2m")), None)
    pcol = next((c for c in d.columns if c.strip() == "P"), None)
    if gcol is None or tcol is None:
        return None

    out = pd.DataFrame(index=d.index)
    out["IRRADIATION"] = pd.to_numeric(d[gcol], errors="coerce")
    out["AMBIENT_TEMPERATURE"] = pd.to_numeric(d[tcol], errors="coerce")
    if pcol is not None:
        out["P_PV"] = pd.to_numeric(d[pcol], errors="coerce")
    else:
        # pvcalculation was off -> single-diode-free performance model:
        # P = Pstc * G/1000 * (1 + gamma*(Tcell - 25)), NOCT cell model
        print("  [pvgis] no 'P' column (pvcalculation=0) -> applying "
              "NOCT + temperature-coefficient model")
        g = out["IRRADIATION"].clip(lower=0)
        tc = out["AMBIENT_TEMPERATURE"] + (45.0 - 20.0)/800.0 * g
        out["P_PV"] = (1000.0 * (g/1000.0) * (1 - 0.004*(tc - 25))).clip(lower=0)
    n = len(out.dropna())
    print(f"  [pvgis] parsed PVGIS export: {n} rows, "
          f"{out.index.min().date()} -> {out.index.max().date()}")
    if n < 24*300:
        print(f"  [pvgis] [!] only {n} rows -- expected ~8760 for a full year")
    return out.dropna()


def _finalise_pvgis(df, peakpower_kw):
    """NOCT module-temperature model + scaling to the microgrid PV rating."""
    NOCT = 45.0
    g = df["IRRADIATION"].clip(lower=0)
    df["MODULE_TEMPERATURE"] = (df["AMBIENT_TEMPERATURE"]
                                + (NOCT - 20.0)/800.0 * g)
    ref = np.nanpercentile(df["P_PV"], 99.5)
    df["P_PV"] = (df["P_PV"] * (peakpower_kw / max(ref, 1e-9))).clip(lower=0)
    df["IRRADIATION"] = g / 1000.0                   # -> kW/m2, matches Kaggle
    keep = ["P_PV", "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]
    out = df[keep].dropna()
    print(f"  [pvgis] {len(out)} hourly records, "
          f"{out.index.min().date()} -> {out.index.max().date()}, "
          f"capacity factor {out['P_PV'].mean()/peakpower_kw:.3f}")
    return out


def fetch_pvgis(lat=27.0, lon=79.0, year=2020, peakpower_kw=1.0,
                loss=14.0, tilt=25.0, azimuth=0.0, cache="pvgis_cache.csv",
                timeout=120):
    """Download one calendar year of hourly PV output and meteorology.

    Defaults point at Uttar Pradesh, India -- the region of the Kaggle
    Plant_1 installation -- so the satellite series and the field
    measurements describe the same climate. Change lat/lon for your site.

    METHODS WORDING:
      "Hourly plane-of-array irradiance, ambient temperature and PV output
       were obtained from the PVGIS v5.2 service using the SARAH2 satellite
       database for the year YYYY at (lat, lon). Module temperature was
       derived with the NOCT model. The independently measured Plant_1
       dataset was reserved as an out-of-domain validation set."

    Returns a DataFrame indexed hourly with
        P_PV, IRRADIATION, AMBIENT_TEMPERATURE, MODULE_TEMPERATURE
    """
    # ---- offline path -----------------------------------------------------
    # Accept EITHER our own cache format OR the raw CSV exported from the
    # PVGIS web tool (https://re.jrc.ec.europa.eu/pvg_tools/en/, "Hourly data").
    # Search the working dir AND every attached Kaggle dataset.
    cands = []
    if cache:
        cands.append(cache)
    cands += sorted(glob.glob("*.csv")) \
           + sorted(glob.glob(os.path.join(ROOT, "**", "*.csv"), recursive=True))
    for c in cands:
        if not os.path.exists(c):
            continue
        try:
            df = read_pvgis_any(c)
        except Exception:
            continue
        if df is not None:
            print(f"  [pvgis] loaded offline -> {c}")
            return _finalise_pvgis(df, peakpower_kw)

    import urllib.request, urllib.parse
    q = dict(lat=lat, lon=lon, startyear=year, endyear=year,
             pvcalculation=1, peakpower=1.0, loss=loss, angle=tilt,
             aspect=azimuth, outputformat="json", browser=0)
    url = PVGIS_API + "?" + urllib.parse.urlencode(q)
    print(f"  [pvgis] GET {url}")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            payload = json.loads(r.read().decode())
    except Exception as e:
        raise RuntimeError(
            f"PVGIS request failed: {e}\n"
            "\nFIX A (preferred): Kaggle right sidebar -> Notebook options ->\n"
            "  Internet: On   (needs a phone-verified Kaggle account).\n"
            "\nFIX B (offline): on any machine with internet open\n"
            "  https://re.jrc.ec.europa.eu/pvg_tools/en/  -> 'HOURLY DATA' tab\n"
            f"  -> set lat={lat}, lon={lon}, start={year}, end={year},\n"
            "     tick 'PV power', slope/azimuth as configured -> download csv.\n"
            "  Upload it as a Kaggle Dataset and attach it to this notebook, or\n"
            f"  place it in the working dir. It is auto-detected -- any filename\n"
            "  works. Then re-run.") from e

    rec = pd.DataFrame(payload["outputs"]["hourly"])
    # PVGIS timestamps look like '20200101:0010'
    rec["time"] = pd.to_datetime(rec["time"], format="%Y%m%d:%H%M")
    rec = rec.set_index("time").sort_index()
    rec.index = rec.index.floor("h")

    df = pd.DataFrame(index=rec.index)
    df["P_PV"] = rec["P"].astype(float)              # W per 1 kWp
    df["IRRADIATION"] = rec["G(i)"].astype(float)    # W/m2 plane-of-array
    df["AMBIENT_TEMPERATURE"] = rec["T2m"].astype(float)
    if "WS10m" in rec:
        df["WIND_SPEED"] = rec["WS10m"].astype(float)
    if cache:
        df.to_csv(cache)
        print(f"  [pvgis] cached -> {cache}  ({len(df)} rows)")
    return _finalise_pvgis(df, peakpower_kw)


def load_plant1_validation(gen_path, wx_path, pv_cap, freq="1h"):
    """Kaggle Plant_1 as an INDEPENDENT out-of-domain validation set.

    METHODS WORDING:
      "Model transferability was assessed on 34 days of independently
       measured 15-min SCADA data from a 4 MW utility plant, resampled to
       hourly resolution and normalised to the same rated capacity. No
       Plant_1 sample was used for training or hyper-parameter selection."
    """
    gen = pd.read_csv(gen_path, low_memory=False)
    wx = pd.read_csv(wx_path, low_memory=False)
    gen.columns = [c.strip() for c in gen.columns]
    wx.columns = [c.strip() for c in wx.columns]
    gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], format="mixed", dayfirst=True)
    wx["DATE_TIME"] = pd.to_datetime(wx["DATE_TIME"], format="mixed", dayfirst=True)

    p = gen.groupby("DATE_TIME")["AC_POWER"].sum().resample(freq).mean()
    w = (wx.set_index("DATE_TIME")[["AMBIENT_TEMPERATURE",
                                    "MODULE_TEMPERATURE", "IRRADIATION"]]
           .resample(freq).mean())
    df = pd.concat([p.rename("P_PV"), w], axis=1, join="inner").dropna()
    df["P_PV"] = (df["P_PV"] * (pv_cap/np.nanpercentile(df["P_PV"], 99.5))).clip(lower=0)
    print(f"  [plant1] validation set: {len(df)} hourly records, "
          f"{df.index.min().date()} -> {df.index.max().date()}")
    return df


def extract_sessions(path, region=None, region_col_hint=("city", "country")):
    """Parse the Global-EV-2024 file into a clean session table."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    low = {c: c.lower() for c in df.columns}

    def pick(*pats, exclude=()):
        for p in pats:
            for c, l in low.items():
                if any(re.search(x, l) for x in exclude):
                    continue
                if re.search(p, l):
                    return c
        return None

    tcol = pick(r"charging start", r"start.*time", r"\bstart\b")
    ecol = pick(r"energy.*deliver", r"energy.*consum", r"\benergy\b",
                exclude=("capacity", "battery"))
    endc = pick(r"charging end", r"end.*time", r"\bend\b")
    dcol = pick(r"duration", r"session.*length")
    if tcol is None or ecol is None:
        raise KeyError(f"cannot locate start/energy columns in {list(df.columns)}")

    # Find geographic columns. Do NOT rely on column order: a file with both
    # "Country" and "City" would otherwise filter Country=='New York' and
    # silently return zero rows.
    geos = [c for c in df.columns if any(h in low[c] for h in region_col_hint)]
    if geos:
        if region:
            hit = None
            for c in geos:                       # find the column that HOLDS it
                vals = df[c].astype(str).str.strip().str.lower()
                if (vals == str(region).strip().lower()).any():
                    hit = c
                    break
            if hit is None:
                opts = {c: list(df[c].astype(str).unique()[:8]) for c in geos}
                raise ValueError(
                    f"region '{region}' not found in any of {geos}. "
                    f"Available: {opts}")
            df = df[df[hit].astype(str).str.strip().str.lower()
                    == str(region).strip().lower()]
            print(f"  [sessions] filtered {hit}=='{region}' -> {len(df)} rows")
        else:
            # pick the FINEST granularity available (most distinct values)
            geo = max(geos, key=lambda c: df[c].nunique())
            if df[geo].nunique() > 1:
                top = df[geo].value_counts().index[0]
                df = df[df[geo] == top]
                print(f"  [sessions] no region given; finest geo column is "
                      f"'{geo}', using most-sampled value '{top}' "
                      f"-> {len(df)} rows")

    start = pd.to_datetime(df[tcol], errors="coerce")
    E = pd.to_numeric(df[ecol], errors="coerce")

    if endc is not None:
        D = (pd.to_datetime(df[endc], errors="coerce") - start
             ).dt.total_seconds()/3600.0
        src = "end-time"
    else:
        v = pd.to_numeric(df[dcol], errors="coerce")
        l = str(dcol).lower()
        f = 1/60 if re.search(r"min", l) else (1/3600 if re.search(r"sec", l) else 1.0)
        D, src = v*f, f"{dcol} (x{f:.4g})"
    print(f"  [sessions] start='{tcol}' energy='{ecol}' duration<-{src}")

    out = pd.DataFrame({"hour": start.dt.hour + start.dt.minute/60,
                        "is_weekend": (start.dt.dayofweek >= 5).astype(int),
                        "energy_kwh": E,
                        "duration_h": D.clip(lower=1/12, upper=24)})
    out = out[(out.energy_kwh > 0) & out.energy_kwh.notna()
              & out.duration_h.notna()].reset_index(drop=True)
    print(f"  [sessions] {len(out)} valid sessions retained")
    return out


class EVFleetModel:
    """Turn a sparse session log into a fleet charging profile of any size.

    The Global-EV-2024 file holds ~200 usable sessions for a single city over
    a year -- far too few to aggregate directly into an hourly power series.
    It is instead treated as an EMPIRICAL JOINT DISTRIBUTION over
    (arrival hour, energy delivered, connection duration, rated power).
    Sessions are drawn by bootstrap resampling, which preserves that joint
    structure exactly -- no parametric family is imposed and no correlation
    between energy and duration is destroyed. Daily session counts follow a
    Poisson process whose rate is set by the assumed fleet size, making EV
    penetration an explicit and tunable design parameter.

    METHODS WORDING:
      "EV demand was synthesised with a Monte-Carlo model calibrated on N
       measured charging sessions. Arrival times, delivered energy and
       connection durations were bootstrap-resampled from the empirical joint
       distribution, with weekday/weekend arrival patterns retained. Daily
       arrivals were Poisson-distributed with mean lambda = N_EV * f, where
       N_EV is the fleet size and f the mean daily charging frequency."
    """

    def __init__(self, sessions: pd.DataFrame, seed=42):
        req = {"hour", "energy_kwh", "duration_h"}
        missing = req - set(sessions.columns)
        if missing:
            raise KeyError(f"session frame missing {missing}")
        self.s = sessions.dropna(subset=list(req)).reset_index(drop=True)
        if len(self.s) < 30:
            raise ValueError(f"only {len(self.s)} sessions -- too few to calibrate")
        self.rng = np.random.default_rng(seed)
        self.s["power_kw"] = (self.s["energy_kwh"]
                              / self.s["duration_h"].clip(lower=1/12))
        self.is_we = self.s.get("is_weekend",
                                pd.Series(0, index=self.s.index)).astype(bool)
        print(f"  [evfleet] calibrated on {len(self.s)} sessions | "
              f"energy {self.s.energy_kwh.median():.1f} kWh (median), "
              f"duration {self.s.duration_h.median():.2f} h, "
              f"power {self.s.power_kw.median():.1f} kW")

    def summary(self):
        q = lambda c: self.s[c].quantile([.05, .25, .5, .75, .95]).round(2).to_dict()
        return dict(n=len(self.s), energy_kwh=q("energy_kwh"),
                    duration_h=q("duration_h"), power_kw=q("power_kw"),
                    arrival_hour_mode=int(self.s["hour"].round().mode().iloc[0]))

    def simulate(self, index, n_ev=200, sessions_per_ev_day=0.35,
                 hour_jitter=0.5, weekend_factor=0.85):
        """Generate an hourly aggregate charging profile over `index`."""
        dt_h = 1.0
        prof = pd.Series(0.0, index=index)
        pos = {t: i for i, t in enumerate(index)}
        days = pd.Series(index.normalize().unique())
        lam = n_ev * sessions_per_ev_day
        pool_we = self.s[self.is_we.values]
        pool_wd = self.s[~self.is_we.values]
        n_total = 0

        for day in days:
            we = day.dayofweek >= 5
            rate = lam * (weekend_factor if we else 1.0)
            k = self.rng.poisson(rate)
            if k == 0:
                continue
            pool = pool_we if (we and len(pool_we) >= 20) else \
                   (pool_wd if len(pool_wd) >= 20 else self.s)
            idx = self.rng.integers(0, len(pool), k)
            draw = pool.iloc[idx]
            # kernel jitter on arrival hour so the profile is not a comb
            hrs = (draw["hour"].values
                   + self.rng.normal(0, hour_jitter, k)) % 24
            E = draw["energy_kwh"].values
            D = np.clip(draw["duration_h"].values, 1/12, 24)
            P = E / D
            n_total += k
            starts = day + pd.to_timedelta(hrs, unit="h")
            for s0, p_kw, d_h in zip(starts, P, D):
                t = s0.floor("h")
                remaining = d_h
                frac_first = 1.0 - (s0 - t).total_seconds()/3600.0
                while remaining > 1e-6:
                    i = pos.get(t)
                    share = min(frac_first, remaining)
                    if i is not None:
                        prof.iloc[i] += p_kw * share      # kW averaged over the hour
                    remaining -= share
                    frac_first = 1.0
                    t = t + pd.Timedelta(hours=1)
        print(f"  [evfleet] N_EV={n_ev}: {n_total:,} sessions simulated over "
              f"{len(days)} days ({n_total/len(days):.1f}/day), "
              f"peak {prof.max():.0f} kW, mean {prof.mean():.0f} kW, "
              f"energy {prof.sum()*dt_h/1000:.0f} MWh")
        return prof.rename("P_EV")


def solar_position(index, lat, lon, tz_offset):
    """Vectorised solar declination, hour angle, zenith, azimuth, airmass."""
    doy = index.dayofyear.values.astype(float)
    hour = index.hour.values + index.minute.values/60.0

    # equation of time (Spencer)
    B = 2*np.pi*(doy - 1)/365.0
    eot = 229.18*(0.000075 + 0.001868*np.cos(B) - 0.032077*np.sin(B)
                  - 0.014615*np.cos(2*B) - 0.040849*np.sin(2*B))   # minutes
    # true solar time
    lstm = 15.0*tz_offset
    tst = hour + (4.0*(lon - lstm) + eot)/60.0
    ha = np.radians(15.0*(tst - 12.0))

    dec = np.radians(23.45)*np.sin(2*np.pi*(284 + doy)/365.0)
    phi = np.radians(lat)

    cosz = (np.sin(phi)*np.sin(dec) + np.cos(phi)*np.cos(dec)*np.cos(ha))
    cosz = np.clip(cosz, -1, 1)
    zen = np.arccos(cosz)
    elev = np.pi/2 - zen

    saz = np.arctan2(np.sin(ha),
                     np.cos(ha)*np.sin(phi) - np.tan(dec)*np.cos(phi))

    # extraterrestrial irradiance on a horizontal surface
    e0 = 1 + 0.033*np.cos(2*np.pi*doy/365.0)
    i0h = 1367.0*e0*np.clip(cosz, 0, None)
    # Kasten-Young airmass; guard the fractional power against zenith > 96 deg
    base = np.clip(96.07995 - np.degrees(zen), 1e-3, None)
    am = np.where(cosz > 0.01, 1.0/(cosz + 0.50572*base**-1.6364), 40.0)

    return pd.DataFrame(dict(
        sun_elev=np.degrees(elev), sun_zenith=np.degrees(zen),
        sun_az=np.degrees(saz), cos_zenith=np.clip(cosz, 0, None),
        I0_horiz=i0h, airmass=np.clip(am, 0, 40),
        eq_of_time=eot, is_day=(elev > 0).astype(int)), index=index)


def add_solar_features(df, lat, lon, tz_offset, pv_col="P_PV"):
    sp = solar_position(df.index, lat, lon, tz_offset)
    out = df.join(sp)

    # ---- diagnostic: does astronomical noon line up with observed PV peak? --
    d = out[out["is_day"] == 1]
    if len(d) > 500:
        obs = d.groupby(d.index.hour)[pv_col].mean().idxmax()
        ast = d.groupby(d.index.hour)["cos_zenith"].mean().idxmax()
        print(f"  [solar] observed PV peak hour = {obs}:00, "
              f"astronomical solar noon = {ast}:00")
        if abs(obs - ast) >= 2:
            print(f"  [solar] [!] {abs(obs-ast)} h mismatch -- TZ_OFFSET is "
                  f"probably wrong (try {tz_offset + (obs-ast):+.0f}) or the "
                  f"file uses daylight-saving time.")

    # ---- empirical clear-sky envelope, conditioned on geometry -------------
    # P_cs(elev, doy) approximated by the 97.5th percentile of measured output
    # within each (elevation bin, month) cell -- the "upper envelope" method.
    eb = pd.cut(out["sun_elev"], bins=np.arange(-5, 95, 5))
    key = pd.DataFrame({"e": eb, "m": out.index.month, "p": out[pv_col]})
    env = key.groupby(["e", "m"], observed=True)["p"].quantile(0.975)
    out["P_clearsky"] = key.join(env.rename("cs"), on=["e", "m"])["cs"] \
                           .fillna(0).clip(lower=0)
    out["k_clear"] = np.where(out["P_clearsky"] > 1.0,
                              out[pv_col]/out["P_clearsky"].replace(0, np.nan),
                              0.0)
    out["k_clear"] = out["k_clear"].fillna(0).clip(0, 1.3)
    return out


def _read_hopkins(path, label):
    """Read one Hopkins CSV: DateTime,RealPower at 15 min, US M/D/Y, descending,
    UTF-8 BOM on at least one file, a handful of duplicated DST stamps."""
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    tcol = df.columns[0]
    vcol = df.columns[1]
    t = pd.to_datetime(df[tcol], format="%m/%d/%Y %H:%M", errors="coerce")
    if t.isna().mean() > 0.05:                      # fall back to inference
        t = pd.to_datetime(df[tcol], errors="coerce")
    v = pd.to_numeric(df[vcol], errors="coerce")

    s = pd.Series(v.values, index=t).dropna().sort_index()
    ndup = int(s.index.duplicated().sum())
    if ndup:
        s = s.groupby(level=0).mean()               # average DST collisions
    raw_n = len(s)
    span = (s.index.max() - s.index.min())
    expected = int(span.total_seconds()/900) + 1
    print(f"  [{label:8s}] {raw_n} rows @15min | {s.index.min()} -> "
          f"{s.index.max()} | completeness {100*raw_n/expected:.1f}% "
          f"| dup stamps {ndup}")
    return s.resample("1h").mean()


def build_dataset_hopkins(C):
    import glob, os

    def _find(*keys):
        for p in sorted(glob.glob(os.path.join(C.get("ROOT", "/kaggle/input"),
                                               "**", "*.csv"), recursive=True)):
            low = os.path.basename(p).lower()
            if all(k.lower() in low for k in keys):
                return p
        return None

    p_pv = C.get("PV_PATH") or _find("pv")
    p_ld = C.get("LOAD_PATH") or _find("building")
    p_ev = C.get("EV_PATH") or _find("ev")
    for nm, p in [("PV", p_pv), ("Building", p_ld), ("EV", p_ev)]:
        if p is None:
            raise FileNotFoundError(f"{nm} CSV not found")
        print(f"  {nm:9s} -> {p}")

    pv = _read_hopkins(p_pv, "PV")
    ld = _read_hopkins(p_ld, "Building")
    ev = _read_hopkins(p_ev, "EV")

    # ---- sign conventions --------------------------------------------------
    # PV: positive = generation; the small persistent negative at night is
    # inverter tare (parasitic draw). Split it out so every series is >= 0 and
    # the power balance stays physically exact.
    tare = (-pv).clip(lower=0)
    pv_gen = pv.clip(lower=0)
    print(f"  [signs]  PV tare (night parasitic): mean {tare.mean():.2f} kW, "
          f"max {tare.max():.2f} kW -> folded into building load")
    n_neg_ev = int((ev < -0.05).sum())
    if n_neg_ev:
        print(f"  [signs]  EV negative in {n_neg_ev} h "
              f"(min {ev.min():.2f} kW) -- V2G export or metering artefact. "
              f"Clipped to 0; state this in the paper.")
    ev_pos = ev.clip(lower=0)
    ld_pos = ld.clip(lower=0)

    # ---- overlap window ----------------------------------------------------
    lo = max(pv.index.min(), ld.index.min(), ev.index.min())
    hi = min(pv.index.max(), ld.index.max(), ev.index.max())
    if C.get("EMS_START"): lo = max(lo, pd.Timestamp(C["EMS_START"]))
    if C.get("EMS_END"):   hi = min(hi, pd.Timestamp(C["EMS_END"]))
    print(f"  [window] three-way overlap: {lo} -> {hi} "
          f"({(hi-lo).days} days, {len(pd.date_range(lo,hi,freq='1h'))} hours)")

    ems = pd.DataFrame({
        "P_PV": pv_gen.loc[lo:hi],
        "P_Load": ld_pos.loc[lo:hi].add(tare.loc[lo:hi], fill_value=0),
        "P_EV": ev_pos.loc[lo:hi]}).dropna()
    ems = add_solar_features(ems, C["SITE_LAT"], C["SITE_LON"], C["TZ_OFFSET"])

    # ---- PV-only long history for the forecaster ---------------------------
    pv_hist = None
    if C.get("PV_FULL_HISTORY", True):
        pv_hist = pd.DataFrame({"P_PV": pv_gen}).dropna()
        pv_hist = add_solar_features(pv_hist, C["SITE_LAT"], C["SITE_LON"],
                                     C["TZ_OFFSET"])
        print(f"  [pvhist] {len(pv_hist)} hourly PV records for forecaster "
              f"training: {pv_hist.index.min().date()} -> "
              f"{pv_hist.index.max().date()} "
              f"({(pv_hist.index.max()-pv_hist.index.min()).days/365.25:.1f} y)")

    net = ems["P_Load"] + ems["P_EV"] - ems["P_PV"]
    rev = int((net < 0).sum())
    # Drop a trailing stub month (the window ends 2020-01-01 00:00, which adds
    # one hour of January; it creates a spurious "month 1" in every figure).
    cnt = ems.groupby([ems.index.year, ems.index.month]).size()
    stub = [k for k in cnt.index[-1:] if cnt[k] < 24]
    for (yy, mm) in stub:
        ems = ems[~((ems.index.year == yy) & (ems.index.month == mm))]
    if stub:
        print(f"  [window] dropped trailing stub month {stub} "
              f"({int(cnt[stub[0]])} h)")
    print(f"\n  [ok] EMS window: {len(ems)} hourly records")
    for c in ["P_PV", "P_Load", "P_EV"]:
        print(f"       {c:8s} mean={ems[c].mean():7.2f}  "
              f"p99={np.percentile(ems[c],99):7.2f}  max={ems[c].max():7.2f} kW")
    print(f"       P_net    min={net.min():7.2f}  max={net.max():7.2f} kW  "
          f"| reverse flow {rev} h ({100*rev/len(net):.1f} %)")
    print(f"       PV / load energy ratio = "
          f"{100*ems['P_PV'].sum()/ems['P_Load'].sum():.0f} %")
    print(f"       EV  / load energy ratio = "
          f"{100*ems['P_EV'].sum()/ems['P_Load'].sum():.0f} %")
    # A billing month counts only if it is fully observed. Partial first/last
    # months are excluded from demand charges by demand_charges(), so the
    # number reported here must match what the bill actually uses.
    cnt = ems.groupby([ems.index.year, ems.index.month]).size()
    full = [k for k in cnt.index
            if cnt[k] >= 0.95*24*pd.Period(f"{k[0]}-{k[1]:02d}").days_in_month]
    print(f"       months observed = {len(cnt)} | complete billing months = "
          f"{len(full)} before feature warm-up")
    print("       (the 168-h lag warm-up truncates the first month; the [tariff] "
          "line below reports the months actually billed)")
    return ems, pv_hist


def build_dataset(cfg=None):
    global PV_HISTORY
    C = dict(CFG)
    if cfg: C.update(cfg)
    C.setdefault("ROOT", ROOT)
    ems, PV_HISTORY = build_dataset_hopkins(C)
    return ems


def add_calendar(df):
    i = df.index
    df["hour"], df["dow"], df["month"], df["doy"] = i.hour, i.dayofweek, i.month, i.dayofyear
    df["is_weekend"] = (i.dayofweek >= 5).astype(int)
    for col, per in [("hour", 24), ("dow", 7), ("doy", 365)]:
        df[f"{col}_sin"] = np.sin(2*np.pi*df[col]/per)
        df[f"{col}_cos"] = np.cos(2*np.pi*df[col]/per)
    return df


def add_lags(df, target, lags=(1, 2, 3, 24, 48, 168), rolls=(3, 24, 168)):
    for L in lags:
        df[f"{target}_lag{L}"] = df[target].shift(L)
    for R in rolls:
        df[f"{target}_rmean{R}"] = df[target].shift(1).rolling(R).mean()
        df[f"{target}_rstd{R}"] = df[target].shift(1).rolling(R).std()
    # CRITICAL: the difference must be built from LAGGED values only.
    # df[target].diff(1) == y(t) - y(t-1) leaks y(t) exactly, because
    # y(t) = {target}_lag1 + {target}_diff1  is an exact linear identity.
    df[f"{target}_diff1"] = df[target].shift(1).diff(1)   # = y(t-1) - y(t-2)
    df[f"{target}_diff24"] = df[target].shift(1) - df[target].shift(25)
    return df


def engineer(df):
    df = df.copy()
    df = add_calendar(df)
    # k_clear is computed in add_solar_features(). Only LAGGED values may be
    # used as predictors -- k_clear(t) contains P_PV(t) by construction.
    if "k_clear" in df:
        for L in (1, 2, 24):
            df[f"k_clear_lag{L}"] = df["k_clear"].shift(L)
        df["k_clear_rmean24"] = df["k_clear"].shift(1).rolling(24).mean()
    for t in [c for c in ("P_PV", "P_Load", "P_EV") if c in df]:
        df = add_lags(df, t)
    return df.dropna()


def apply_preset(name=None):
    """Trade sweep RESOLUTION for runtime, never accuracy per point.

    Speed levers that were tested and rejected: a closed-form inner step for the
    MPC (lost 19.7 pp of saving) and time-axis sub-sampling (lost 18.8 pp,
    because the SoC recursion assumes consecutive hours). What remains safe is
    to evaluate FEWER sweep points and to run them in parallel -- every point
    that is computed is computed exactly.

      full   every study at full resolution                (~60 min, 4 cores)
      fast   coarser sweeps, same headline case            (~15 min)
      draft  minimum viable: headline + ablation only      (~4 min)
    """
    name = (name or CFG.get("PRESET", "full")).lower()
    P = {
        "full": dict(RUN_PANEL=True, SKILL_ALPHAS=(0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40,
                                   0.50, 0.60, 0.70, 0.85, 1.00),
                     TARIFF_MULTS=(0.5, 1.0, 2.0),
                     TARIFF_ALPHAS=(0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60),
                     SIZE_E=(25, 50, 75, 100, 150, 200, 300, 400),
                     SIZE_CR=(0.3, 0.5, 0.8),
                     #  MC cost = seeds x draws x sigma levels. At 3x30x4 = 360
                     #  runs this single study was 84 % of the whole pipeline,
                     #  for one figure whose message is the TREND across sigma.
                     #  3 seeds x 3 draws x 4 levels = 36 resolves it fully.
                     MC_SEEDS=(1, 2, 3), MC_DRAWS=3,
                     EXPORT_RATIOS=(0.0, 0.25, 0.50, 1.00),
                     PARETO_W=(0, 2, 5, 10, 20, 50, 100, 200, 500),
                     PSO_SEEDS=(1, 2, 3, 4, 5), RUN_SWEEPS=True),
        "fast": dict(RUN_PANEL=True, SKILL_ALPHAS=(0.0, 0.10, 0.20, 0.30, 0.50, 0.70, 1.00),
                     TARIFF_MULTS=(0.5, 2.0),
                     TARIFF_ALPHAS=(0.0, 0.20, 0.40, 0.60),
                     SIZE_E=(50, 100, 150, 250, 400), SIZE_CR=(0.5,),
                     MC_SEEDS=(1,), MC_DRAWS=4,
                     EXPORT_RATIOS=(0.0, 0.50, 1.00),
                     PARETO_W=(0, 10, 20, 50, 200),
                     PSO_SEEDS=(1, 2, 3), RUN_SWEEPS=True),
        "draft": dict(RUN_PANEL=False, SKILL_ALPHAS=(0.0, 0.25, 0.50, 1.00),
                      TARIFF_MULTS=(1.0,), TARIFF_ALPHAS=(0.0, 0.30, 0.60),
                      SIZE_E=(75, 150, 300), SIZE_CR=(0.5,),
                      MC_SEEDS=(1,), MC_DRAWS=3,
                      EXPORT_RATIOS=(0.0, 1.00), PARETO_W=(0, 20, 100),
                      PSO_SEEDS=(1,), RUN_SWEEPS=False),
    }[name]
    CFG.update(P)
    CFG["PRESET"] = name
    # Count MPC runs per study. The earlier estimate silently omitted the
    # seed x draw x sigma product in the Monte-Carlo, which is why a "full"
    # run took hours longer than advertised.
    n_mc = (len(P["MC_SEEDS"]) * P["MC_DRAWS"] * 4) if P["RUN_SWEEPS"] else 0
    parts = {
        "headline S3": 1,
        "ablation": 5,
        "skill threshold": len(P["SKILL_ALPHAS"]),
        "tariff sensitivity": (len(P["TARIFF_MULTS"])*len(P["TARIFF_ALPHAS"])
                               if P["RUN_SWEEPS"] else 0),
        "export scan": len(P["EXPORT_RATIOS"]) if P["RUN_SWEEPS"] else 0,
        "sizing": (len(P["SIZE_E"])*len(P["SIZE_CR"])) if P["RUN_SWEEPS"] else 0,
        "monte-carlo": n_mc,
        "forecaster panel": (len(CFG.get("PANEL_MODELS", []))
                             if P["RUN_SWEEPS"] and CFG.get("RUN_PANEL", True) else 0),
    }
    n_mpc = sum(parts.values())
    # Measured per closed-loop run on 6 241 steps: 18.6 s with the HiGHS inner
    # solver, 43.8 s with PuLP/CBC. Report whichever is actually in use.
    per = 19.0 if "mg_fast_lp" in sys.modules else 44.0
    sec = n_mpc * per
    print(f"  [preset] '{name}': {n_mpc} MPC runs x {per:.0f} s "
          f"~= {sec/60:.0f} min")
    print("           " + " | ".join(f"{k} {v}" for k, v in parts.items() if v))
    if sec/60 > 45:
        print(f"           [!] {sec/60:.0f} min. Use main('fast') unless this "
              "is the final submission run.")
    return P


