"""
mg_config.py -- imports, CFG, and every tunable parameter.

Everything the other modules share lives here. Edit tariff rates, BESS
ratings and run-control switches in this file only.
"""
"""
===============================================================================
 SINGLE-FILE Q1 PIPELINE -- paste this whole thing into ONE Kaggle cell.
 No external module imports. Kaggle: Settings -> Internet ON (for PVGIS).
 Then run:   BUNDLE = main()
===============================================================================
"""
import sys, os, re, json, glob, warnings, itertools, pickle, urllib.request, urllib.parse
import numpy as np
import pandas as pd
from scipy import stats

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")
np.random.seed(42)

ROOT = os.environ.get("MG_INPUT_ROOT", "/kaggle/input")
PVGIS_API = "https://re.jrc.ec.europa.eu/api/v5_2/seriescalc"

_WARNED = set()



# =============================================================================
# SECTION 0 :  CONFIGURATION  (every paper-relevant number lives here)
# =============================================================================
CFG = dict(
    # ---- paths -------------------------------------------------------------
    SOLAR_GEN   = "/kaggle/input/solar-power-generation-data/Plant_1_Generation_Data.csv",
    SOLAR_WX    = "/kaggle/input/solar-power-generation-data/Plant_1_Weather_Sensor_Data.csv",
    LOAD_CSV    = "/kaggle/input/hourly-energy-consumption/AEP_hourly.csv",
    EV_CSV      = "/kaggle/input/ev-charging-dataset/ev_charging.csv",
    OUT_DIR     = "./outputs",

    # ---- temporal ----------------------------------------------------------
    DT          = 1.0,          # h  -- common resolution after resampling
    FREQ        = "1h",   # lowercase: required by pandas >=3, valid in 2.x

    # ---- microgrid sizing (per-unit rescaling of the 3 datasets) -----------
    LOAD_PEAK   = 1000.0,       # kW  base (non-EV) load peak
    PV_CAP      = 600.0,        # kW  PV rated AC capacity  -> 60% penetration
    EV_PEAK     = 300.0,        # kW  aggregated EV charging peak

    # ---- battery energy storage system (BESS) ------------------------------
    E_RATED     = 2500.0,       # kWh  <- knee point of the sizing curve (Fig.15)
    P_RATED     = 750.0,        # kW   (C-rate 0.30). NOTE: oversizing P_RATED
                                #      creates NEW off-peak peaks from charging
                                #      and DEGRADES peak reduction -- a key finding.
    SOC_MIN     = 0.10,
    SOC_MAX     = 0.95,
    SOC_0       = 0.50,
    ETA_CH      = 0.95,
    ETA_DIS     = 0.95,
    BESS_CAPEX  = 250.0,        # $/kWh
    N_CYCLES    = 6000,         # cycles to EoL @ 80% DoD
    DOD_RATED   = 0.80,

    # ---- tariff (industrial ToU + demand charge) ---------------------------
    PRICE_PEAK  = 0.30,         # $/kWh 18:00-22:00
    PRICE_MID   = 0.17,         # $/kWh 07:00-18:00
    PRICE_OFF   = 0.10,         # $/kWh 22:00-07:00
    FIT_RATIO   = 0.50,         # feed-in tariff = FIT_RATIO * import price
    DEMAND_CHG  = 12.0,         # $/kW-month  <-- THE missing term in v1
    P_GRID_MAX  = 1200.0,       # kW  point-of-common-coupling limit

    # ---- MPC ---------------------------------------------------------------
    MPC_HORIZON = 24,           # h
    MPC_STEP    = 1,            # h  (control applied per step)

    # ---- environment -------------------------------------------------------
    CO2_FACTOR  = 0.42,         # kg CO2 / kWh grid import
    PROJECT_LIFE= 10,           # years
    DISCOUNT    = 0.08,
)
os.makedirs(CFG["OUT_DIR"], exist_ok=True)

# derived
CFG["C_DEG"] = CFG["BESS_CAPEX"] / (2 * CFG["N_CYCLES"] * CFG["DOD_RATED"]
                                    * np.sqrt(CFG["ETA_CH"] * CFG["ETA_DIS"]))
print(f"[cfg] battery degradation cost = {CFG['C_DEG']:.4f} $/kWh throughput")




# ==== path / calendar helpers ====


# =============================================================================
# 0.  FILE DISCOVERY
# =============================================================================








# =============================================================================
# 6.  ENTRY POINT
# =============================================================================


# ==== data sources ====








# =============================================================================
# 2.  EV FLEET  --  empirical bootstrap of real session records
# =============================================================================





# =============================================================================
#  SITE / SCENARIO PARAMETERS  (these belong in the paper's system table)
# =============================================================================
CFG.update(dict(
    SITE_LAT=27.0, SITE_LON=79.0, PVGIS_YEAR=2020, TILT=25.0, AZIMUTH=0.0,
    N_EV=300, EV_REGION="New York", SESSIONS_PER_EV_DAY=0.35,
    # ---- run control -------------------------------------------------------
    #  Parallel workers for the sweep studies. DEFAULT 1 (serial). A joblib
    #  child process cannot write to a notebook cell, so with N_JOBS>1 the run
    #  LOOKS FROZEN: it is working, but every progress line is swallowed until
    #  the whole batch returns. Raise this only from a terminal.
    N_JOBS=1,
    #  MPC input forecaster. Trained on grid IMPORT max(P_net,0) by default:
    #  out of sample this beat the net-load target by 3.3 pp of saving, and
    #  import skill -- not net-load skill -- predicts closed-loop value.
    NET_FC_TARGET="import",   # "import" | "net"
    FC_OOS="crossfit",        # "crossfit" | "causal"  (never in-sample)
    FC_FOLDS=5,
    #  Learner for the MPC input head. RF and ET were compared in the real
    #  pipeline and are equivalent (saving 17.26 vs 17.02 %); RF is kept.
    FC_MODEL="RF",
    #  Architectures placed on the threshold curve as an external check. LSTM
    #  is skipped automatically if PyTorch is absent.
    PANEL_MODELS=["ET", "Ridge", "MLP", "LSTM"],
    RUN_PANEL=True,      # ~1 MPC run + one training per architecture
    #  Sweep resolution preset: "full" | "fast" | "draft". See apply_preset().
    PRESET="full",
    SWEEP_STRIDE=1,     # keep at 1: sub-sampling breaks the SoC recursion
    N_HOURS=None,       # None = full year. Set e.g. 24*30 for a fast smoke test.
    RUN_MPC=True,       # the MPC solves one LP per hour (~8784 LPs, 20-45 min)
    RUN_MILP=True,
    LOAD_FEEDER="AEP",
    LOAD_PATH=None, EV_PATH=None, PVGIS_PATH=None,   # explicit overrides
    PV_CAP=1400.0,      # 140 % of base-load peak -> reverse flow actually occurs
    LOAD_PEAK=1000.0,
    EV_PEAK=None,       # None => keep the physical fleet kW, do not rescale
    E_RATED=2500.0, P_RATED=750.0,
))


# =============================================================================
# SECTION 1 :  DATASET  --  UC San Diego Hopkins Parking Structure
# -----------------------------------------------------------------------------
#  Silwal, Mullican, Chen, Ghosh, Dilliott & Kleissl (2021), J. Renewable
#  Sustainable Energy 13(2) 025301.  doi:10.1063/5.0038650
# =============================================================================
CFG_HOPKINS = dict(
    # ---- site -------------------------------------------------------------
    SITE_LAT   = 32.8801,       # UC San Diego, La Jolla
    SITE_LON   = -117.2340,
    TZ_OFFSET  = -8.0,          # PST. Set -7.0 if the file is in local daylight
                                # time; the loader prints a diagnostic.
    FREQ       = "1h",
    DT         = 1.0,

    # ---- BESS: anchored to the real 200 kW / 400 kWh unit installed in the
    #      same UCSD microgrid (Silwal et al. 2021), scaled to this feeder.
    #  Rated from the site's OWN economics (NPV maximum, Fig. 27), NOT anchored
    #  to the 200 kW/400 kWh unit that serves the whole 55 MW campus -- that is
    #  four times too large for a 140 kW feeder and gives NEGATIVE NPV.
    E_RATED    = 150.0,         # kWh
    P_RATED    = 75.0,          # kW  (C-rate 0.5)
    SOC_MIN    = 0.10, SOC_MAX = 0.95, SOC_0 = 0.50,
    ETA_CH     = 0.95, ETA_DIS = 0.95,
    BESS_CAPEX = 250.0, N_CYCLES = 6000, DOD_RATED = 0.80,

    # ---- SDG&E Schedule AL-TOU, SECONDARY voltage --------------------------
    #  SOURCE: W. G. Saxe, Prepared Direct Testimony, Chapter 2 (Customer
    #  Pricing), SDG&E Application 19-07-XXX, 3 July 2019, Tables WS-1..WS-4.
    #  Rates effective 1 June 2019 per SDG&E Advice Letter AL 3377-E.
    #
    #  Energy: Schedule EECC-CPP-D commodity charges (Table WS-4). AL-TOU
    #  recovers its non-commodity costs predominantly through the demand
    #  charges modelled explicitly below, so residual UDC energy components
    #  are omitted; this is conservative for storage value.
    PRICE_ON_S   = 0.12534,   # $/kWh summer on-peak      (Table WS-4)
    PRICE_OFF_S  = 0.10431,   # $/kWh summer off-peak
    PRICE_SOFF_S = 0.08321,   # $/kWh summer super off-peak
    PRICE_ON_W   = 0.11064,   # $/kWh winter on-peak
    PRICE_OFF_W  = 0.09819,   # $/kWh winter off-peak
    PRICE_SOFF_W = 0.08439,   # $/kWh winter super off-peak
    #
    #  On-peak demand = distribution + base transmission (Tables WS-2, WS-3).
    #  NOTE winter distribution on-peak ($16.42) EXCEEDS summer ($14.27), so
    #  the two seasons are nearly equal once transmission is added -- the
    #  common assumption of a much cheaper winter is wrong for this schedule.
    DEMAND_ONPEAK_S = 14.27 + 3.15,   # = 17.42 $/kW-month summer
    DEMAND_ONPEAK_W = 16.42 + 0.65,   # = 17.07 $/kW-month winter
    DEMAND_ONPEAK   = 17.42,          # back-compat default (optimiser)
    #
    #  Non-coincident demand = distribution 9.12 + transmission 15.11 + RS 0.00
    #  billed on max(monthly max, 50 % of annual max) in any 15-min interval.
    DEMAND_NONCOINC = 9.12 + 15.11,   # = 24.23 $/kW-month
    NONCOINC_RATCHET = 0.50,
    #  Non-commodity energy components carried by AL-TOU secondary, derived
    #  from Table WS-3 and the Attachment A rate stack of the same testimony:
    #    base transmission energy (a CREDIT) -0.01466
    #    PPP  +0.01476 | nuclear decomm -0.00003 | CTC +0.00066
    #    LGC  +0.00880 | RS energy +0.00001 | DWR bond +0.00503
    #  Total +0.01457 $/kWh, applied flat to every TOU period. Because it is
    #  flat it raises the energy LEVEL without widening the arbitrage spread,
    #  so it dilutes the relative weight of the demand charges -- and therefore
    #  moves S*. Set to 0.0 to price commodity (EECC) only.
    UDC_ENERGY_ADDER = 0.01457,
    #  Scales every energy price. 1.0 = bundled AL-TOU as documented.
    #  A Direct Access / CCA customer pays market energy plus non-bypassable
    #  charges instead of EECC, which is captured here as a lower multiplier.
    ENERGY_LEVEL = 1.0,
    BASIC_SERVICE_FEE = 186.30,       # $/month, secondary, <= 500 kW
    CPP_CRC = 4.68,                   # $/kW capacity reservation (unused)
    FIT_RATIO  = 0.50,
    P_GRID_MAX = 400.0,       # kW at the PCC

    CO2_FACTOR = 0.24,        # kg/kWh -- CAISO grid, much cleaner than 0.42
    PROJECT_LIFE = 10, DISCOUNT = 0.08,
    MPC_HORIZON = 24, MPC_STEP = 1,

    # ---- analysis windows -------------------------------------------------
    PV_FULL_HISTORY = True,   # use all 4.5 y of PV for the forecaster
    EMS_START = None,         # auto: first timestamp where all three overlap
    EMS_END   = None,
)


# =============================================================================
#  SOLAR GEOMETRY  --  replaces the missing weather channel
# -----------------------------------------------------------------------------
#  The Hopkins files carry no irradiance or temperature. Rather than importing
#  an unrelated weather series, the physical drivers are computed analytically
#  from solar position, which requires nothing but latitude, longitude and the
#  timestamp. The clear-sky index k_t = P_PV / P_clearsky then separates the
#  deterministic astronomical component from the stochastic cloud component --
#  exactly the decomposition a PV forecaster needs.
#
#  METHODS WORDING:
#    "Because the dataset provides no on-site meteorology, exogenous predictors
#     were derived analytically from solar geometry (declination, hour angle,
#     zenith and azimuth after Reda & Andreas) at the site coordinates. A
#     clear-sky reference was fitted empirically as the upper envelope of
#     measured output conditioned on solar elevation and day of year, and the
#     resulting clear-sky index was used as the primary stochastic predictor."
# =============================================================================




# =============================================================================
#  SDG&E AL-TOU TARIFF
# =============================================================================






# =============================================================================
#  LOADER
# =============================================================================




CFG.update(CFG_HOPKINS)
CFG["ROOT"] = ROOT
PV_HISTORY = None








# SECTION 2 :  FEATURE ENGINEERING
# -----------------------------------------------------------------------------
# Fix vs. v1: cyclical encodings, multi-scale lags (1,2,3,24,168), rolling
# statistics, clear-sky index, and cross-domain features (fusion at feature
# level). v1 used only lag-1 -> the model was little more than persistence.
# =============================================================================






FEATURE_SETS = {
    # NOTE: only LAGGED weather is admissible. Using IRRADIATION(t) to predict
    # P_PV(t) is a nowcast, not a forecast -- in operation the optimiser has no
    # access to measured irradiance at the time it must decide. Replace the
    # *_lag1 terms with NWP day-ahead fields when those become available.
    # No on-site meteorology exists in this dataset. Exogenous predictors are
    # ANALYTIC solar-geometry terms (known exactly for any future timestamp, so
    # they are legitimate forecast inputs, unlike measured irradiance) plus the
    # lagged clear-sky index, which carries the stochastic cloud information.
    "P_PV":   lambda c: [x for x in c if x.startswith("P_PV_")
                         or x in ("sun_elev", "sun_zenith", "sun_az",
                                  "cos_zenith", "I0_horiz", "airmass",
                                  "is_day", "P_clearsky")
                         or x.startswith(("k_clear_lag", "hour_", "doy_",
                                          "month"))],
    "P_Load": lambda c: [x for x in c if x.startswith(("P_Load_", "hour_", "dow_",
                         "doy_", "is_weekend", "month", "AMBIENT"))],
    "P_EV":   lambda c: [x for x in c if x.startswith(("P_EV_", "hour_", "dow_",
                         "is_weekend", "doy_", "month"))],
}


# =============================================================================
# SECTION 3 :  MULTI-MODEL FORECAST BENCHMARK  (+ Diebold-Mariano test)
# -----------------------------------------------------------------------------
# Fix vs. v1: (a) a persistence baseline + SKILL SCORE, so R2=0.99 is no longer
# mistaken for skill; (b) several competing learners; (c) blocked walk-forward
# validation instead of a single split; (d) multi-horizon (1..24 h) forecasts
# that are actually consumed by the MPC controller downstream.
# =============================================================================


















# =============================================================================
# SECTION 4 :  DATA FUSION  ->  NET LOAD
# -----------------------------------------------------------------------------
# Two fusion architectures are compared (this is a genuine paper contribution):
#   A) bottom-up  : forecast PV, Load, EV separately, then P_net = L + EV - PV
#   B) direct     : forecast P_net directly from the fused feature space
# Error propagation makes (A) noisier; report both.
# =============================================================================




# =============================================================================
# SECTION 5 :  ENERGY MANAGEMENT STRATEGIES
# -----------------------------------------------------------------------------
#  S0 No storage           (baseline)
#  S1 Rule-based ToU       (the v1 controller, corrected for eta & dt)
#  S2 PSO-tuned rule-based
#  S3 MPC + forecasts      (realistic, closed-loop)   <-- the proposed method
#  S4 MILP perfect foresight (theoretical upper bound)
#  The gap S3->S4 quantifies the *value of forecasting* -> a headline result.
# =============================================================================




# ---------------------------------------------------------------- S1 / S2 ----




# ------------------------------------------------------------- S3 / S4 MILP --








# =============================================================================
# SECTION 6 :  SENSITIVITY, ECONOMICS, UNCERTAINTY
# =============================================================================
























# =============================================================================
# SECTION 7 :  MAIN
# =============================================================================


def _warn_once(key, msg):
    """Print a diagnostic the first time only. Several helpers run inside
    optimiser inner loops and would otherwise emit hundreds of copies."""
    if key not in _WARNED:
        _WARNED.add(key)
        print(msg)

# Explicit export list: `from mg_config import *` otherwise skips every
# underscore-prefixed name, which silently breaks shared helpers such as
# _warn_once and the _WARNED registry they depend on.
__all__ = ['CFG', 'CFG_HOPKINS', 'ExtraTreesRegressor', 'FEATURE_SETS', 'MultiOutputRegressor', 'PVGIS_API', 'PV_HISTORY', 'ROOT', 'RandomForestRegressor', 'Ridge', 'TimeSeriesSplit', '_WARNED', '_warn_once', 'glob', 'itertools', 'json', 'mean_absolute_error', 'mean_squared_error', 'np', 'os', 'pd', 'pickle', 'r2_score', 're', 'stats', 'sys', 'urllib', 'warnings']
