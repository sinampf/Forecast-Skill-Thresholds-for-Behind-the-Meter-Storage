# Revision analyses (Supplementary Tables S1, S4–S8, S13)

These scripts import the core pipeline modules in `../pipeline/` through `harness.py`. Before running them:

- set `MG_BUNDLE` to the path of `results.pkl` produced by `main("full")`;
- set `HOPKINS_DIR` to the folder that holds the three 15-min Hopkins CSV files;
- create an `out/` folder in the working directory.

| Script | Produces | Time (2 cores; — = not recorded) |
|---|---|---|
| `workerA.py` | 8 forecasters × {cross-fitted, causal}, retrained and run through the MPC → Table S4 | ≈ 15 min |
| `workerB.py` | extended controller (terminal SoC, month-split peaks), dense α sweep, clipped / day-shift / AR(1) error families → Tables S5, S7, S8 | ≈ 25 min |
| `analyse.py` | summary numbers → `out/summary.json` | 1 min |
| `boot.py` | monthly moving-block bootstrap → Table S6 | 2 min |
| `q15.py` | reads the 15-min Hopkins CSVs, checks that their hourly means reproduce the bundle, writes `out/net15.pkl` | — |
| `bill15.py` | re-bills every stored trajectory on 15-min intervals → savings, S\*, forecaster panel (Table S5 rows F–G, Table S13a) | — |
| `workerS.py 0`, `workerS.py 1` | sizing sweep (8 sizes, best C-rate), split over two processes | — |
| `econ15.py` | economics by size under 15-min billing → Table S13b | — |
| `boot15.py` | monthly-block bootstrap of the S3–S2 margin under 15-min billing | — |

Supporting modules:

- `harness.py` loads the pipeline and the results bundle.
- `ext.py` holds the extended controller (`mpc_v2`), monthly billing with ratchet variants (`monthly_table`) and the blend matrices. It reproduces `mg_ems.mpc_controller` exactly when `terminal=False, split=False` (identical dispatch, S3 = 25,577.24 USD). Its `monthly_table(..., 'window')` reproduces `mg_ems.evaluate` to the cent for S0–S4.
- `rebill_15min_and_helpers.py` contains stand-alone reference implementations of the same definitions on plain NumPy/pandas objects. Running it performs a smoke test on synthetic data.

Recommended order: `workerA.py`, `workerB.py`, `analyse.py`, `boot.py`, `q15.py`, `bill15.py`, `workerS.py 0` and `workerS.py 1`, `econ15.py`, `boot15.py`.
