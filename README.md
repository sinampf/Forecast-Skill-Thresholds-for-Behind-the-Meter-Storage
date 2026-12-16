# Forecast-Skill Thresholds for Behind-the-Meter Storage

Code for the paper:

> S. Alizadeh, S. Mohammadpour Farshbaf, K. Shirini and S. Samadi Gharehveran,
> "Forecast-Skill Thresholds for Behind-the-Meter Storage: A Billed-Signal Analysis of a PV-Saturated Campus Feeder" (under review).

The study measures how much forecast skill a model predictive controller (MPC) needs before behind-the-meter battery storage adds value. It also tests whether skill should be measured on the physical net load or on the billed signal (grid import). The analysis uses co-located PV, building-load and EV-charging data from the Hopkins Parking Structure, UC San Diego. Bills follow a stand-alone counterfactual of the 2019 SDG&E Schedule AL-TOU tariff, with demand billed on 15-min intervals.

## Data

The data are public and are not redistributed here. Download the three Hopkins files (`HopkinsParkingPV.csv`, `HopkinsBuilding.csv`, `HopkinsEV.csv`) from the UC San Diego microgrid dataset:

> S. Silwal et al., "Open-source multi-year power generation, consumption, and storage data in a microgrid," *J. Renewable Sustainable Energy* 13, 025301 (2021). https://doi.org/10.1063/5.0038650

The tariff components are listed in Table 3 of the paper.

## Repository structure

| Folder | Content |
|---|---|
| `pipeline/` | Core pipeline. `mg_config.py` (configuration, tariff and system parameters), `mg_data.py` (loading, harmonisation, features, run presets), `mg_forecast.py` (forecasting benchmark and forecaster panel), `mg_ems.py` (tariff model, KPIs and the five dispatch strategies S0–S4), `mg_fast_lp.py` (in-process HiGHS solver), `mg_studies.py` (ablation, skill sweep, sensitivities, sizing, Monte-Carlo), `mg_run.py` (entry point), `mg_figures.py` (all figures). |
| `revision/` | Analyses added during peer review: causal protocol, terminal state of charge, causal ratchet, densified sweep, alternative error families, monthly-block bootstrap and 15-min billing (Supplementary Tables S1, S4–S8 and S13). See `revision/README.md`. |

## Reproducing the results

The reported results were produced on Kaggle (Docker image version 31429, Python 3.12.13, SciPy 1.16.3); see `requirements.txt`.

```bash
pip install -r requirements.txt
cd pipeline
export MG_INPUT_ROOT=/path/to/folder/with/the/three/Hopkins/csv/files   # default: /kaggle/input
python mg_run.py full        # writes outputs/results.pkl and the KPI tables
python mg_figures.py         # draws every figure from outputs/results.pkl
```

Presets: `draft` (sanity check), `fast` (every study at reduced sweep resolution) and `full` (the submission run). On Kaggle, attach a dataset containing the three CSV files and run the same two commands from a notebook cell (`from mg_run import main; BUNDLE = main("full")`).

For the revision analyses, set `MG_BUNDLE` to `pipeline/outputs/results.pkl` and `HOPKINS_DIR` to the folder of the 15-min CSV files, then run the scripts in the order given in `revision/README.md`.

All random seeds are fixed. Every simulation is checked automatically for cost identity, power balance, state-of-charge recursion, operating-envelope violations, strategy ordering and solver equivalence (Supplementary Table S12).
