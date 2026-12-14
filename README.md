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
| `pipeline/` | Core pipeline: configuration, data preparation, forecasting, energy management (S0–S4), fast in-process LP and the sweep studies (`mg_config.py`, `mg_data.py`, `mg_forecast.py`, `mg_ems.py`, `mg_fast_lp.py`, `mg_studies.py`). Running `main("full")` produces the results bundle `results.pkl`. |
| `revision/` | Analyses added during peer review: causal protocol, terminal state of charge, causal ratchet, densified sweep, alternative error families, monthly-block bootstrap and 15-min billing (Supplementary Tables S1, S4–S8 and S13). See `revision/README.md`. |

## Reproducing the results

1. Create a Python environment and install the dependencies in `requirements.txt`.
2. Run the pipeline to produce `results.pkl`. The headline case takes about 4 minutes and all sweeps take about 33 minutes on a single core.
3. For the revision analyses, set `MG_BUNDLE` to the path of `results.pkl` and `HOPKINS_DIR` to the folder of the 15-min CSV files. Then run the scripts in the order given in `revision/README.md`.

All random seeds are fixed. Every simulation is checked automatically for cost identity, power balance, state-of-charge recursion, operating-envelope violations, strategy ordering and solver equivalence (Supplementary Table S12).
