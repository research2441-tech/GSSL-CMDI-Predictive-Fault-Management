# GSSL–CMDI: Energy-Efficient Predictive Fault Management for Renewable-Integrated Smart Grids

Reproduction code for the manuscript *"Energy Efficient Predictive Fault Management Using Graph State Space Learning and Constrained Multi-Agent Decision Intelligence for Renewable-Integrated Smart Grids."*

The repository contains the complete computational pipeline:

- the test network and fault model
- **Graph State Space Learning (GSSL)**: dynamic-graph construction, latent-state transition and future-state prediction (Eqs. 1, 4, 5, 7–9)
- **Constrained Multi-Agent Decision Intelligence (CMDI)**: agent action sets, constrained joint selection and the fallback rule (Eqs. 2, 3, 6)
- every benchmark and ablation
- the statistical evaluation, the sensitivity study, the DC fault current limiter (DC-FCL) assessment, the real-time timing analysis and the regeneration of all result figures

Every numerical value used by the code is declared in `config.yaml`. Every formula is listed with its code location in `EQUATIONS.md`.

---

## Repository contents

| File | Purpose |
|---|---|
| `config.yaml` | All parameters: network data, resource ratings, operating limits, fault catalogue, GSSL/CMDI settings, cost weights and reference values, benchmark settings, sensitivity ranges, DC-FCL and HIL timing |
| `grid_model.py` | Modified IEEE 33-bus feeder with PV, BESS, controllable loads and grid-interface converter; radial power flow, sequence-network fault model, load recovery dynamics, LVRT, SoC evolution, DC-FCL |
| `graph_builder.py` | Dynamic graph: 42 nodes, 41 edges, node features (Eq. 1), dynamic edge weights, normalised adjacency (Eq. 8), fault-state index (Eq. 9) |
| `gssl_model.py` | GSSL model (Eqs. 4–5), training loss (Eq. 7), data split, training with early stopping, accuracy evaluation; LSTM and window-GCN reference predictors trained with the identical protocol |
| `cmdi_controller.py` | CMDI: agent action ranges, resolution and candidate sets, linearised sensitivities, objective terms (Eqs. 2a–2f), constraint screening (Eq. 3), exact discrete solution of Eq. 6, minimum-violation fallback, event-triggered re-optimisation |
| `benchmarks.py` | Base case, threshold control, LSTM predictive control, GNN predictive control, centralised DRL (branching dueling DQN), ablations and the dense reference configuration |
| `efficiency_accounting.py` | Communication-event counting, computational-energy measurement, analytic complexity (operation counts) |
| `metrics.py` | Success criterion, metric formulas, Wilson and bootstrap confidence intervals, McNemar and Wilcoxon tests with Holm correction |
| `episode_runner.py` | Closed-loop trial: plant → sensors → communication → controller → commands, with measurement latency |
| `run_all.py` | Full pipeline: training, evaluation, statistics, then the extra studies and figures |
| `sensitivity_analysis.py` | One-factor-at-a-time study of renewable output, load, fault resistance and fault duration, plus combined scenarios R1–R4 (Table 10) |
| `fcl_assessment.py` | Effect of a DC-link fault current limiter on fault current, voltage recovery and controller coordination |
| `hil_timing.py` | End-to-end control-time assessment: OPAL-RT log analysis and a UDP software-in-the-loop timing harness |
| `make_figures.py` | Regenerates Figs. 8–14 (and S1–S2) from the saved result files, with numerical time axes in seconds and fixed per-quantity axis limits |
| `EQUATIONS.md` | Equations (1)–(10) and evaluation formulas (S1)–(S9), with numerical values and code locations |

## Quick start

```bash
pip install -r requirements.txt
python run_all.py --quick        # functional check, reduced scenario set (~15-25 min on 2 CPU cores)
python run_all.py                # full study (540 evaluation trials per method)
```

Individual stages:

```bash
python run_all.py --only train   # predictors + DRL
python run_all.py --only eval    # closed-loop evaluation + statistics
python sensitivity_analysis.py   # Table 10
python fcl_assessment.py         # DC-FCL assessment
python hil_timing.py --log results/opalrt_timing_log.csv   # laboratory timing records
python make_figures.py           # figures from saved results
```

All outputs are written to `results/`. The configuration actually used is saved as `results/config_used.yaml`.

---

## Where each review comment is addressed

### Editor

| Comment | Evidence produced by the code |
|---|---|
| 1. Success criterion, trial counts, CI; metric formulas, reference values, uncertainty; absolute energy and messages; complexity vs energy | `metrics.py` (criterion C1–C3, Eq. 10, S1–S6); `table6_electrical_performance.csv` (successes / trials, Wilson 95 % CI, absolute values, improvements with bootstrap CI); `reference_values.csv`; `table7_energy_communication.csv` (J per trial, mJ per interval, messages per trial, uplink/downlink); `table12_complexity.csv` (operation counts, reported separately) |
| 2. Figs. 8 and 10 from original data; time scales in Figs. 9, 12, 14; OPAL-RT model, controller hardware, time step; timing records vs deadline | `make_figures.py` + `figXX_data.csv`; `hil_platform.csv`; `timing_records_sil.csv`, `timing_summary_sil.csv`; `timing_summary_opalrt.csv` from the laboratory export |
| 3. GSSL graph construction and update, parameter estimation, dimensions, loss, optimiser, split, horizon; CMDI ranges, resolution, candidate-set size, numerical solution, empty-set action | `graph_builder.py`, `gssl_model.py`, `table3_gssl_configuration.csv`, `predictor_accuracy.csv`, `training_history.csv`, `data_split.json`; `cmdi_controller.py`, `config.yaml → cmdi`, `EQUATIONS.md (6)`; fallback events per trial in `all_methods_summary.csv` |
| 4. Formula, reference value and weight of each cost term; power balance, SoC, numerical limits; Eq. (7) restored; equation citations | `EQUATIONS.md (2a)–(2f), (3a)–(3d), (7)`; `cmdi_controller.py → Objective`; `config.yaml → objective, limits` |
| 5. Topology, capacities, fault type / location / resistance / duration; Table 10 ranges; individual effects; DC-FCL | `config.yaml → network, resources, faults`; `table10_sensitivity.csv`, `table10_sensitivity_slopes.csv`, `table10_combined_definitions.csv`; `fcl_assessment.csv` |
| 6. Benchmarks cited, implemented and compared under the same conditions | `benchmarks.py` (header lists the implementation, the reference numbers of the manuscript and the settings); identical scenarios, seeds, limits and latency for all methods; `significance_tests.csv` |

### Reviewer 3

| No. | Evidence |
|---|---|
| 1 | `fig08_operational_response.png`, `fig10_fault_management_performance.png` regenerated from `trials.csv` / traces; time axes in seconds in Figs. 9, 12, 14 |
| 2 | Success criterion C1–C3, `n_success / n_trials`, Wilson CI, improvement formula (S6) with reference values and bootstrap CI |
| 3 | GSSL: 42 nodes, 41 edges, 13 input features, latent dimension 32, τ = 100 ms, masked MSE + BCE loss, AdamW, 70/15/15 trial-level split, early stopping |
| 4 | CMDI: 20 × 27 × 5 × 7 = 18 900 joint candidates, agent pre-screening, exact discrete arg-min, minimum-violation fallback |
| 5 | Objective terms (2a)–(2f) with reference values and weights; power balance (3a)–(3b), SoC (3c), limits (3d) |
| 6 | Modified IEEE 33-bus feeder, 12.66 kV, 3.715 MW / 2.3 Mvar, PV 1.0 + 0.8 + 1.0 MWp, BESS 2 × 0.5 MW / 1.0 MWh, GIC 1 Mvar; ten faults F01–F10 (3LG, LL, SLG, LLG; buses 3–33; 0.1–10 Ω; 100–300 ms) |
| 7 | Benchmarks re-implemented with stated settings, identical plant, scenarios, action ranges, limits, noise and latency |
| 8 | `hil_timing.py`: stage-wise times T_io, T_acq, T_up, T_gssl, T_cmdi, T_down against the 20 ms deadline; raw per-cycle records |
| 9 | Absolute computational energy (J) and message counts for every method and for the dense reference R0; complexity in a separate table |
| 10 | Numerical ranges, one-at-a-time effects with CIs and slopes, combined scenarios R1–R4 |
| 11 | DC-FCL configurations A–E: converter current, fault-interval branch loading, recovery time, voltage deficit, fallback events, capability-aware vs capability-unaware coordination |
| 12 | Benchmark descriptions in `benchmarks.py`; the ablations isolate the GSSL and CMDI contributions |
| 13 | `EQUATIONS.md` table of Eqs. (1)–(10) with manuscript sections |

---

## Test system

| Item | Value |
|---|---|
| Feeder | IEEE 33-bus radial (Baran & Wu), 12.66 kV, 32 branches, total load 3.715 MW / 2.300 Mvar |
| Substation | 10 MVA, 6 %, X/R = 10; OLTC secondary voltage 1.05 p.u. |
| Ampacity | 400 A (branches 1–4), 300 A (5–9), 250 A (6–30 lateral), 200 A (3–25 lateral), 150 A (remaining laterals and feeder end) |
| PV | buses 18, 25, 33: 1.0 / 0.8 / 1.0 MWp, inverter 1.1 p.u. S, current limit 1.2 p.u., LVRT envelope |
| BESS | buses 18, 33: 0.5 MW / 1.0 MWh each, η = 0.95, SoC 0.1–0.9 |
| Controllable loads | buses 24, 25, 30, curtailment up to 20 % |
| Grid-interface converter | bus 1, ±1 Mvar (−0.5 to 1.0 commanded) |
| Load dynamics | exponential-recovery (Karlsson–Hill), T_p = 0.6 s, T_q = 0.8 s |
| Control interval | 20 ms; measurement latency 40 ms; episode 8 s; fault at 3.0 s |

| Fault | Type | Bus | R_f (Ω) | Duration (ms) |
|---|---|---|---|---|
| F01 | 3LG | 6 | 0.5 | 160 |
| F02 | SLG | 9 | 2.0 | 200 |
| F03 | LL | 14 | 1.0 | 120 |
| F04 | LLG | 18 | 0.5 | 160 |
| F05 | 3LG | 22 | 1.0 | 200 |
| F06 | SLG | 25 | 5.0 | 300 |
| F07 | LLG | 28 | 1.0 | 160 |
| F08 | 3LG | 30 | 0.1 | 120 |
| F09 | SLG | 33 | 10.0 | 300 |
| F10 | LL | 3 | 0.5 | 100 |

Evaluation set: 10 faults × 3 renewable levels (0.2, 0.5, 0.8) × 3 load levels (0.9, 1.1, 1.3) × 6 profile seeds = **540 trials per method**. Evaluation seeds come from a range disjoint from the predictor training seeds.

## Methods compared

| Method | Predictor | Decision | Communication | Manuscript refs. |
|---|---|---|---|---|
| Base case | – | none | – | – |
| Threshold control (ablation reference) | – | FRT rules | periodic | [1], [17] |
| LSTM predictive control | LSTM (64) | centralised, soft penalty | periodic | [5], [13] |
| GNN predictive control | window GCN (W = 5, static graph) | centralised, soft penalty | periodic | [18], [43] |
| Centralised DRL | – | branching dueling DQN | periodic | [6], [15] |
| Without GSSL | persistence | CMDI | event-triggered | ablation |
| Without CMDI | GSSL | independent agents | periodic | ablation |
| Dense reference R0 | window GCN (W = 10) | CMDI every interval | periodic | Table 7 reference |
| **Proposed GSSL–CMDI** | GSSL | CMDI, event-triggered | event-triggered | – |

All methods share:

- the plant, scenarios and seeds
- the measurement noise and the 40 ms latency
- the action ranges and device limits
- the objective weights

## Laboratory HIL records

The software-in-the-loop harness measures the controller on the host CPU over real UDP sockets. To add the laboratory OPAL-RT records:

1. Export the per-cycle timing as `results/opalrt_timing_log.csv`. Use the columns of `results/opalrt_timing_log_template.csv` (`t_io_us … t_e2e_us`). Then run `python hil_timing.py --log results/opalrt_timing_log.csv`.
2. Export the HIL response (`t, vmin, p_bess_mw, pg_mw`) as `results/opalrt_response.csv`. Then run `python make_figures.py`, and Fig. 14 is drawn from those records.

## Reproducibility notes

- **Seeds:** every random element uses a seed derived from `run.seed` and the scenario identifier.
- **Data split:** the training/validation/test split is by trial and is saved in `data_split.json`.
- **Energy measurement:** computational energy uses Intel RAPL package counters when they are readable. Otherwise it is CPU time × `energy.cpu_active_power_w`. The source used is written to every energy result (`energy_source`).
- **Threads:** PyTorch runs single-threaded (`run.torch_threads = 1`), so CPU times are comparable across methods.
- **Model detail:** the plant is a positive-sequence phasor model at the 20 ms control interval. Unbalanced faults enter through their sequence-network equivalents (see `grid_model.py`).
