"""
sensitivity_analysis.py
Quantitative parameter study for Table 10 (Editor comment 5, Reviewer 3 comment 10).

One-at-a-time design: one factor is varied over its numerical range while the
other factors stay at their nominal values (config.sensitivity.nominal):
    renewable availability  0.10 ... 0.80 of PV rating
    load multiplier         0.80 ... 1.40
    fault resistance        0.05 ... 10 ohm      (fault severity, resistance)
    fault duration          80 ... 320 ms        (fault severity, duration)
Each level is run for all ten fault locations/types of the catalogue with
config.sensitivity.seeds profile seeds, for the proposed controller, the
threshold controller and the base case (reference for improvements). For the
fault-resistance and duration sweeps every catalogue fault is given the swept
value. The local sensitivity of each indicator is reported as the
least-squares slope per unit of the factor.
The combined scenarios R1-R4 of Table 10 are also run with explicit numerical
definitions (renewable level, cloud depth and ramp, load level and noise,
fault resistance and duration).

    python sensitivity_analysis.py [--quick]
"""
import argparse
import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

from grid_model import make_scenarios
from metrics import wilson_ci, bootstrap_improvement
from episode_runner import worker_init, worker_run

METHODS = ["Proposed GSSL-CMDI", "Threshold control", "Base (uncontrolled)"]


def _jobs(cfg):
    s = cfg["sensitivity"]
    nom = s["nominal"]
    jobs = []
    for factor in ["renewable", "load", "rf_ohm", "duration_ms"]:
        for level in s[factor]:
            r = level if factor == "renewable" else nom["renewable"]
            l = level if factor == "load" else nom["load"]
            rf = level if factor == "rf_ohm" else nom["rf_ohm"]
            du = level if factor == "duration_ms" else nom["duration_ms"]
            scen = make_scenarios(cfg, "eval", seeds=s["seeds"], renewable=[r], load=[l], rf_override=rf,
                                  dur_override=du)
            for sc in scen:
                sc["factor"], sc["level"] = factor, level
                jobs.append(sc)
    for key, d in s["combined"].items():
        scen = make_scenarios(cfg, "eval", seeds=s["seeds"], renewable=[d["renewable"]], load=[d["load"]],
                              rf_override=d["rf_ohm"], dur_override=d["duration_ms"])
        for sc in scen:
            sc.update({"cloud_event_depth": d["cloud_event_depth"], "cloud_ramp_s": d["cloud_ramp_s"],
                       "load_ou_sigma": d["load_ou_sigma"], "factor": "combined", "level": key})
            jobs.append(sc)
    return jobs


def summarise(df, cfg):
    B = cfg["statistics"]["bootstrap"]
    rows = []
    for (factor, level), d in df.groupby(["factor", "level"], sort=False):
        base = d[d.method == "Base (uncontrolled)"].set_index("sid").sort_index()
        for meth in METHODS:
            m = d[d.method == meth].set_index("sid").sort_index()
            if m.empty:
                continue
            k, n = int(m.success.sum()), len(m)
            lo, hi = wilson_ci(k, n)
            row = {"factor": factor, "level": level, "method": meth, "n_trials": n, "n_success": k,
                   "success_rate_pct": 100 * k / n, "success_ci": f"[{100 * lo:.1f}, {100 * hi:.1f}]",
                   "T_rec_s": m.T_rec_s.mean(), "IVD_pu_s": m.IVD_pu_s.mean(),
                   "current_stress": m.current_stress.mean(), "peak_grid_import_mw": m.peak_grid_import_mw.mean(),
                   "cost_usd": m.cost_usd.mean(), "pv_tripped": m.pv_tripped.mean()}
            if meth != "Base (uncontrolled)":
                for key, lab in [("IVD_pu_s", "voltage_deficit_reduction_pct"),
                                 ("current_stress", "current_stress_reduction_pct"),
                                 ("peak_grid_import_mw", "grid_import_reduction_pct")]:
                    im, ilo, ihi = bootstrap_improvement(base.loc[m.index, key], m[key], B)
                    row[lab] = im
                    row[lab + "_ci"] = f"[{ilo:.1f}, {ihi:.1f}]"
            rows.append(row)
    tab = pd.DataFrame(rows)
    slopes = []
    for factor in ["renewable", "load", "rf_ohm", "duration_ms"]:
        for meth in METHODS:
            d = tab[(tab.factor == factor) & (tab.method == meth)]
            if len(d) < 2:
                continue
            x = d.level.astype(float).values
            for key in ["success_rate_pct", "T_rec_s", "current_stress", "peak_grid_import_mw"]:
                b = np.polyfit(x, d[key].values, 1)[0]
                slopes.append({"factor": factor, "method": meth, "indicator": key, "slope_per_unit": b,
                               "range_of_factor": f"{x.min()} - {x.max()}",
                               "indicator_min": d[key].min(), "indicator_max": d[key].max()})
    return tab, pd.DataFrame(slopes)


def run(cfg, model_path, out, log=print, workers=2):
    jobs = _jobs(cfg)
    for i, sc in enumerate(jobs):
        sc["sid"] = i
    work = [(m, sc, False) for sc in jobs for m in METHODS]
    log(f"  sensitivity: {len(work)} trials")
    rows = []
    t0 = time.time()
    with get_context("spawn").Pool(workers, initializer=worker_init, initargs=(cfg, model_path, METHODS)) as pool:
        for i, (row, _) in enumerate(pool.imap_unordered(_run, work, chunksize=4)):
            rows.append(row)
            if (i + 1) % 200 == 0:
                log(f"    {i + 1}/{len(work)} ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/sensitivity_trials.csv", index=False)
    tab, slopes = summarise(df, cfg)
    tab.to_csv(f"{out}/table10_sensitivity.csv", index=False)
    slopes.to_csv(f"{out}/table10_sensitivity_slopes.csv", index=False)
    comb = pd.DataFrame([{"scenario": k, **{kk: (str(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()}}
                         for k, v in cfg["sensitivity"]["combined"].items()])
    comb.to_csv(f"{out}/table10_combined_definitions.csv", index=False)
    return tab


def _run(job):
    name, sc, keep = job
    row, tr = worker_run((name, sc, keep))
    row.update({"factor": sc["factor"], "level": sc["level"], "sid": sc["sid"]})
    return row, tr


if __name__ == "__main__":
    from run_all import load_config, log_to
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    a = ap.parse_args()
    cfg = load_config(quick=a.quick)
    out = cfg["run"]["results_dir"]
    run(cfg, f"{out}/models.pt", out, log_to(f"{out}/run_log.txt"), a.workers)
