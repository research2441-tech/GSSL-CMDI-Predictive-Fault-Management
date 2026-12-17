"""
fcl_assessment.py
Effect of a DC fault current limiter (DC-FCL) on fault current, voltage
recovery and controller coordination (Editor comment 5, Reviewer 3 comment 11).

DC-FCL model (resistive type on each PV/BESS converter DC link):
  trigger    : converter current demand >= 1.05 x rated (or at its limit) with V < 0.9 p.u.
  insertion  : 2 ms (shorter than one control interval)
  effect     : converter current capability limited to 0.8 x rated while inserted
  release    : after fault clearing when the terminal voltage exceeds 0.9 p.u.
  recovery   : capability returns as 1 - exp(-t/tau), tau = 150 ms
Configurations compared on identical scenarios (all catalogue faults, all
renewable/load levels of config.scenarios, config.fcl.seeds seeds):
  A  proposed GSSL-CMDI, no DC-FCL (configuration of the manuscript)
  B  proposed GSSL-CMDI + DC-FCL, capability-aware CMDI (converter limit is fed
     to the graph edge weights and to the reactive-headroom sensitivities)
  C  proposed GSSL-CMDI + DC-FCL, capability-unaware CMDI (commands assume the
     nominal converter rating)
  D/E base case without / with DC-FCL
Reported: peak converter current, fault-interval peak branch loading (fault
current), post-clearing current stress, voltage-recovery time, integrated
voltage deficit, success rate, fallback events and FCL-active intervals.

    python fcl_assessment.py [--quick]
"""
import argparse
import os
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from grid_model import Feeder, make_scenarios
from graph_builder import GridGraph
from metrics import wilson_ci, bootstrap_mean
from episode_runner import run_episode, scenario_row

_S = {}


def _init(cfg, model_path):
    from run_all import load_models
    from cmdi_controller import CMDIController
    from gssl_model import OnlinePredictor
    from benchmarks import UncontrolledController
    torch.set_num_threads(1)
    fd = Feeder(cfg)
    g = GridGraph(fd)
    models = load_models(cfg, model_path, g)
    mk = lambda aware: CMDIController(cfg, fd, g, OnlinePredictor(models["gssl"], models["norm"], g, "gssl"),
                                      mode="cmdi", enumeration="pruned", trigger=True, capability_aware=aware)
    _S.update(cfg=cfg, fd=fd, g=g, ctl={
        "A: proposed, no DC-FCL": (mk(True), "event", False),
        "B: proposed + DC-FCL, capability-aware CMDI": (mk(True), "event", True),
        "C: proposed + DC-FCL, capability-unaware CMDI": (mk(False), "event", True),
        "D: base case, no DC-FCL": (UncontrolledController(), "none", False),
        "E: base case + DC-FCL": (UncontrolledController(), "none", True)})


def _run(job):
    name, sc = job
    ctl, comm, fcl = _S["ctl"][name]
    res, _ = run_episode(_S["cfg"], _S["fd"], _S["g"], sc, ctl, comm, fcl=fcl)
    row = {"configuration": name}
    row.update(scenario_row(sc))
    row.update(res)
    return row


def run(cfg, model_path, out, log=print, workers=2):
    scen = make_scenarios(cfg, "eval", seeds=cfg["fcl"]["seeds"])
    names = ["A: proposed, no DC-FCL", "B: proposed + DC-FCL, capability-aware CMDI",
             "C: proposed + DC-FCL, capability-unaware CMDI", "D: base case, no DC-FCL", "E: base case + DC-FCL"]
    jobs = [(n, s) for n in names for s in scen]
    log(f"  DC-FCL: {len(jobs)} trials")
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(cfg, model_path)) as pool:
        rows = list(pool.imap_unordered(_run, jobs, chunksize=4))
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/fcl_trials.csv", index=False)
    B = cfg["statistics"]["bootstrap"]
    summ = []
    for n in names:
        d = df[df.configuration == n]
        k = int(d.success.sum())
        lo, hi = wilson_ci(k, len(d))
        r = {"configuration": n, "n_trials": len(d), "success_rate_pct": 100 * k / len(d),
             "success_ci": f"[{100 * lo:.1f}, {100 * hi:.1f}]"}
        for key in ["peak_converter_current_pu", "fault_interval_peak_loading", "current_stress", "T_rec_s",
                    "IVD_pu_s", "peak_grid_import_mw", "fallback_events", "fcl_active_intervals"]:
            m, l, h = bootstrap_mean(d[key], B)
            r[key] = m
            r[key + "_ci"] = f"[{l:.3f}, {h:.3f}]"
        summ.append(r)
    s = pd.DataFrame(summ)
    a = s.set_index("configuration")
    ref = a.loc["A: proposed, no DC-FCL"]
    for key in ["peak_converter_current_pu", "fault_interval_peak_loading", "T_rec_s", "IVD_pu_s"]:
        s[key + "_change_vs_A_pct"] = 100 * (s[key] - ref[key]) / ref[key] if ref[key] != 0 else np.nan
    s.to_csv(f"{out}/fcl_assessment.csv", index=False)
    log("  DC-FCL summary written to fcl_assessment.csv")
    return s


if __name__ == "__main__":
    from run_all import load_config, log_to
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    a = ap.parse_args()
    cfg = load_config(quick=a.quick)
    out = cfg["run"]["results_dir"]
    run(cfg, f"{out}/models.pt", out, log_to(f"{out}/run_log.txt"), a.workers)
