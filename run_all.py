"""
run_all.py
End-to-end reproduction pipeline.

  python run_all.py            full study (540 evaluation trials per method)
  python run_all.py --quick    reduced study for a functional check (~15-25 min on 2 CPU cores)

Stages
  A  exploratory trajectories for predictor training (training seed range)
  B  GSSL, LSTM and window-GCN training (identical split, loss, optimiser)
  C  centralised DRL benchmark training
  D  closed-loop evaluation of all methods on identical evaluation scenarios
  E  statistics: Tables 6, 7, 9, success criterion, CIs, significance tests,
     reference values, complexity table
  F  sensitivity study (Table 10), DC-FCL assessment, HIL/SIL timing, figures
All outputs are written to results/ (CSV + JSON + PNG).
"""
import argparse
import copy
import json
import math
import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
import yaml

from grid_model import Feeder, make_scenarios
from graph_builder import GridGraph
from gssl_model import (GSSL, LSTMPredictor, WindowGCN, Normalizer, collect_trajectories, split_trials,
                        train_sequence_model, evaluate_predictor, count_parameters)
from benchmarks import train_drl, build_methods, BranchingQNet, DRLController
from efficiency_accounting import complexity_table
from metrics import wilson_ci, bootstrap_improvement, bootstrap_mean, wilcoxon_p, mcnemar_p, holm
from episode_runner import worker_init, worker_run, run_episode, scenario_row

PROPOSED = "Proposed GSSL-CMDI"
BASE = "Base (uncontrolled)"
R0 = "Dense reference R0"
TABLE6 = ["Threshold control", "LSTM predictive control", "GNN predictive control", "Centralised DRL", PROPOSED]
TABLE9 = ["Threshold control", "Without GSSL", "Without CMDI", PROPOSED]
METRICS = [("T_rec_s", "Voltage-recovery time (s)", "Voltage-recovery improvement (%)"),
           ("IVD_pu_s", "Integrated voltage deficit (p.u.s)", "Voltage-deficit reduction (%)"),
           ("current_stress", "Peak current stress (x rated)", "Peak current-stress reduction (%)"),
           ("peak_grid_import_mw", "Peak grid import (MW)", "Peak grid-import reduction (%)"),
           ("cost_usd", "Energy-scheduling cost ($/trial)", "Energy scheduling-cost reduction (%)")]


def load_config(path="config.yaml", quick=False):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if quick:
        cfg["scenarios"]["seeds_per_case"] = 1
        cfg["scenarios"]["renewable_levels"] = [0.2, 0.8]
        cfg["scenarios"]["load_levels"] = [0.9, 1.3]
        cfg["gssl"]["training_trials"] = 40
        cfg["gssl"]["epochs"] = 6
        cfg["benchmarks"]["drl"]["episodes"] = 30
        cfg["benchmarks"]["drl"]["eps_decay_episodes"] = 20
        cfg["sensitivity"]["seeds"] = 1
        cfg["fcl"]["seeds"] = 1
        cfg["hil"]["cycles"] = 400
        cfg["statistics"]["bootstrap"] = 500
        cfg["quick"] = True
    return cfg


def log_to(path):
    def log(msg):
        print(msg, flush=True)
        with open(path, "a") as f:
            f.write(msg + "\n")
    return log


def build_predictors(cfg, graph):
    b = cfg["benchmarks"]
    return {
        "gssl": GSSL(graph.nf, graph.ntype, cfg["gssl"]["latent_dim"]),
        "lstm": LSTMPredictor(graph.n, graph.nf, b["lstm"]["hidden"]),
        "gnn": WindowGCN(graph.nf, graph.ntype, b["gnn"]["hidden"], b["gnn"]["window"], graph.static_adjacency()),
        "gnn10": WindowGCN(graph.nf, graph.ntype, b["gnn"]["hidden"], b["dense_reference"]["window"],
                           graph.static_adjacency()),
    }


def load_models(cfg, path, graph):
    ck = torch.load(path, weights_only=False)
    models = build_predictors(cfg, graph)
    for k in ["gssl", "lstm", "gnn", "gnn10"]:
        models[k].load_state_dict(ck[k])
        models[k].eval()
    models["norm"] = Normalizer.from_dict(ck["norm"])
    if ck.get("drl") is not None:
        d = cfg["benchmarks"]["drl"]
        sizes = [20, 27, 5, 7]
        net = BranchingQNet(graph.n * graph.nf + 9, d["hidden"], sizes)
        net.load_state_dict(ck["drl"])
        net.eval()
        models["drl"] = net
    return models


def training_scenarios(cfg, n):
    per = cfg["scenarios"]
    full = make_scenarios(cfg, purpose="train", seeds=max(1, math.ceil(n / (10 * 9))),
                          renewable=cfg["scenarios"]["renewable_levels"], load=cfg["scenarios"]["load_levels"])
    rng = np.random.default_rng(cfg["run"]["seed"])
    pick = rng.choice(len(full), size=min(n, len(full)), replace=False)
    return [full[i] for i in sorted(pick)]


# =====================================================================
def stage_train(cfg, fd, g, out, log):
    gs = cfg["gssl"]
    log("Stage A - collecting exploratory trajectories")
    scen = training_scenarios(cfg, gs["training_trials"])
    data = collect_trajectories(cfg, fd, g, scen, log)
    tr_idx, va_idx, te_idx = split_trials(len(data), gs["split"], cfg["run"]["seed"])
    norm = Normalizer().fit(np.concatenate([data[i]["X"] for i in tr_idx]), g.mask)
    json.dump({"train": tr_idx.tolist(), "val": va_idx.tolist(), "test": te_idx.tolist(),
               "train_seeds": [scen[i]["seed"] for i in tr_idx]}, open(f"{out}/data_split.json", "w"), indent=1)
    models = build_predictors(cfg, g)
    hist_all, acc_all = [], []
    log("Stage B - training predictors (identical protocol)")
    for key in ["gssl", "lstm", "gnn", "gnn10"]:
        torch.manual_seed(cfg["run"]["seed"])
        t0 = time.time()
        hist = train_sequence_model(models[key], data, tr_idx, va_idx, g, cfg, norm, log, tag=key)
        for h in hist:
            h["model"] = key
        hist_all += hist
        acc = evaluate_predictor(models[key], data, te_idx, g, cfg, norm)
        for r in acc:
            r["model"] = key
            r["train_time_s"] = time.time() - t0
            r["parameters"] = count_parameters(models[key])
        acc_all += acc
        models[key].eval()
    pd.DataFrame(hist_all).to_csv(f"{out}/training_history.csv", index=False)
    acc_df = pd.DataFrame(acc_all)
    acc_df = acc_df[~((acc_df.predictor == "persist") & (acc_df.model != "gssl"))]
    acc_df.loc[acc_df.predictor == "persist", "model"] = "persistence"
    acc_df.to_csv(f"{out}/predictor_accuracy.csv", index=False)
    log("Stage C - training centralised DRL benchmark")
    net, dh = train_drl(cfg, fd, g, norm, scen, log)
    pd.DataFrame(dh).to_csv(f"{out}/drl_training.csv", index=False)
    torch.save({"gssl": models["gssl"].state_dict(), "lstm": models["lstm"].state_dict(),
                "gnn": models["gnn"].state_dict(), "gnn10": models["gnn10"].state_dict(),
                "drl": net.state_dict(), "norm": norm.to_dict()}, f"{out}/models.pt")
    gssl_cfg = [
        {"item": "Nodes |N|", "value": g.n}, {"item": "Edges |E|", "value": g.n_edges},
        {"item": "Node features F (Eq. 1)", "value": g.nf}, {"item": "Node-type encoding", "value": g.ntype},
        {"item": "Input dimension d_in", "value": g.nf + g.ntype},
        {"item": "Latent dimension d", "value": gs["latent_dim"]},
        {"item": "W_g / W_s / W_r / W_p / W_c", "value": f"{g.nf + g.ntype}x{gs['latent_dim']} / "
                                                          f"{gs['latent_dim']}x{gs['latent_dim']} / {g.nf}x{gs['latent_dim']} / "
                                                          f"{gs['latent_dim']}x{g.nf} / {g.nf + g.ntype}x{g.nf}"},
        {"item": "Trainable parameters", "value": count_parameters(models["gssl"])},
        {"item": "Prediction horizon tau", "value": f"{gs['horizon_steps']} intervals = {gs['horizon_steps'] * cfg['run']['dt'] * 1e3:.0f} ms"},
        {"item": "Loss (Eq. 7)", "value": f"masked MSE + {gs['fault_loss_weight']} x BCE(F)"},
        {"item": "Optimiser", "value": f"AdamW lr={gs['learning_rate']} wd={gs['weight_decay']} clip={gs['grad_clip']}"},
        {"item": "Truncated BPTT window / burn-in / batch", "value": f"{gs['sequence_length']} / {gs['burn_in']} / {gs['batch_size']}"},
        {"item": "Epochs (max) / early-stopping patience", "value": f"{gs['epochs']} / {gs['patience']}"},
        {"item": "Training trials / split", "value": f"{len(data)} / {gs['split']} by trial"},
        {"item": "Samples (train/val/test intervals)", "value": f"{len(tr_idx) * 400}/{len(va_idx) * 400}/{len(te_idx) * 400}"},
    ]
    pd.DataFrame(gssl_cfg).to_csv(f"{out}/table3_gssl_configuration.csv", index=False)
    return f"{out}/models.pt"


def stage_evaluate(cfg, model_path, out, log, workers, methods=None):
    fd = Feeder(cfg)
    g = GridGraph(fd)
    models = load_models(cfg, model_path, g)
    names = list(build_methods(cfg, fd, g, models).keys()) if methods is None else methods
    scen = make_scenarios(cfg, purpose="eval")
    log(f"Stage D - closed-loop evaluation: {len(names)} methods x {len(scen)} trials")
    jobs = [(n, s, False) for n in names for s in scen]
    rows = []
    t0 = time.time()
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=worker_init, initargs=(cfg, model_path, names)) as pool:
        for i, (row, _) in enumerate(pool.imap_unordered(worker_run, jobs, chunksize=2)):
            rows.append(row)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                log(f"  {i + 1}/{len(jobs)} trials done ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(rows).sort_values(["method", "trial"])
    df.to_csv(f"{out}/trials.csv", index=False)
    # representative traces for Figs. 8, 9, 11, 12
    rep = [s for s in scen if s["fault"]["id"] == "F04" and s["load_level"] == max(cfg["scenarios"]["load_levels"])
           and s["renewable_level"] == min(cfg["scenarios"]["renewable_levels"]) and s["rep"] == 0][0]
    meths = build_methods(cfg, fd, g, models)
    for n in [PROPOSED, BASE, "Threshold control", "GNN predictive control"]:
        ctl, comm = meths[n]
        _, tr = run_episode(cfg, fd, g, rep, ctl, comm, keep_trace=True)
        pd.DataFrame(tr).to_csv(f"{out}/trace_{n.split(' ')[0].lower()}.csv", index=False)
    json.dump(scenario_row(rep), open(f"{out}/trace_scenario.json", "w"), indent=1)
    return df


# =====================================================================
def fmt_ci(m, lo, hi, d=2):
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def stage_statistics(cfg, df, out, log):
    B = cfg["statistics"]["bootstrap"]
    conf = cfg["statistics"]["confidence"]
    base = df[df.method == BASE].set_index("trial").sort_index()
    rows, ref_rows = [], []
    for key, absname, _ in METRICS:
        m, lo, hi = bootstrap_mean(base[key], B, conf)
        ref_rows.append({"metric": absname, "reference": "Base (uncontrolled), identical scenarios",
                         "reference_value_mean": m, "ci_low": lo, "ci_high": hi, "n_trials": len(base)})
    pd.DataFrame(ref_rows).to_csv(f"{out}/reference_values.csv", index=False)
    for meth in df.method.unique():
        d = df[df.method == meth].set_index("trial").sort_index()
        k, n = int(d.success.sum()), len(d)
        lo, hi = wilson_ci(k, n, conf)
        r = {"method": meth, "n_trials": n, "n_success": k, "success_rate_pct": 100 * k / n,
             "success_ci_low": 100 * lo, "success_ci_high": 100 * hi,
             "C1_voltage_pct": 100 * d.C1_voltage.mean(), "C2_current_pct": 100 * d.C2_current.mean(),
             "C3_grid_pct": 100 * d.C3_grid.mean()}
        for key, absname, impname in METRICS:
            am, alo, ahi = bootstrap_mean(d[key], B, conf)
            im, ilo, ihi = bootstrap_improvement(base.loc[d.index, key], d[key], B, conf)
            r[absname] = am
            r[absname + " CI"] = f"[{alo:.3f}, {ahi:.3f}]"
            r[impname] = im
            r[impname + " CI"] = f"[{ilo:.1f}, {ihi:.1f}]"
        r["fallback_events_per_trial"] = d.fallback_events.mean()
        r["pv_units_tripped_per_trial"] = d.pv_tripped.mean()
        rows.append(r)
    full = pd.DataFrame(rows)
    full.to_csv(f"{out}/all_methods_summary.csv", index=False)
    order = {m: i for i, m in enumerate([BASE] + TABLE6 + ["Without GSSL", "Without CMDI", R0])}
    full["o"] = full.method.map(order)
    full = full.sort_values("o").drop(columns="o")
    cols6 = ["method", "n_trials", "n_success", "success_rate_pct", "success_ci_low", "success_ci_high"]
    for _, absname, impname in METRICS:
        cols6 += [absname, impname, impname + " CI"]
    full[full.method.isin([BASE] + TABLE6)][cols6].to_csv(f"{out}/table6_electrical_performance.csv", index=False)
    t9 = full[full.method.isin(TABLE9)][cols6].copy()
    t9["method"] = t9["method"].replace({"Threshold control": "Reference configuration (threshold, no GSSL/CMDI)"})
    t9.to_csv(f"{out}/table9_ablation.csv", index=False)
    # ---- Table 7: absolute computational energy and messages --------------
    ref = df[df.method == R0].set_index("trial").sort_index()
    e_rows = []
    for meth in [R0] + TABLE6 + ["Without GSSL", "Without CMDI"]:
        if meth not in df.method.values:
            continue
        d = df[df.method == meth].set_index("trial").sort_index()
        em, elo, ehi = bootstrap_mean(d.energy_J, B, conf)
        mm, mlo, mhi = bootstrap_mean(d.msgs_total, B, conf)
        ei, eilo, eihi = bootstrap_improvement(ref.loc[d.index, "energy_J"], d.energy_J, B, conf)
        mi, milo, mihi = bootstrap_improvement(ref.loc[d.index, "msgs_total"], d.msgs_total, B, conf)
        e_rows.append({"method": meth, "energy_J_per_trial": em, "energy_CI": f"[{elo:.3f}, {ehi:.3f}]",
                       "energy_mJ_per_interval": 1e3 * em / d.intervals.mean(),
                       "cpu_ms_per_interval": 1e3 * d.cpu_s.mean() / d.intervals.mean(),
                       "messages_per_trial": mm, "messages_CI": f"[{mlo:.0f}, {mhi:.0f}]",
                       "uplink_per_trial": d.msgs_up.mean(), "downlink_per_trial": d.msgs_down.mean(),
                       "optimised_intervals_pct": 100 * d.decisions_optimised.mean() / d.intervals.mean(),
                       "mean_candidates_per_optimisation": d.mean_candidates.mean(),
                       "computational_energy_reduction_pct": ei, "energy_reduction_CI": f"[{eilo:.1f}, {eihi:.1f}]",
                       "communication_event_reduction_pct": mi, "message_reduction_CI": f"[{milo:.1f}, {mihi:.1f}]",
                       "energy_source": d.energy_source.iloc[0]})
    pd.DataFrame(e_rows).to_csv(f"{out}/table7_energy_communication.csv", index=False)
    # ---- significance tests (proposed vs others) --------------------------
    prop = df[df.method == PROPOSED].set_index("trial").sort_index()
    tests = []
    for meth in df.method.unique():
        if meth == PROPOSED:
            continue
        d = df[df.method == meth].set_index("trial").sort_index().loc[prop.index]
        tests.append({"comparison": f"{PROPOSED} vs {meth}", "metric": "success (McNemar exact)",
                      "p": mcnemar_p(prop.success, d.success)})
        for key, absname, _ in METRICS + [("energy_J", "Computational energy (J)", ""), ("msgs_total", "Messages", "")]:
            tests.append({"comparison": f"{PROPOSED} vs {meth}", "metric": f"{absname} (Wilcoxon)",
                          "p": wilcoxon_p(prop[key], d[key]), "median_diff": float(np.median(prop[key] - d[key]))})
    t = pd.DataFrame(tests)
    t["p_holm"] = holm(t.p.values)
    t.to_csv(f"{out}/significance_tests.csv", index=False)
    # ---- success breakdown per fault ----------------------------------
    br = []
    for (meth, fid), d in df[df.method.isin([PROPOSED, BASE, "Threshold control"])].groupby(["method", "fault_id"]):
        k, n = int(d.success.sum()), len(d)
        lo, hi = wilson_ci(k, n, conf)
        br.append({"method": meth, "fault_id": fid, "type": d.fault_type.iloc[0], "bus": d.fault_bus.iloc[0],
                   "rf_ohm": d.rf_ohm.iloc[0], "duration_ms": d.duration_ms.iloc[0], "n": n, "success": k,
                   "rate_pct": 100 * k / n, "ci_low": 100 * lo, "ci_high": 100 * hi,
                   "mean_T_rec_s": d.T_rec_s.mean(), "mean_current_stress": d.current_stress.mean(),
                   "fault_interval_peak_loading": d.fault_interval_peak_loading.mean()})
    pd.DataFrame(br).to_csv(f"{out}/success_by_fault.csv", index=False)
    s = full[full.method == PROPOSED].iloc[0]
    log(f"  Proposed: {int(s.n_success)}/{int(s.n_trials)} successful trials, "
        f"SR = {s.success_rate_pct:.1f} % (95 % Wilson CI {s.success_ci_low:.1f}-{s.success_ci_high:.1f} %)")
    return full


def stage_complexity(cfg, model_path, df, out):
    fd = Feeder(cfg)
    g = GridGraph(fd)
    models = load_models(cfg, model_path, g)
    nc = {m: float(df[df.method == m].mean_candidates.mean()) for m in [PROPOSED, R0, "GNN predictive control"]
          if m in df.method.values}
    pd.DataFrame(complexity_table(g, models, nc)).to_csv(f"{out}/table12_complexity.csv", index=False)


# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--only", default="all", help="all | train | eval | stats | extra")
    a = ap.parse_args()
    cfg = load_config(a.config, a.quick)
    torch.set_num_threads(cfg["run"]["torch_threads"])
    out = cfg["run"]["results_dir"]
    os.makedirs(out, exist_ok=True)
    log = log_to(f"{out}/run_log.txt")
    yaml.safe_dump(cfg, open(f"{out}/config_used.yaml", "w"), sort_keys=False)
    t0 = time.time()
    fd = Feeder(cfg)
    g = GridGraph(fd)
    mp = f"{out}/models.pt"
    if a.only in ("all", "train") and not a.skip_train:
        mp = stage_train(cfg, fd, g, out, log)
    if a.only in ("all", "eval"):
        df = stage_evaluate(cfg, mp, out, log, a.workers)
    else:
        df = pd.read_csv(f"{out}/trials.csv") if os.path.exists(f"{out}/trials.csv") else None
    if a.only in ("all", "eval", "stats") and df is not None:
        log("Stage E - statistics")
        stage_statistics(cfg, df, out, log)
        stage_complexity(cfg, mp, df, out)
    if a.only in ("all", "extra"):
        import sensitivity_analysis
        import fcl_assessment
        import hil_timing
        import make_figures
        log("Stage F - sensitivity study (Table 10)")
        sensitivity_analysis.run(cfg, mp, out, log, a.workers)
        log("Stage F - DC fault current limiter assessment")
        fcl_assessment.run(cfg, mp, out, log, a.workers)
        log("Stage F - real-time timing (SIL harness / OPAL-RT log analysis)")
        hil_timing.run(cfg, mp, out, log)
        log("Stage F - figures")
        make_figures.run(cfg, out, log)
    log(f"Finished in {(time.time() - t0) / 60:.1f} min. Results in ./{out}/")


if __name__ == "__main__":
    main()
