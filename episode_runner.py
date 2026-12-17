"""
episode_runner.py
Closed-loop execution of one trial: plant -> sensors -> communication layer ->
controller (GSSL prediction + decision) -> commands -> plant. The identical
loop is used for every method, for the sensitivity study, the DC-FCL study and
the software-in-the-loop timing harness.
"""
import numpy as np
import torch

from grid_model import Feeder, GridPlant
from graph_builder import GridGraph
from efficiency_accounting import CommLayer, EnergyMeter
from metrics import trial_metrics

TRACE_KEYS = ["t", "v_pcc", "vmin", "vmax", "lmax", "i_head", "pg_mw", "qg_mvar", "p_pv_mw", "p_avail_mw",
              "p_bess_mw", "q_res_mvar", "shed_mw", "soc_mean", "vdef", "F_true", "F_hat",
              "u_cRE", "u_qRE", "u_pST", "u_qST", "u_sCL", "u_qGI", "n_up", "n_down", "cpu_ms",
              "optimised", "fallback", "n_cand", "phase_id", "pv_on", "fcl_active", "conv_curr_max"]
PHASE_ID = {"-": -1, "normal": 0, "fault": 1, "recovery": 2}


def run_episode(cfg, feeder, graph, scenario, controller, comm_mode, meter=None, fcl=False, keep_trace=False):
    plant = GridPlant(cfg, feeder, scenario, fcl=fcl)
    controller.reset()
    comm = CommLayer(cfg, graph, comm_mode)
    meter = meter or EnergyMeter(cfg)
    meas = plant.last
    n = plant.n_steps
    tr = {k: np.zeros(n) for k in TRACE_KEYS}
    e_tot = cpu_tot = 0.0
    n_opt = n_fb = 0
    fb_phase = {"normal": 0, "fault": 0, "recovery": 0, "-": 0}
    cand = []
    sb = feeder.sbase
    delay = cfg["communication"]["latency_intervals"]
    buf = []
    for k in range(n):
        X = graph.node_features(meas)
        buf.append(X)
        Xd = buf[max(0, len(buf) - 1 - delay)]               # measurement latency (identical for all methods)
        if len(buf) > delay + 1:
            buf.pop(0)
        Xr, n_up = comm.uplink(Xd)
        status = {"pv_on": meas["pv_on"], "conv_limit": meas["conv_limit"]}
        meter.start()
        A = graph.adjacency(meas)
        u, xhat, info = controller.step(Xr, A, status, k)
        cpu, wall, e = meter.stop()
        n_dn = comm.downlink(u)
        e_tot += e
        cpu_tot += cpu
        n_opt += int(info.get("optimised", False))
        if info.get("fallback", False):
            n_fb += 1
            fb_phase[info.get("phase", "-")] += 1
        if info.get("n_cand", 0):
            cand.append(info["n_cand"])
        vt = meas["true_V"]
        tr["t"][k] = meas["t"]
        tr["v_pcc"][k] = vt[0]
        tr["vmin"][k] = vt.min()
        tr["vmax"][k] = vt.max()
        tr["lmax"][k] = meas["true_loading"].max()
        tr["i_head"][k] = meas["true_loading"][0]
        tr["pg_mw"][k] = meas["true_P_grid"] * sb
        tr["qg_mvar"][k] = meas["Q_grid"] * sb
        tr["p_pv_mw"][k] = meas["pv_P"].sum() * sb
        tr["p_avail_mw"][k] = meas["pv_avail"].sum() * sb
        tr["p_bess_mw"][k] = meas["bess_P"].sum() * sb
        tr["q_res_mvar"][k] = (meas["pv_Q"].sum() + meas["bess_Q"].sum() + meas["gic_Q"]) * sb
        tr["shed_mw"][k] = (feeder.p_load * meas["lm"] * meas["act"][4])[feeder.cl_bus].sum() * sb
        tr["soc_mean"][k] = meas["soc"].mean()
        tr["vdef"][k] = np.mean(np.maximum(0.0, cfg["success"]["v_recover_2"] - vt))
        tr["F_true"][k] = X[:, 7].max()
        tr["F_hat"][k] = info.get("fault_state_hat", np.nan)
        for j, key in enumerate(["u_cRE", "u_qRE", "u_pST", "u_qST", "u_sCL", "u_qGI"]):
            tr[key][k] = u[j]
        tr["n_up"][k], tr["n_down"][k], tr["cpu_ms"][k] = n_up, n_dn, cpu * 1e3
        tr["optimised"][k] = info.get("optimised", False)
        tr["fallback"][k] = info.get("fallback", False)
        tr["n_cand"][k] = info.get("n_cand", 0)
        tr["phase_id"][k] = PHASE_ID.get(info.get("phase", "-"), -1)
        tr["pv_on"][k] = meas["pv_on"].sum()
        tr["fcl_active"][k] = meas["fcl_active"].sum()
        tr["conv_curr_max"][k] = max(meas["pv_I"].max(), meas["bess_I"].max())
        if k < n - 1:
            meas = plant.step(u)
    log = {"t": tr["t"], "vmin": tr["vmin"], "vmax": tr["vmax"], "lmax": tr["lmax"], "pg_mw": tr["pg_mw"],
           "vdef": tr["vdef"]}
    res = trial_metrics(log, plant.t_clr, cfg, plant)
    res.update({
        "msgs_up": comm.up, "msgs_down": comm.down, "msgs_total": comm.up + comm.down,
        "cpu_s": cpu_tot, "energy_J": e_tot, "energy_source": meter.source,
        "decisions_optimised": n_opt, "intervals": n,
        "fallback_events": n_fb, "fallback_fault": fb_phase["fault"], "fallback_recovery": fb_phase["recovery"],
        "fallback_normal": fb_phase["normal"],
        "mean_candidates": float(np.mean(cand)) if cand else 0.0,
        "peak_converter_current_pu": float(tr["conv_curr_max"].max()),
        "fcl_active_intervals": int((tr["fcl_active"] > 0).sum()),
        "t_clr": plant.t_clr,
    })
    return (res, tr) if keep_trace else (res, None)


def scenario_row(sc):
    f = sc["fault"]
    return {"trial": sc["trial"], "fault_id": f["id"], "fault_type": f["type"], "fault_bus": f["bus"] + 1,
            "rf_ohm": f["rf_ohm"], "duration_ms": f["dur_ms"], "renewable_level": sc["renewable_level"],
            "load_level": sc["load_level"], "rep": sc["rep"], "seed": sc["seed"]}


# ---------------------------------------------------------------------
# multiprocessing helpers (spawn-safe: models are re-loaded in each worker)
_W = {}


def worker_init(cfg, model_path, methods_wanted, fcl=False):
    from benchmarks import build_methods
    from run_all import load_models
    torch.set_num_threads(1)
    fd = Feeder(cfg)
    g = GridGraph(fd)
    models = load_models(cfg, model_path, g)
    meths = build_methods(cfg, fd, g, models)
    _W.update(cfg=cfg, fd=fd, g=g, methods={k: v for k, v in meths.items() if k in methods_wanted}, fcl=fcl)


def worker_run(job):
    name, sc, keep = job
    ctl, comm = _W["methods"][name]
    res, tr = run_episode(_W["cfg"], _W["fd"], _W["g"], sc, ctl, comm, fcl=job[3] if len(job) > 3 else _W["fcl"],
                          keep_trace=keep)
    row = {"method": name}
    row.update(scenario_row(sc))
    row.update(res)
    return row, tr
