"""
hil_timing.py
Real-time timing assessment of the GSSL-CMDI control cycle (Editor comment 2,
Reviewer 3 comment 8).

End-to-end control time of one cycle
    T_e2e = T_io + T_acq + T_up + T_gssl + T_cmdi + T_down                  (S9)
  T_io   A/D + D/A conversion and RT-LAB I/O latency (specified, config.hil)
  T_acq  measurement packing / node-feature construction
  T_up   measurement packet transfer simulator -> controller (UDP)
  T_gssl graph update + GSSL state transition and prediction (Eqs. 4-5)
  T_cmdi candidate generation, evaluation and selection (Eq. 6)
  T_down command packet transfer controller -> simulator (UDP)
Deadline: one control interval (config.hil.control_deadline_ms = 20 ms).
Reported: mean, median, 95th/99th percentile, maximum, number and rate of
deadline misses, and the worst-case margin.

Two modes:
 1. OPAL-RT log analysis (laboratory records). Export the per-cycle timing of
    the HIL run to results/opalrt_timing_log.csv with the columns of
    opalrt_timing_log_template.csv (written by this script) and run
        python hil_timing.py --log results/opalrt_timing_log.csv
    The original records are kept unchanged and summarised in
    timing_summary_opalrt.csv.
 2. Software-in-the-loop (SIL) harness (always run). The plant model runs in
    the same process; the measurement and command packets are exchanged over
    real UDP sockets on the loopback interface; each stage is timed with
    time.perf_counter_ns. Raw per-cycle records: timing_records_sil.csv.
    SIL timings characterise the controller computation on the host CPU;
    they are not a substitute for the laboratory OPAL-RT records.
"""
import argparse
import os
import platform
import socket
import time

import numpy as np
import pandas as pd
import torch

from grid_model import Feeder, GridPlant, make_scenarios
from graph_builder import GridGraph

TEMPLATE_COLS = ["cycle", "t_sim_s", "t_io_us", "t_acq_us", "t_up_us", "t_gssl_us", "t_cmdi_us", "t_down_us",
                 "t_e2e_us", "overrun_flag"]


class TimedPredictor:
    def __init__(self, inner):
        self.inner = inner
        self.last_ns = 0

    def reset(self):
        self.inner.reset()

    def step(self, X, A):
        t0 = time.perf_counter_ns()
        y = self.inner.step(X, A)
        self.last_ns = time.perf_counter_ns() - t0
        return y


def summarise(df, deadline_ms, source):
    e = df["t_e2e_us"].values / 1e3
    rows = [{"source": source, "cycles": len(df), "deadline_ms": deadline_ms,
             "mean_ms": e.mean(), "median_ms": np.median(e), "p95_ms": np.percentile(e, 95),
             "p99_ms": np.percentile(e, 99), "max_ms": e.max(),
             "deadline_misses": int((e > deadline_ms).sum()), "miss_rate_pct": 100 * float((e > deadline_ms).mean()),
             "worst_case_margin_ms": deadline_ms - e.max()}]
    stages = [c for c in ["t_io_us", "t_acq_us", "t_up_us", "t_gssl_us", "t_cmdi_us", "t_down_us"] if c in df]
    for c in stages:
        v = df[c].values / 1e3
        rows.append({"source": source, "stage": c.replace("_us", ""), "mean_ms": v.mean(),
                     "median_ms": np.median(v), "p95_ms": np.percentile(v, 95), "p99_ms": np.percentile(v, 99),
                     "max_ms": v.max()})
    return pd.DataFrame(rows)


def sil_harness(cfg, model_path, out, log=print):
    from run_all import load_models
    from cmdi_controller import CMDIController
    from gssl_model import OnlinePredictor
    torch.set_num_threads(cfg["run"]["torch_threads"])
    h = cfg["hil"]
    fd = Feeder(cfg)
    g = GridGraph(fd)
    models = load_models(cfg, model_path, g)
    pred = TimedPredictor(OnlinePredictor(models["gssl"], models["norm"], g, "gssl"))
    ctl = CMDIController(cfg, fd, g, pred, mode="cmdi", enumeration="pruned", trigger=True)
    rx_ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_ctl.bind(("127.0.0.1", 0))
    rx_sim = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sim.bind(("127.0.0.1", 0))
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    up_pad = b"\x00" * max(0, h["packet_bytes_up"] - g.n * g.nf * 4)
    scen = make_scenarios(cfg, "eval", seeds=1)
    rec = []
    cyc = 0
    io_us = h["io_conversion_us"]
    while cyc < h["cycles"]:
        sc = scen[(cyc // 400) % len(scen)]
        plant = GridPlant(cfg, fd, sc)
        ctl.reset()
        meas = plant.last
        for k in range(plant.n_steps):
            if cyc >= h["cycles"]:
                break
            t0 = time.perf_counter_ns()
            X = g.node_features(meas)
            pkt = X.astype(np.float32).tobytes() + up_pad
            t1 = time.perf_counter_ns()
            tx.sendto(pkt, rx_ctl.getsockname())
            data, _ = rx_ctl.recvfrom(65535)
            Xr = np.frombuffer(data[:g.n * g.nf * 4], dtype=np.float32).reshape(g.n, g.nf).astype(float)
            t2 = time.perf_counter_ns()
            A = g.adjacency(meas)
            u, _, info = ctl.step(Xr, A, {"pv_on": meas["pv_on"], "conv_limit": meas["conv_limit"]}, k)
            t3 = time.perf_counter_ns()
            tx.sendto(u.astype(np.float32).tobytes(), rx_sim.getsockname())
            cmd, _ = rx_sim.recvfrom(1024)
            u_rx = np.frombuffer(cmd, dtype=np.float32).astype(float)
            t4 = time.perf_counter_ns()
            t_gssl = pred.last_ns
            t_cmdi = (t3 - t2) - t_gssl
            e2e = io_us + (t4 - t0) / 1e3
            rec.append({"cycle": cyc, "t_sim_s": meas["t"], "t_io_us": io_us, "t_acq_us": (t1 - t0) / 1e3,
                        "t_up_us": (t2 - t1) / 1e3, "t_gssl_us": t_gssl / 1e3, "t_cmdi_us": t_cmdi / 1e3,
                        "t_down_us": (t4 - t3) / 1e3, "t_e2e_us": e2e,
                        "overrun_flag": int(e2e > h["control_deadline_ms"] * 1e3),
                        "phase": info["phase"], "optimised": int(info["optimised"]), "n_cand": info["n_cand"]})
            if k < plant.n_steps - 1:
                meas = plant.step(u_rx)
            cyc += 1
    for s in (rx_ctl, rx_sim, tx):
        s.close()
    df = pd.DataFrame(rec)
    df.to_csv(f"{out}/timing_records_sil.csv", index=False)
    summ = summarise(df, h["control_deadline_ms"], "SIL harness (host CPU, UDP loopback)")
    opt = df[df.optimised == 1]
    if len(opt):
        s2 = summarise(opt, h["control_deadline_ms"], "SIL harness - optimised intervals only")
        summ = pd.concat([summ, s2.iloc[:1]], ignore_index=True)
    summ.to_csv(f"{out}/timing_summary_sil.csv", index=False)
    info = pd.DataFrame([{"item": "OPAL-RT simulator", "value": h["platform"]["simulator"]},
                         {"item": "Plant time step (us)", "value": h["platform"]["plant_time_step_us"]},
                         {"item": "Controller hardware (laboratory)", "value": h["platform"]["controller_hardware"]},
                         {"item": "Interface", "value": h["platform"]["interface"]},
                         {"item": "Control interval / deadline (ms)", "value": h["control_deadline_ms"]},
                         {"item": "I/O conversion latency (us, specified)", "value": io_us},
                         {"item": "SIL host CPU", "value": platform.processor() or platform.machine()},
                         {"item": "SIL host OS / Python / PyTorch",
                          "value": f"{platform.system()} {platform.release()} / {platform.python_version()} / {torch.__version__}"}])
    info.to_csv(f"{out}/hil_platform.csv", index=False)
    r = summ.iloc[0]
    log(f"  SIL end-to-end: mean {r.mean_ms:.2f} ms, p99 {r.p99_ms:.2f} ms, max {r.max_ms:.2f} ms, "
        f"deadline {r.deadline_ms:.0f} ms, misses {int(r.deadline_misses)}/{int(r.cycles)}")
    return df


def analyse_opalrt(path, cfg, out, log=print):
    df = pd.read_csv(path)
    if "t_e2e_us" not in df or df["t_e2e_us"].isna().all():
        parts = [c for c in ["t_io_us", "t_acq_us", "t_up_us", "t_gssl_us", "t_cmdi_us", "t_down_us"] if c in df]
        df["t_e2e_us"] = df[parts].sum(1)
    summ = summarise(df, cfg["hil"]["control_deadline_ms"], f"OPAL-RT records ({os.path.basename(path)})")
    summ.to_csv(f"{out}/timing_summary_opalrt.csv", index=False)
    r = summ.iloc[0]
    log(f"  OPAL-RT end-to-end: mean {r.mean_ms:.2f} ms, max {r.max_ms:.2f} ms, misses {int(r.deadline_misses)}")
    return summ


def run(cfg, model_path, out, log=print, opalrt_log=None):
    pd.DataFrame(columns=TEMPLATE_COLS).to_csv(f"{out}/opalrt_timing_log_template.csv", index=False)
    sil_harness(cfg, model_path, out, log)
    path = opalrt_log or f"{out}/opalrt_timing_log.csv"
    if os.path.exists(path):
        analyse_opalrt(path, cfg, out, log)
    else:
        log("  no OPAL-RT timing log found (results/opalrt_timing_log.csv); template written")


if __name__ == "__main__":
    from run_all import load_config, log_to
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--log", default=None, help="OPAL-RT per-cycle timing export (CSV)")
    a = ap.parse_args()
    cfg = load_config(quick=a.quick)
    out = cfg["run"]["results_dir"]
    run(cfg, f"{out}/models.pt", out, log_to(f"{out}/run_log.txt"), a.log)
