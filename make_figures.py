"""
make_figures.py
Regenerates the manuscript figures from the saved result files (Editor
comment 2, Reviewer 3 comment 1). Every figure is drawn from the CSV written
by the experiment scripts and its plotted data are saved next to it
(figXX_data.csv), so each axis value can be traced to the original numbers.
All time axes are in seconds with numerical ticks; axis limits are fixed per
quantity so that the same variable has the same scale in every figure.

  Fig. 8   closed-loop response, proposed controller (6 panels)
  Fig. 9   GSSL predicted vs measured fault-state index (tau = 100 ms)
  Fig. 10  fault-management performance of all methods with 95 % CIs
  Fig. 11  voltage recovery: proposed vs reference methods
  Fig. 12  energy-management response
  Fig. 13  absolute computational energy and communication events
  Fig. 14  real-time response (OPAL-RT export if present, else SIL run)
  Fig. S1  sensitivity curves (Table 10), Fig. S2 timing distribution

    python make_figures.py
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE_W = 7.2
COL = {"Proposed GSSL-CMDI": "#0072B2", "Base (uncontrolled)": "#7A7A7A", "Threshold control": "#B8860B",
       "GNN predictive control": "#009E73", "LSTM predictive control": "#CC79A7", "Centralised DRL": "#56B4E9",
       "Without GSSL": "#9AA9B8", "Without CMDI": "#C4A4A4", "Dense reference R0": "#4D4D4D"}
LS = {"Proposed GSSL-CMDI": "-", "Base (uncontrolled)": "--", "Threshold control": "-.",
      "GNN predictive control": ":"}
SHORT = {"Proposed GSSL-CMDI": "GSSL-CMDI", "Base (uncontrolled)": "Base", "Threshold control": "Threshold",
         "GNN predictive control": "GNN-PC", "LSTM predictive control": "LSTM-PC", "Centralised DRL": "DRL",
         "Without GSSL": "w/o GSSL", "Without CMDI": "w/o CMDI", "Dense reference R0": "Dense ref. R0"}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titleweight": "normal", "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.2})


def letter(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def shade_fault(ax, t_f, t_clr):
    ax.axvspan(t_f, t_clr, color="#D9D9D9", lw=0, zorder=0)


def time_axis(ax, t0=0, t1=8, step=1.0, label=True):
    ax.set_xlim(t0, t1)
    ax.set_xticks(np.arange(t0, t1 + 1e-9, step))
    if label:
        ax.set_xlabel("Time (s)")


def save(fig, out, name, data, log):
    fig.savefig(f"{out}/{name}.png")
    plt.close(fig)
    data.to_csv(f"{out}/{name}_data.csv", index=False)
    log(f"  {name}.png")


# =====================================================================
def fig08(out, cfg, log):
    tr = pd.read_csv(f"{out}/trace_proposed.csv")
    sc = json.load(open(f"{out}/trace_scenario.json"))
    t_f = cfg["run"]["fault_inception_s"]
    t_clr = t_f + sc["duration_ms"] / 1e3
    fig, axs = plt.subplots(3, 2, figsize=(PAGE_W, 6.0), sharex=True)
    a = axs.ravel()
    t = tr.t
    a[0].plot(t, tr.v_pcc, color="#0072B2", label="PCC (bus 1)")
    a[0].plot(t, tr.vmin, color="#D55E00", ls="--", label="Lowest bus")
    a[0].set_ylim(0.0, 1.10)
    a[0].set_ylabel("Voltage (p.u.)")
    a[0].legend(loc="lower right")
    a[1].plot(t, tr.i_head, color="#0072B2", label="Feeder head")
    a[1].plot(t, tr.lmax, color="#D55E00", ls="--", label="Most loaded branch")
    a[1].set_yscale("log")
    a[1].set_ylim(0.1, 20)
    a[1].set_yticks([0.1, 0.3, 1, 3, 10])
    a[1].set_yticklabels(["0.1", "0.3", "1", "3", "10"])
    a[1].set_ylabel("Current (x rated)")
    a[1].legend(loc="upper right")
    a[2].plot(t, tr.p_avail_mw, color="#7A7A7A", ls=":", label="Available")
    a[2].plot(t, tr.p_pv_mw, color="#009E73", label="Injected")
    a[2].set_ylim(0, 3.0)
    a[2].set_ylabel("PV power (MW)")
    a[2].legend(loc="upper right")
    a[3].plot(t, tr.p_bess_mw, color="#0072B2")
    a[3].axhline(0, color="#7A7A7A", lw=0.6)
    a[3].set_ylim(-1.1, 1.1)
    a[3].set_ylabel("BESS power (MW)\n(+ discharge)")
    a[4].plot(t, tr.pg_mw, color="#0072B2")
    a[4].set_ylim(-1, 8)
    a[4].set_ylabel("Grid import (MW)")
    pk = tr.pg_mw[(t >= t_f) & (t < t_clr)].max()
    if pk > 8:
        a[4].annotate(f"fault-interval peak {pk:.0f} MW (off scale)", xy=(t_clr, 7.6), xytext=(t_clr + 0.4, 6.6),
                      fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6, color="#6B6B6B"), color="#6B6B6B")
    for key, lab, c, ls in [("u_qRE", "PV reactive", "#009E73", "-"), ("u_pST", "BESS active", "#0072B2", "-"),
                            ("u_qGI", "GIC reactive", "#B8860B", "--"), ("u_sCL", "Load curtailment x5", "#CC79A7", ":")]:
        y = tr[key] * (5 if key == "u_sCL" else 1)
        a[5].step(t, y, where="post", color=c, ls=ls, label=lab)
    a[5].set_ylim(-1.1, 1.1)
    a[5].set_ylabel("Set-point (normalised)")
    a[5].legend(loc="lower right", ncol=2, fontsize=7)
    for i, ax in enumerate(a):
        shade_fault(ax, t_f, t_clr)
        time_axis(ax, label=i >= 4)
        letter(ax, "abcdef"[i])
    fig.suptitle(f"Fault {sc['fault_id']} ({sc['fault_type']}, bus {sc['fault_bus']}, {sc['rf_ohm']} ohm, "
                 f"{sc['duration_ms']:.0f} ms); PV {sc['renewable_level']}, load x{sc['load_level']}; "
                 f"grey = fault interval", fontsize=8, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, out, "fig08_operational_response", tr, log)


def fig09(out, cfg, log):
    tr = pd.read_csv(f"{out}/trace_proposed.csv")
    sc = json.load(open(f"{out}/trace_scenario.json"))
    tau = cfg["gssl"]["horizon_steps"]
    dt = cfg["run"]["dt"]
    t_f = cfg["run"]["fault_inception_s"]
    t_clr = t_f + sc["duration_ms"] / 1e3
    tt = tr.t.values[tau:]
    meas = tr.F_true.values[tau:]
    pred = tr.F_hat.values[:-tau]
    d = pd.DataFrame({"t_s": tt, "measured_F": meas, "predicted_F_made_100ms_earlier": pred})
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, (t0, t1, step) in zip(axs, [(0, 8, 1.0), (t_f - 0.3, t_clr + 1.2, 0.25)]):
        shade_fault(ax, t_f, t_clr)
        ax.plot(tt, meas, color="#4D4D4D", label="Measured")
        ax.plot(tt, pred, color="#0072B2", ls="--", label=f"GSSL prediction (made {tau * dt * 1e3:.0f} ms earlier)")
        ax.set_ylim(-0.02, 1.05)
        time_axis(ax, t0, t1, step)
    axs[0].set_ylabel("Fault-state index F (-)")
    axs[0].legend(loc="center right")
    axs[0].set_title(f"Predicted vs measured fault-state index (tau = {tau * dt * 1e3:.0f} ms)")
    axs[1].set_title("Zoom on fault and recovery")
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.tight_layout()
    save(fig, out, "fig09_predictive_fault_state", d, log)


def fig10(out, cfg, log):
    s = pd.read_csv(f"{out}/all_methods_summary.csv")
    order = ["Threshold control", "LSTM predictive control", "GNN predictive control", "Centralised DRL",
             "Without GSSL", "Without CMDI", "Proposed GSSL-CMDI"]
    s = s.set_index("method").loc[[m for m in order if m in s.method.values]].reset_index()
    imps = [("Voltage-recovery improvement (%)", "Voltage recovery"),
            ("Peak current-stress reduction (%)", "Current stress"),
            ("Peak grid-import reduction (%)", "Peak grid import"),
            ("Energy scheduling-cost reduction (%)", "Scheduling cost")]
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 3.0), gridspec_kw={"width_ratios": [1, 1.7]})
    x = np.arange(len(s))
    col = [COL[m] for m in s.method]
    e = np.vstack([s.success_rate_pct - s.success_ci_low, s.success_ci_high - s.success_rate_pct])
    axs[0].bar(x, s.success_rate_pct, color=col, width=0.7)
    axs[0].errorbar(x, s.success_rate_pct, yerr=e, fmt="none", ecolor="black", lw=0.8, capsize=2)
    axs[0].set_ylim(0, 100)
    axs[0].set_xticks(x)
    axs[0].set_xticklabels([SHORT[m] for m in s.method], rotation=45, ha="right")
    axs[0].set_ylabel("Fault-management success (%)")
    axs[0].set_title(f"Success, Wilson 95 % CI, n = {int(s.n_trials.iloc[0])}")
    w = 0.8 / len(s)
    rows = []
    for i, m in enumerate(s.method):
        for j, (k, lab) in enumerate(imps):
            v = s.loc[i, k]
            lo, hi = [float(z) for z in s.loc[i, k + " CI"].strip("[]").split(",")]
            axs[1].bar(j + (i - len(s) / 2 + 0.5) * w, v, width=w, color=COL[m],
                       label=SHORT[m] if j == 0 else None)
            axs[1].errorbar(j + (i - len(s) / 2 + 0.5) * w, v, yerr=[[v - lo], [hi - v]], fmt="none",
                            ecolor="black", lw=0.6, capsize=1)
            rows.append({"method": m, "metric": lab, "improvement_pct": v, "ci_low": lo, "ci_high": hi})
    axs[1].axhline(0, color="black", lw=0.6)
    axs[1].set_xticks(range(len(imps)))
    axs[1].set_xticklabels([l for _, l in imps])
    axs[1].set_ylim(min(-20, axs[1].get_ylim()[0]), 100)
    axs[1].set_ylabel("Improvement vs base case (%)")
    axs[1].set_title("Improvement over base case, bootstrap 95 % CI")
    axs[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7)
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.tight_layout()
    d = pd.concat([s[["method", "n_trials", "n_success", "success_rate_pct", "success_ci_low", "success_ci_high"]],
                   pd.DataFrame(rows)], ignore_index=True)
    save(fig, out, "fig10_fault_management_performance", d, log)


def _traces(out):
    m = {"Proposed GSSL-CMDI": "proposed", "Base (uncontrolled)": "base", "Threshold control": "threshold",
         "GNN predictive control": "gnn"}
    return {k: pd.read_csv(f"{out}/trace_{v}.csv") for k, v in m.items() if os.path.exists(f"{out}/trace_{v}.csv")}


def fig11(out, cfg, log):
    trs = _traces(out)
    sc = json.load(open(f"{out}/trace_scenario.json"))
    t_f = cfg["run"]["fault_inception_s"]
    t_clr = t_f + sc["duration_ms"] / 1e3
    fig, ax = plt.subplots(figsize=(PAGE_W * 0.62, 2.8))
    shade_fault(ax, t_f, t_clr)
    d = {}
    for name, tr in trs.items():
        ax.plot(tr.t, tr.vmin, color=COL[name], ls=LS[name], label=SHORT[name])
        d["t_s"] = tr.t
        d[f"vmin_{SHORT[name]}"] = tr.vmin
    for v in (0.90, 0.95):
        ax.axhline(v, color="#6B6B6B", lw=0.6, ls=(0, (2, 2)))
        ax.text(t_clr + 2.9, v + 0.004, f"{v:.2f} p.u.", fontsize=7, color="#6B6B6B", ha="right")
    ax.set_ylim(0.0, 1.06)
    time_axis(ax, t_f - 0.5, t_clr + 3.0, 0.5)
    ax.set_ylabel("Lowest bus voltage (p.u.)")
    ax.set_title("Voltage recovery after fault clearing")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    save(fig, out, "fig11_voltage_recovery", pd.DataFrame(d), log)


def fig12(out, cfg, log):
    trs = _traces(out)
    tr, base = trs["Proposed GSSL-CMDI"], trs["Base (uncontrolled)"]
    sc = json.load(open(f"{out}/trace_scenario.json"))
    t_f = cfg["run"]["fault_inception_s"]
    t_clr = t_f + sc["duration_ms"] / 1e3
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.8))
    ax = axs[0]
    shade_fault(ax, t_f, t_clr)
    ax.plot(tr.t, tr.p_pv_mw, color="#009E73", label="PV injected")
    ax.plot(tr.t, tr.p_bess_mw, color="#0072B2", label="BESS (+ discharge)")
    ax.plot(tr.t, tr.shed_mw, color="#CC79A7", ls=":", label="Curtailed demand")
    ax.set_ylim(-1.1, 2.5)
    ax.set_ylabel("Power (MW)")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("Resource dispatch by CMDI")
    time_axis(ax)
    ax = axs[1]
    shade_fault(ax, t_f, t_clr)
    ax.plot(base.t, base.pg_mw, color=COL["Base (uncontrolled)"], ls="--", label="Base case")
    ax.plot(tr.t, tr.pg_mw, color=COL["Proposed GSSL-CMDI"], label="GSSL-CMDI")
    ax.set_ylim(0, 8)
    ax.set_ylabel("Grid import (MW)")
    ax.set_title("Grid import with and without coordination")
    ax.legend(loc="upper right")
    time_axis(ax)
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.tight_layout()
    d = pd.DataFrame({"t_s": tr.t, "p_pv_mw": tr.p_pv_mw, "p_bess_mw": tr.p_bess_mw, "shed_mw": tr.shed_mw,
                      "p_grid_proposed_mw": tr.pg_mw, "p_grid_base_mw": base.pg_mw})
    save(fig, out, "fig12_energy_management", d, log)


def fig13(out, cfg, log):
    t = pd.read_csv(f"{out}/table7_energy_communication.csv")
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.9))
    x = np.arange(len(t))
    col = [COL.get(m, "#7A7A7A") for m in t.method]
    for ax, key, ci, lab in [(axs[0], "energy_J_per_trial", "energy_CI", "Computational energy (J per trial)"),
                             (axs[1], "messages_per_trial", "messages_CI", "Messages per trial")]:
        lo = np.array([float(s.strip("[]").split(",")[0]) for s in t[ci]])
        hi = np.array([float(s.strip("[]").split(",")[1]) for s in t[ci]])
        ax.bar(x, t[key], color=col, width=0.7)
        ax.errorbar(x, t[key], yerr=[t[key] - lo, hi - t[key]], fmt="none", ecolor="black", lw=0.7, capsize=2)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT.get(m, m) for m in t.method], rotation=45, ha="right")
        ax.set_ylabel(lab)
    axs[0].set_title(f"Energy source: {t.energy_source.iloc[0]}", fontsize=8)
    axs[1].set_title("Uplink + downlink messages (400 intervals)", fontsize=8)
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.tight_layout()
    save(fig, out, "fig13_energy_communication", t, log)


def fig14(out, cfg, log):
    path = f"{out}/opalrt_response.csv"
    src = "OPAL-RT HIL export"
    if os.path.exists(path):
        tr = pd.read_csv(path)
    else:
        tr = pd.read_csv(f"{out}/trace_proposed.csv")
        src = "software-in-the-loop run (replace with opalrt_response.csv)"
    sc = json.load(open(f"{out}/trace_scenario.json"))
    t_f = cfg["run"]["fault_inception_s"]
    t_clr = t_f + sc["duration_ms"] / 1e3
    fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.5))
    for ax, key, lab, lim in [(axs[0], "vmin", "Lowest bus voltage (p.u.)", (0, 1.1)),
                              (axs[1], "p_bess_mw", "BESS power (MW)", (-1.1, 1.1)),
                              (axs[2], "pg_mw", "Grid import (MW)", (-1, 8))]:
        shade_fault(ax, t_f, t_clr)
        ax.plot(tr.t, tr[key], color="#0072B2")
        ax.set_ylim(*lim)
        ax.set_ylabel(lab)
        time_axis(ax, 0, 8, 2.0)
    axs[0].set_title(f"Source: {src}", fontsize=7)
    for i, ax in enumerate(axs):
        letter(ax, "abc"[i])
    fig.tight_layout()
    save(fig, out, "fig14_realtime_response", tr[["t", "vmin", "p_bess_mw", "pg_mw"]], log)


def figS1(out, cfg, log):
    p = f"{out}/table10_sensitivity.csv"
    if not os.path.exists(p):
        return
    t = pd.read_csv(p)
    fig, axs = plt.subplots(2, 4, figsize=(PAGE_W, 4.0))
    labels = {"renewable": "PV availability (x rating)", "load": "Load multiplier (-)",
              "rf_ohm": "Fault resistance (ohm)", "duration_ms": "Fault duration (ms)"}
    for j, f in enumerate(labels):
        for m in ["Base (uncontrolled)", "Threshold control", "Proposed GSSL-CMDI"]:
            d = t[(t.factor == f) & (t.method == m)]
            if d.empty:
                continue
            x = d.level.astype(float)
            axs[0, j].plot(x, d.success_rate_pct, marker="o", ms=3, color=COL[m], ls=LS[m], label=SHORT[m])
            axs[1, j].plot(x, d.T_rec_s, marker="o", ms=3, color=COL[m], ls=LS[m])
        if f == "rf_ohm":
            for ax in axs[:, j]:
                ax.set_xscale("log")
        axs[1, j].set_xlabel(labels[f])
        axs[0, j].set_ylim(0, 105)
        axs[1, j].set_ylim(0, 3.1)
    axs[0, 0].set_ylabel("Success (%)")
    axs[1, 0].set_ylabel("Recovery time (s)")
    axs[0, 0].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    save(fig, out, "figS1_sensitivity", t, log)


def figS2(out, cfg, log):
    p = f"{out}/timing_records_sil.csv"
    if not os.path.exists(p):
        return
    r = pd.read_csv(p)
    dl = cfg["hil"]["control_deadline_ms"]
    e = r.t_e2e_us / 1e3
    fig, ax = plt.subplots(figsize=(PAGE_W * 0.55, 2.6))
    ax.hist(e, bins=60, color="#0072B2")
    ax.axvline(dl, color="black", lw=0.8, ls="--")
    ax.text(dl, ax.get_ylim()[1] * 0.9, f" deadline {dl:.0f} ms", fontsize=7)
    ax.set_xlim(0, dl * 1.1)
    ax.set_xlabel("End-to-end control time (ms)")
    ax.set_ylabel("Control cycles")
    ax.set_title(f"SIL end-to-end time, n = {len(r)} cycles, max {e.max():.2f} ms")
    fig.tight_layout()
    save(fig, out, "figS2_timing_distribution", r[["cycle", "t_e2e_us"]], log)


def run(cfg, out, log=print):
    style()
    for f in (fig08, fig09, fig10, fig11, fig12, fig13, fig14, figS1, figS2):
        try:
            f(out, cfg, log)
        except FileNotFoundError as e:
            log(f"  {f.__name__}: skipped ({e.filename} missing)")


if __name__ == "__main__":
    from run_all import load_config, log_to
    cfg = load_config()
    out = cfg["run"]["results_dir"]
    run(cfg, out, log_to(f"{out}/run_log.txt"))
