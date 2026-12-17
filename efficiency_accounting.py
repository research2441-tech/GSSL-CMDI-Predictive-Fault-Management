"""
efficiency_accounting.py
Communication-event counting, computational-energy measurement and analytic
computational complexity (Sections 7.6 and 7.11). Complexity (operation
counts that follow from the algorithm) and energy (measured during execution)
are reported in separate tables.

Communication model (one message = one node/agent data packet):
  uplink   periodic : every node reports every interval            -> 42 msgs/interval
           event    : node i reports when ||x_i - x_i^last||_inf > delta
                      or the heartbeat (25 intervals = 0.5 s) expires        (S7)
  downlink periodic : every agent receives its command every interval
           event    : an agent receives a command only when its set-point
                      changes; messages per agent = units x (command + ack)
Between event messages the controller holds the last received value
(zero-order hold), so the controller input error is bounded by delta.

Computational energy of a method in one trial
    E = sum_t P_cpu * t_cpu,t        (CPU time of the controller call)      (S8)
or, when Intel RAPL counters are readable, the package-energy difference
measured over the same calls. The measurement source is written to every
result file ('energy_source').
"""
import os
import time
import numpy as np

from cmdi_controller import AGENTS, AGENT_ORDER


class CommLayer:
    def __init__(self, cfg, graph, mode):
        self.mode = mode
        self.delta = cfg["communication"]["deadband"]
        self.hb = cfg["communication"]["heartbeat_intervals"]
        self.msg_a = np.array([cfg["objective"]["agent_update_messages"][a] for a in AGENT_ORDER])
        self.n = graph.n
        self.reset()

    def reset(self):
        self.X_last = None
        self.age = np.zeros(self.n, int)
        self.u_last = np.zeros(6)
        self.up = 0
        self.down = 0

    def uplink(self, X):
        if self.mode == "none":
            return X, 0
        if self.mode == "periodic" or self.X_last is None:
            self.X_last = X.copy()
            self.age[:] = 0
            n = self.n
        else:
            dev = np.max(np.abs(X - self.X_last), 1)
            send = (dev > self.delta) | (self.age >= self.hb)
            self.X_last[send] = X[send]
            self.age = np.where(send, 0, self.age + 1)
            n = int(send.sum())
        self.up += n
        return self.X_last.copy(), n

    def downlink(self, u):
        if self.mode == "none":
            return 0
        if self.mode == "periodic":
            n = int(self.msg_a.sum())
        else:
            chg = np.array([np.any(np.abs(u[AGENTS[a]] - self.u_last[AGENTS[a]]) > 1e-9) for a in AGENT_ORDER])
            n = int(self.msg_a[chg].sum())
        self.u_last = u.copy()
        self.down += n
        return n


class EnergyMeter:
    def __init__(self, cfg):
        self.p = cfg["energy"]["cpu_active_power_w"]
        self.path = cfg["energy"]["rapl_path"]
        self.rapl = os.access(self.path, os.R_OK)
        self.source = "RAPL package counter" if self.rapl else f"CPU time x {self.p:.1f} W"

    def _rapl(self):
        with open(self.path) as f:
            return int(f.read()) * 1e-6

    def start(self):
        self.c0 = time.process_time_ns()
        self.w0 = time.perf_counter_ns()
        if self.rapl:
            self.e0 = self._rapl()

    def stop(self):
        cpu = (time.process_time_ns() - self.c0) * 1e-9
        wall = (time.perf_counter_ns() - self.w0) * 1e-9
        e = (self._rapl() - self.e0) if self.rapl else self.p * cpu
        return cpu, wall, e


# =====================================================================
def complexity_table(graph, models, n_cand):
    """Multiply-accumulate (MAC) counts per control interval, from the algorithm
    definitions. n_cand: dict method -> mean number of evaluated candidates."""
    N, F, T = graph.n, graph.nf, graph.ntype
    nnz = 2 * graph.n_edges + N
    din = F + T
    d = models["gssl"].latent
    nz = 33 + 32 + 1
    rows = []
    gssl = nnz * din + N * din * d + N * d * d + N * F * d + N * d * F + N * din * F
    rows.append({"component": "GSSL state transition + prediction (Eqs. 4-5)",
                 "order": "O(|E| d_in + N d_in d + N d^2 + N d F)", "MACs_per_interval": int(gssl)})
    h = models["lstm"].lstm.hidden_size
    lstm = 4 * (N * F * h + h * h) + h * N * F
    rows.append({"component": "LSTM forecaster", "order": "O(4(NF h + h^2) + h NF)", "MACs_per_interval": int(lstm)})
    for key, label in (("gnn", "Window GCN (W=5)"), ("gnn10", "Window GCN (W=10), dense reference")):
        mdl = models[key]
        W, hd = mdl.window, mdl.l1.out_features
        gi = W * F + T
        mac = nnz * gi + N * gi * hd + nnz * hd + N * hd * hd + N * hd * F + N * F * F
        rows.append({"component": label, "order": "O(|E| W F + N W F h + N h^2)", "MACs_per_interval": int(mac)})
    sens = 2 * 33 * 33 * 6 + 2 * 32 * 33 * 6
    rows.append({"component": "Sensitivity matrices S_t", "order": "O(n_b^2 n_u)", "MACs_per_interval": int(sens)})
    for name, k in n_cand.items():
        mac = 2 * k * (6 * nz + 3 * nz)
        rows.append({"component": f"Candidate evaluation - {name}", "order": "O(K (n_u + c) n_z)",
                     "MACs_per_interval": int(mac), "mean_candidates": float(k)})
    rows.append({"component": "Constraint screening", "order": "O(K n_z)", "MACs_per_interval": None})
    rows.append({"component": "Communication", "order": "O(N) uplink + O(A) downlink per interval",
                 "MACs_per_interval": None})
    return rows
