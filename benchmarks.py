"""
benchmarks.py
Reference methods of Tables 6-7 and ablation variants of Tables 8-9.
All methods run on the identical plant, scenarios, action ranges, device
limits, sampling interval and measurement noise; only the decision logic,
predictor and communication policy differ.

  Base (uncontrolled)        no supervisory action: PV at unity power factor,
                             BESS idle, no load curtailment, GIC idle. Reference
                             value for every electrical improvement metric.
  Threshold control          rule-based fault-ride-through support (refs [1],[17]):
                             V_min < 0.90 -> full reactive support + BESS discharge,
                             V_min < 0.80 for > 0.2 s -> 20 % load curtailment,
                             V_max > 1.05 (with V_min > 0.95) -> curtailment +
                             absorption, release
                             when V_min > 0.95. Also the 'Reference configuration'
                             of the ablation study (no GSSL, no CMDI).
  LSTM predictive control    LSTM state forecaster (refs [5],[13]) + centralised
                             soft-penalty predictive control over the same ramp-
                             feasible joint action set, optimised every interval;
                             periodic communication.
  GNN predictive control     2-layer window GCN on a static adjacency (refs [18],[43])
                             + the same centralised soft-penalty controller.
  Centralised DRL            branching dueling deep Q-network (refs [6],[15]) with
                             one head per agent (20/27/5/7 actions), reward = -(Eq. 2)
                             - violation penalty; trained on training-seed scenarios.
  Without GSSL (ablation)    CMDI with a persistence predictor (x^ = x_t).
  Without CMDI (ablation)    GSSL + independent agents (no joint feasibility, soft
                             penalty, periodic communication).
  Dense reference R0         energy/communication reference for Table 7: the same
                             CMDI decision rule and candidate set, but with a
                             window-GCN (W = 10 snapshots re-processed every interval)
                             in place of the recurrent GSSL state, optimisation at
                             every interval (no event trigger) and periodic all-node
                             uplink with command broadcast every interval.
"""
import time
import numpy as np
import torch
import torch.nn as nn

from grid_model import GridPlant, ACTION_LOW, ACTION_HIGH
from cmdi_controller import CMDIController, ActionSpace, Objective, violation, AGENT_ORDER, AGENTS
from gssl_model import OnlinePredictor, PersistencePredictor


class UncontrolledController:
    name = "Base (uncontrolled)"

    def reset(self):
        pass

    def step(self, X, A, status, k):
        return np.zeros(6), None, {"phase": "-", "n_cand": 0, "fallback": False, "optimised": False}


class ThresholdController:
    name = "Threshold control"

    def __init__(self, cfg, graph):
        self.c = cfg["benchmarks"]["threshold"]
        self.g = graph
        self.dt = cfg["run"]["dt"]
        self.reset()

    def reset(self):
        self.u = np.zeros(6)
        self.low_time = 0.0
        self.mode = "idle"

    def step(self, X, A, status, k):
        V, L, G = self.g.network_view(X)
        vmin, vmax = V.min(), V.max()
        self.low_time = self.low_time + self.dt if vmin < self.c["v_shed"] else 0.0
        if vmin < self.c["v_low"]:
            self.mode = "support"
        elif self.mode == "support" and vmin > self.c["v_high"]:
            self.mode = "idle"
        if self.mode != "support":
            if vmax > 1.05:
                self.mode = "absorb"
            elif self.mode == "absorb" and vmax < 1.03:
                self.mode = "idle"
        u = np.zeros(6)
        if self.mode == "support":
            u[:] = [0.0, 1.0, 1.0, 1.0, self.u[4], 1.0]
            if self.low_time > 0.2:
                u[4] = 0.2
        elif self.mode == "absorb":
            u[:] = [0.3, 0.0, -1.0, 0.0, 0.0, -0.5]
        soc = X[self.g.idx_bess, 6]
        if u[2] > 0 and soc.min() < 0.12:
            u[2] = 0.0
        self.u = u
        return u.copy(), None, {"phase": "-", "n_cand": 0, "fallback": False, "optimised": True}


# =====================================================================
class BranchingQNet(nn.Module):
    def __init__(self, din, hidden, sizes):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.value = nn.Linear(hidden, 1)
        self.heads = nn.ModuleList([nn.Linear(hidden, n) for n in sizes])

    def forward(self, s):
        h = self.body(s)
        v = self.value(h)
        return [v + q - q.mean(-1, keepdim=True) for q in (hd(h) for hd in self.heads)]


class DRLController:
    name = "Centralised DRL"

    def __init__(self, cfg, feeder, graph, norm, net=None):
        self.cfg, self.fd, self.g, self.norm = cfg, feeder, graph, norm
        self.space = ActionSpace(cfg)
        self.sizes = [self.space.sizes[a] for a in AGENT_ORDER]
        self.din = graph.n * graph.nf + 3 + 6
        d = cfg["benchmarks"]["drl"]
        self.net = net if net is not None else BranchingQNet(self.din, d["hidden"], self.sizes)
        self.lim = cfg["limits"]
        self.dt = cfg["run"]["dt"]
        self.reset()

    def reset(self):
        self.u = np.zeros(6)
        self.phase = "normal"
        self.t_clear = -1e9

    def detect_phase(self, X, k):
        V, L, _ = self.g.network_view(X)
        t = k * self.dt
        if V.min() < self.lim["fault_detect_v"] or L.max() > 1.6:
            self.phase = "fault"
        elif self.phase == "fault":
            self.phase, self.t_clear = "recovery", t
        elif self.phase == "recovery" and t - self.t_clear > self.lim["recovery_phase_s"]:
            self.phase = "normal"
        return self.phase

    def state(self, X, k):
        ph = self.detect_phase(X, k)
        oh = np.array([ph == "normal", ph == "fault", ph == "recovery"], float)
        return np.concatenate([self.norm.fwd(X).ravel(), oh, self.u]).astype(np.float32)

    def decode(self, idx):
        return np.concatenate([self.space.local[a][i] for a, i in zip(AGENT_ORDER, idx)])

    @torch.no_grad()
    def act(self, s, eps=0.0, rng=None):
        if rng is not None and rng.random() < eps:
            return [int(rng.integers(n)) for n in self.sizes]
        q = self.net(torch.tensor(s)[None])
        return [int(x.argmax(-1)) for x in q]

    def step(self, X, A, status, k):
        s = self.state(X, k)
        idx = self.act(s)
        self.u = self.decode(idx)
        return self.u.copy(), None, {"phase": self.phase, "n_cand": 0, "fallback": False, "optimised": True}


def drl_reward(obj, lim_cfg, X, Xn, u, u_prev, graph, sb, penalty, phase):
    V, L, G = graph.network_view(Xn)
    D = (u - u_prev)[None]
    U = u[None]
    p_av = Xn[graph.idx_pv, 4]
    p_flex = Xn[graph.idx_cl, 5].sum()
    T = obj.terms(U, D, V[None], L[None], np.array([G]), p_av, p_flex)
    J = obj.total(T, D)[0]
    lim = lim_cfg[phase]
    v = violation(V[None], L[None], np.array([G]), lim, (lim_cfg["grid_p_min_mw"], lim_cfg["grid_p_max_mw"]), sb)[0]
    return -J - penalty * min(v, 5.0)


def train_drl(cfg, feeder, graph, norm, scenarios, log=print, episodes=None):
    d = cfg["benchmarks"]["drl"]
    episodes = d["episodes"] if episodes is None else episodes
    rng = np.random.default_rng(cfg["run"]["seed"] + 11)
    ctl = DRLController(cfg, feeder, graph, norm)
    target = BranchingQNet(ctl.din, d["hidden"], ctl.sizes)
    target.load_state_dict(ctl.net.state_dict())
    opt = torch.optim.Adam(ctl.net.parameters(), lr=d["lr"])
    obj = Objective(cfg, feeder)
    cap = d["buffer"]
    S = np.zeros((cap, ctl.din), np.float32)
    S2 = np.zeros((cap, ctl.din), np.float32)
    Aidx = np.zeros((cap, 4), np.int64)
    R = np.zeros(cap, np.float32)
    n, ptr, steps = 0, 0, 0
    hist = []
    t0 = time.time()
    for ep in range(episodes):
        sc = scenarios[ep % len(scenarios)]
        plant = GridPlant(cfg, feeder, sc)
        ctl.reset()
        meas = plant.last
        X = graph.node_features(meas)
        s = ctl.state(X, 0)
        eps = max(d["eps_end"], d["eps_start"] - (d["eps_start"] - d["eps_end"]) * ep / d["eps_decay_episodes"])
        ret = 0.0
        for k in range(1, plant.n_steps):
            idx = ctl.act(s, eps, rng)
            u_prev = ctl.u.copy()
            ctl.u = ctl.decode(idx)
            meas = plant.step(ctl.u)
            Xn = graph.node_features(meas)
            s2 = ctl.state(Xn, k)
            r = drl_reward(obj, cfg["limits"], X, Xn, ctl.u, u_prev, graph, feeder.sbase, d["violation_penalty"], ctl.phase)
            S[ptr], S2[ptr], Aidx[ptr], R[ptr] = s, s2, idx, r
            ptr = (ptr + 1) % cap
            n = min(n + 1, cap)
            s, X = s2, Xn
            ret += r
            steps += 1
            if n > 1000 and steps % d["train_every"] == 0:
                b = rng.integers(0, n, d["batch"])
                st, st2 = torch.tensor(S[b]), torch.tensor(S2[b])
                ai, rr = torch.tensor(Aidx[b]), torch.tensor(R[b])
                q = ctl.net(st)
                with torch.no_grad():
                    qn_online = ctl.net(st2)
                    qn_t = target(st2)
                    nxt = torch.stack([qt.gather(1, qo.argmax(1, keepdim=True)).squeeze(1)
                                       for qt, qo in zip(qn_t, qn_online)], 1).mean(1)
                    y = rr + d["gamma"] * nxt
                loss = sum(nn.functional.smooth_l1_loss(qd.gather(1, ai[:, j:j + 1]).squeeze(1), y)
                           for j, qd in enumerate(q)) / len(q)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ctl.net.parameters(), 5.0)
                opt.step()
            if steps % d["target_update_steps"] == 0:
                target.load_state_dict(ctl.net.state_dict())
        hist.append({"episode": ep + 1, "return": ret, "epsilon": eps})
        if (ep + 1) % 10 == 0:
            log(f"  [DRL] episode {ep + 1:4d}/{episodes}  return {np.mean([h['return'] for h in hist[-10:]]):9.2f}  "
                f"eps {eps:.2f}  ({time.time() - t0:.0f} s)")
    return ctl.net, hist


# =====================================================================
def build_methods(cfg, feeder, graph, models):
    """name -> (controller, communication mode). models: dict of trained predictors."""
    norm = models["norm"]
    gssl = lambda: OnlinePredictor(models["gssl"], norm, graph, "gssl")
    m = {}
    m["Base (uncontrolled)"] = (UncontrolledController(), "none")
    m["Threshold control"] = (ThresholdController(cfg, graph), "periodic")
    m["LSTM predictive control"] = (CMDIController(cfg, feeder, graph, OnlinePredictor(models["lstm"], norm, graph, "lstm"),
                                                   mode="soft", enumeration="pruned", trigger=False,
                                                   name="LSTM predictive control"), "periodic")
    m["GNN predictive control"] = (CMDIController(cfg, feeder, graph, OnlinePredictor(models["gnn"], norm, graph, "gnn"),
                                                  mode="soft", enumeration="pruned", trigger=False,
                                                  name="GNN predictive control"), "periodic")
    if models.get("drl") is not None:
        m["Centralised DRL"] = (DRLController(cfg, feeder, graph, norm, models["drl"]), "periodic")
    m["Without GSSL"] = (CMDIController(cfg, feeder, graph, PersistencePredictor(), mode="cmdi",
                                        enumeration="pruned", trigger=True, name="Without GSSL"), "event")
    m["Without CMDI"] = (CMDIController(cfg, feeder, graph, gssl(), mode="independent", trigger=False,
                                        name="Without CMDI"), "periodic")
    m["Dense reference R0"] = (CMDIController(cfg, feeder, graph, OnlinePredictor(models["gnn10"], norm, graph, "gnn"),
                                              mode="cmdi", enumeration="pruned", trigger=False,
                                              name="Dense reference R0"), "periodic")
    m["Proposed GSSL-CMDI"] = (CMDIController(cfg, feeder, graph, gssl(), mode="cmdi", enumeration="pruned",
                                              trigger=True, name="Proposed GSSL-CMDI"), "event")
    return m
