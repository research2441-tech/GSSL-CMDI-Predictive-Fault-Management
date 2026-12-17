"""
cmdi_controller.py
Constrained Multi-Agent Decision Intelligence (CMDI), Section 5, Eq. (6):

    u*_t = argmin_{u in U_t} [ (1-k) J(z_t(u)) + k J(z^_{t+tau}(u)) + lambda ||(u - u_{t-1}) / Delta_u||^2 ]
    s.t.  z_min(phase) <= z_t(u), z^_{t+tau}(u) <= z_max(phase)                   (Eq. 3)

Agents and discrete action sets (ranges and resolution from config.cmdi.agents):
    renewable agent : c_RE in {0,0.1,0.2,0.3} (curtailment) x q_RE in {0,.25,...,1} (var headroom) -> 20
    storage agent   : p_ST in {-1,-0.75,...,1} (x P_rated) x q_ST in {0,0.5,1}              -> 27
    load agent      : s_CL in {0,0.05,...,0.20} (fraction of controllable demand)           ->  5
    grid agent      : q_GI in {-0.5,-0.25,...,1} (x Q_rated of the GIC)                     ->  7
    full joint candidate set |U| = 20 x 27 x 5 x 7 = 18 900
Numerical solution (exact for the discretised problem):
    1. each agent pre-screens its local set against its device constraints
       (ramp limits, SoC reserve, ratings)                -> local feasible sets
    2. joint candidates = Cartesian product of local sets (typ. 300-3 400)
    3. operating variables of every candidate are obtained from the predicted
       state plus linearised power-flow sensitivities
           z(u) = z^ + S_t (u - u_{t-1}),   S_t from the radial impedance matrix
    4. constraint screening (Eq. 3) with phase-dependent limits
    5. argmin of the objective over the feasible candidates (ties -> smaller move)
Empty feasible set (fallback): the candidate with the minimum total normalised
constraint violation is applied (ties broken by the objective). Device limits
are never relaxed because they are enforced in step 1; only network limits
(voltage, branch loading, grid exchange) can remain violated, and every such
interval is logged as a fallback event.
Event-triggered re-optimisation (energy saving): in the normal phase the
previous action is held unless the predicted state moves by more than the
trigger thresholds, the constraint margin becomes small, or the heartbeat
expires. In fault and recovery phases the optimisation runs every interval.
"""
import itertools
import numpy as np

AGENTS = {"renewable": [0, 1], "storage": [2, 3], "load": [4], "grid": [5]}
AGENT_ORDER = ["renewable", "storage", "load", "grid"]
RANGE = np.array([0.3, 1.0, 2.0, 1.0, 0.2, 1.5])


def _grid(lo, hi, step):
    return np.round(np.arange(lo, hi + 1e-9, step), 6)


class ActionSpace:
    def __init__(self, cfg):
        a = cfg["cmdi"]["agents"]
        self.local = {
            "renewable": np.array(list(itertools.product(_grid(*a["renewable"]["c_RE"]), _grid(*a["renewable"]["q_RE"])))),
            "storage": np.array(list(itertools.product(_grid(*a["storage"]["p_ST"]), _grid(*a["storage"]["q_ST"])))),
            "load": _grid(*a["load"]["s_CL"])[:, None],
            "grid": _grid(*a["grid"]["q_GI"])[:, None],
        }
        r = cfg["cmdi"]["ramp_per_interval"]
        self.ramp = np.array([r["c_RE"], r["q_RE"], r["p_ST"], r["q_ST"], r["s_CL"], r["q_GI"]])
        self.full = self.joint({k: np.arange(len(v)) for k, v in self.local.items()})
        self.sizes = {k: len(v) for k, v in self.local.items()}

    def joint(self, sel):
        parts = [self.local[a][sel[a]] for a in AGENT_ORDER]
        idx = np.indices([len(p) for p in parts]).reshape(4, -1)
        return np.concatenate([parts[i][idx[i]] for i in range(4)], axis=1)


# =====================================================================
class Sensitivity:
    """Linearised (LinDistFlow-type) sensitivities of bus voltage, branch loading
    and grid import to the six normalised action components."""

    def __init__(self, feeder, graph):
        self.fd, self.g = feeder, graph

    def build(self, X, status, capability_aware=True):
        fd, g = self.fd, self.g
        V = np.maximum(X[:fd.nb, 0], 0.3)
        BP = np.zeros((fd.nb, 6))
        BQ = np.zeros((fd.nb, 6))
        pv_on = status["pv_on"].astype(float)
        p_av = X[g.idx_pv, 4] * pv_on
        p_pv = X[g.idx_pv, 2]
        np.add.at(BP[:, 0], fd.pv_bus, -p_av)
        npv = len(fd.pv_bus)
        cap = np.ones(npv + len(fd.bess_bus))
        if capability_aware:                       # converter capability (e.g. DC-FCL inserted)
            cap = np.clip(status["conv_limit"] / (1.2 * np.concatenate([fd.pv_s, fd.bess_s])), 0, 1)
        np.add.at(BQ[:, 1], fd.pv_bus, np.sqrt(np.maximum((cap[:npv] * fd.pv_s) ** 2 - p_pv ** 2, 0)) * pv_on)
        np.add.at(BP[:, 2], fd.bess_bus, fd.bess_p)
        p_b = X[g.idx_bess, 2]
        np.add.at(BQ[:, 3], fd.bess_bus, np.sqrt(np.maximum((cap[npv:] * fd.bess_s) ** 2 - p_b ** 2, 0)))
        np.add.at(BP[:, 4], fd.cl_bus, X[g.idx_cl, 5])
        np.add.at(BQ[:, 4], fd.cl_bus, np.maximum(X[g.idx_cl, 3], 0))
        BQ[fd.gic_bus, 5] += fd.gic_q
        SV = (fd.R @ BP + fd.X @ BQ) / V[:, None]
        pf = fd.path @ (-X[:fd.nb, 2])
        qf = fd.path @ (-X[:fd.nb, 3])
        sf = np.maximum(np.hypot(pf, qf), 1e-3)
        dP = -(fd.path @ BP)
        dQ = -(fd.path @ BQ)
        vfrom = V[fd.f]
        SL = (pf[:, None] * dP + qf[:, None] * dQ) / (sf * vfrom * fd.rating)[:, None]
        sG = -BP.sum(0)
        return SV, SL, sG, p_av


# =====================================================================
class Objective:
    """Unified objective of Eq. (2) with explicit, normalised cost terms (Eqs. 2a-2f)."""

    def __init__(self, cfg, feeder):
        o = cfg["objective"]
        self.w = np.array([o["weights"][k] for k in ["I", "V", "G", "C", "E", "M"]])
        self.ref_load = o["ref_loading"]
        self.ref_dv = o["ref_voltage_dev_pu"]
        self.ref_g = o["ref_grid_mw"]
        self.fd = feeder
        self.sb = feeder.sbase
        self.c = (o["price_grid_usd_kwh"], o["price_bess_usd_kwh"], o["price_shed_usd_kwh"], o["price_curt_usd_kwh"])
        self.c_ref = o["price_grid_usd_kwh"] * o["ref_grid_mw"] * 1e3            # $/h
        self.e_a = np.array([o["agent_update_energy_j"][a] for a in AGENT_ORDER])
        self.m_a = np.array([o["agent_update_messages"][a] for a in AGENT_ORDER])
        H = o["change_cost_horizon_intervals"]
        self.e_ref = H * self.e_a.sum()          # energy to update every agent at every interval over H intervals
        self.m_ref = H * self.m_a.sum()          # messages for the same reference schedule
        self.lam = cfg["cmdi"]["lambda_reg"]

    def terms(self, U, D, V, L, G, p_av, p_flex):
        JI = np.mean(L ** 2, 1) / self.ref_load ** 2                                   # (2a)
        JV = np.mean((V - 1.0) ** 2, 1) / self.ref_dv ** 2                             # (2b)
        g_mw = np.maximum(G, 0) * self.sb
        JG = g_mw / self.ref_g                                                         # (2c)
        cg, cb, cs, cc = self.c
        rate = 1e3 * (cg * g_mw + cb * np.abs(U[:, 2]) * self.fd.bess_p.sum() * self.sb
                      + cs * U[:, 4] * p_flex * self.sb + cc * U[:, 0] * p_av.sum() * self.sb)
        JC = rate / self.c_ref                                                         # (2d)
        chg = np.stack([np.any(np.abs(D[:, AGENTS[a]]) > 1e-9, 1) for a in AGENT_ORDER], 1).astype(float)
        JE = chg @ self.e_a / self.e_ref                                               # (2e)
        JM = chg @ self.m_a / self.m_ref                                               # (2f)
        return np.stack([JI, JV, JG, JC, JE, JM], 1)

    def total(self, T, D):
        return T @ self.w + self.lam * np.sum((D / RANGE) ** 2, 1)


def violation(V, L, G, lim, glim, sb, lmask=None, v_tol=0.0, l_tol=0.0):
    """Total normalised violation of Eq. (3) network limits for each candidate.
    lmask excludes branches handed to protection (fault-current carrying)."""
    v = (np.sum(np.maximum(lim["v_min"] - v_tol - V, 0), 1) + np.sum(np.maximum(V - lim["v_max"] - v_tol, 0), 1)) / 0.05
    over = np.maximum(L - lim["i_max"] - l_tol, 0)
    if lmask is not None:
        over = over * lmask
    v += np.sum(over, 1) / 0.1
    g = G * sb
    v += (np.maximum(g - glim[1], 0) + np.maximum(glim[0] - g, 0)) / 0.5
    return v


# =====================================================================
class CMDIController:
    """mode: 'cmdi' (hard constraints + fallback, proposed), 'soft' (centralised
    soft-penalty predictive control, benchmarks), 'independent' (agents decide
    separately with a soft penalty; 'Without CMDI' ablation).
    enumeration: 'pruned' (agent pre-screening, proposed) or 'full' (all 18 900
    joint candidates evaluated, device/ramp constraints applied afterwards)."""

    def __init__(self, cfg, feeder, graph, predictor, mode="cmdi", enumeration="pruned", trigger=True,
                 name="GSSL-CMDI", capability_aware=True):
        self.cfg, self.fd, self.g = cfg, feeder, graph
        self.pred = predictor
        self.mode, self.enumeration, self.trigger, self.name = mode, enumeration, trigger, name
        self.capability_aware = capability_aware
        self.space = ActionSpace(cfg)
        self.sens = Sensitivity(feeder, graph)
        self.obj = Objective(cfg, feeder)
        c = cfg["cmdi"]
        self.kappa = c["prediction_blend"]
        self.trig = (c["trigger_v_pu"], c["trigger_loading"], c["trigger_margin"], c["heartbeat_intervals"])
        self.lim = cfg["limits"]
        self.glim = (self.lim["grid_p_min_mw"], self.lim["grid_p_max_mw"])
        self.dt = cfg["run"]["dt"]
        self.soc_guard = c["soc_guard_intervals"]
        self.rho = cfg["objective"]["soft_penalty"]
        self.v_tol = c["pred_margin_v"]
        self.l_tol = c["pred_margin_loading"]
        self.tau = cfg["gssl"]["horizon_steps"]
        self.bias_corr = predictor is not None and predictor.__class__.__name__ == "OnlinePredictor"
        self.latency = cfg["communication"]["latency_intervals"]
        res = cfg["resources"]
        lags = np.array([res["pv_lag_s"], res["pv_lag_s"], res["bess_lag_s"], res["bess_lag_s"], self.dt,
                         res["gic"]["lag_s"]])
        self.a_lag = 1 - np.exp(-self.dt / lags)       # actuator model used for delay compensation
        self.reset()

    def reset(self):
        self.u = np.zeros(6)
        self.phase = "normal"
        self.t_clear = -1e9
        self.k_last = -10 ** 9
        self.z_last = None
        self.hist = []
        self.ue = np.zeros(6)
        self.u_hist = [np.zeros(6)] * (self.latency + 1)
        self.bias = None
        self.k_phase = 0
        if self.pred is not None:
            self.pred.reset()

    # -----------------------------------------------------------------
    def detect_phase(self, X, k):
        V, L, _ = self.g.network_view(X)
        t = k * self.dt
        old = self.phase
        if V.min() < self.lim["fault_detect_v"] or L.max() > 1.6:
            self.phase = "fault"
        elif self.phase == "fault":
            self.phase, self.t_clear = "recovery", t
        elif self.phase == "recovery" and t - self.t_clear > self.lim["recovery_phase_s"]:
            self.phase = "normal"
        if self.phase != old:
            self.k_phase = k
        return self.phase

    def correct_prediction(self, Vn, Ln, Gn, Vp, Lp, Gp, k):
        """Offset-free correction: subtract the (clipped, smoothed) error of the
        prediction made tau intervals ago for the present instant. Disabled in
        the fault phase and for tau intervals after any phase change."""
        self.hist.append((Vp.copy(), Lp.copy(), Gp))
        if len(self.hist) > self.tau + 1:
            self.hist.pop(0)
        if not self.bias_corr:
            return Vp, Lp, Gp
        if self.phase == "fault" or k - self.k_phase < self.tau or len(self.hist) <= self.tau:
            self.bias = None
            return Vp, Lp, Gp
        pv, pl, pg = self.hist[0]
        e = (np.clip(pv - Vn, -0.03, 0.03), np.clip(pl - Ln, -0.1, 0.1), float(np.clip(pg - Gn, -0.1, 0.1)))
        if self.bias is None:
            self.bias = e
        else:
            self.bias = tuple(0.7 * b + 0.3 * x for b, x in zip(self.bias, e))
        return Vp - self.bias[0], Lp - self.bias[1], Gp - self.bias[2]

    def local_sets(self, X):
        """Agent-level pre-screening of device constraints (ramp, SoC reserve)."""
        sp, g = self.space, self.g
        sel = {}
        for a in AGENT_ORDER:
            loc = sp.local[a]
            cols = AGENTS[a]
            ok = np.all(np.abs(loc - self.u[cols]) <= sp.ramp[cols] + 1e-9, 1)
            if a == "storage":
                soc = X[g.idx_bess, 6]
                e = self.fd.bess_e
                reserve = self.fd.bess_p * self.soc_guard * self.dt / 3600.0 / e
                can_dis = np.all(soc - reserve > self.lim["soc_min"])
                can_ch = np.all(soc + reserve < self.lim["soc_max"])
                ok &= ~((loc[:, 0] > 0) & ~can_dis) & ~((loc[:, 0] < 0) & ~can_ch)
            idx = np.where(ok)[0]
            if len(idx) == 0:
                idx = np.array([np.argmin(np.abs(loc - self.u[cols]).sum(1))])
            sel[a] = idx
        return sel

    # -----------------------------------------------------------------
    def step(self, X, A, status, k):
        xhat = self.pred.step(X, A)
        phase = self.detect_phase(X, k)
        lim = self.lim[phase]
        Vn, Ln, Gn = self.g.network_view(X)
        Vp, Lp, Gp = self.correct_prediction(Vn, Ln, Gn, *self.g.network_view(xhat), k)
        lmask = (Ln <= lim["i_max"]).astype(float) if phase == "fault" else None
        info = {"phase": phase, "n_cand": 0, "fallback": False, "optimised": False, "fault_state_hat": float(xhat[:, 7].max())}
        SV, SL, sG, p_av = self.sens.build(X, status, self.capability_aware)
        p_flex = X[self.g.idx_cl, 5].sum()
        if self.mode == "cmdi" and self.trigger and phase == "normal" and self.z_last is not None:
            hold = self.u[None]
            Dh = np.zeros((1, 6))
            vh = violation(Vp[None], Lp[None], np.array([Gp]), lim, self.glim, self.fd.sbase, None, self.v_tol, self.l_tol)
            margin = min(np.min(Vp - lim["v_min"]), np.min(lim["v_max"] - Vp), np.min(lim["i_max"] - Lp))
            dv = np.max(np.abs(Vp - self.z_last[0]))
            dl = np.max(np.abs(Lp - self.z_last[1]))
            if vh[0] <= 0 and margin > self.trig[2] and dv < self.trig[0] and dl < self.trig[1] and k - self.k_last < self.trig[3]:
                self._push()
                return self.u.copy(), xhat, info
        info["optimised"] = True
        self.k_last = k
        self.z_last = (Vp.copy(), Lp.copy())
        sp = self.space
        # delay compensation: the measurement reflects the applied set-points of `latency`
        # intervals ago (actuator lag model); the difference to the commanded action is added
        u_ref = self.u_hist[0]
        Vn = Vn + (self.u - u_ref) @ SV.T
        Ln = Ln + (self.u - u_ref) @ SL.T
        Gn = Gn + (self.u - u_ref) @ sG
        Vp = Vp + (self.u - u_ref) @ SV.T
        Lp = Lp + (self.u - u_ref) @ SL.T
        Gp = Gp + (self.u - u_ref) @ sG
        if self.mode == "independent":
            return self._independent(X, xhat, (Vp, Lp, Gp), SV, SL, sG, p_av, p_flex, lim, info, lmask)
        sel = self.local_sets(X)
        if self.enumeration == "full":
            U = sp.full
            ok = np.all(np.abs(U - self.u) <= sp.ramp + 1e-9, 1)
            st = sp.local["storage"][sel["storage"]]
            ok &= (np.abs(U[:, None, 2:4] - st[None]) < 1e-9).all(-1).any(1)
        else:
            U = sp.joint(sel)
            ok = np.ones(len(U), bool)
        D = U - self.u
        nb, nl = len(Vn), len(Ln)
        Z = D @ np.concatenate([SV, SL, sG[None]], 0).T                 # one product for all outputs
        Vn_c, Ln_c, Gn_c = Vn + Z[:, :nb], Ln + Z[:, nb:nb + nl], Gn + Z[:, -1]
        Vp_c, Lp_c, Gp_c = Vp + Z[:, :nb], Lp + Z[:, nb:nb + nl], Gp + Z[:, -1]
        Tn = self.obj.terms(U, D, Vn_c, Ln_c, Gn_c, p_av, p_flex)
        Tp = self.obj.terms(U, D, Vp_c, Lp_c, Gp_c, p_av, p_flex)
        J = (1 - self.kappa) * self.obj.total(Tn, D) + self.kappa * self.obj.total(Tp, D)
        viol = (violation(Vn_c, Ln_c, Gn_c, lim, self.glim, self.fd.sbase, lmask)
                + violation(Vp_c, Lp_c, Gp_c, lim, self.glim, self.fd.sbase, lmask, self.v_tol, self.l_tol))
        info["n_cand"] = int(len(U))
        if self.mode == "soft":
            score = J + self.rho * viol
            score[~ok] = np.inf
            i = int(np.argmin(score))
        else:
            feas = ok & (viol <= 1e-9)
            if feas.any():
                Jf = np.where(feas, J, np.inf)
                i = int(np.argmin(Jf))
            else:                                                    # fallback: minimum violation
                info["fallback"] = True
                vv = np.where(ok, viol, np.inf)
                vmin = vv.min()
                cand = vv <= vmin * (1 + 1e-6) + 1e-9
                i = int(np.argmin(np.where(cand, J, np.inf)))
        info["J_terms"] = ((1 - self.kappa) * Tn[i] + self.kappa * Tp[i]).tolist()
        self.u = U[i].copy()
        self._push()
        return self.u.copy(), xhat, info

    def _push(self):
        self.ue = self.ue + self.a_lag * (self.u - self.ue)
        self.u_hist.append(self.ue.copy())
        self.u_hist.pop(0)

    # -----------------------------------------------------------------
    def _independent(self, X, xhat, zp, SV, SL, sG, p_av, p_flex, lim, info, lmask):
        Vn, Ln, Gn = self.g.network_view(X)
        Vp, Lp, Gp = zp
        sel = self.local_sets(X)
        new = self.u.copy()
        n = 0
        for a in AGENT_ORDER:
            cols = AGENTS[a]
            loc = self.space.local[a][sel[a]]
            U = np.repeat(self.u[None], len(loc), 0)
            U[:, cols] = loc
            D = U - self.u
            Tn = self.obj.terms(U, D, Vn + D @ SV.T, Ln + D @ SL.T, Gn + D @ sG, p_av, p_flex)
            Tp = self.obj.terms(U, D, Vp + D @ SV.T, Lp + D @ SL.T, Gp + D @ sG, p_av, p_flex)
            J = (1 - self.kappa) * self.obj.total(Tn, D) + self.kappa * self.obj.total(Tp, D)
            viol = (violation(Vn + D @ SV.T, Ln + D @ SL.T, Gn + D @ sG, lim, self.glim, self.fd.sbase, lmask)
                    + violation(Vp + D @ SV.T, Lp + D @ SL.T, Gp + D @ sG, lim, self.glim, self.fd.sbase, lmask,
                                self.v_tol, self.l_tol))
            i = int(np.argmin(J + self.rho * viol))
            new[cols] = loc[i]
            n += len(loc)
        info["n_cand"] = n
        self.u = new
        self._push()
        return self.u.copy(), xhat, info
