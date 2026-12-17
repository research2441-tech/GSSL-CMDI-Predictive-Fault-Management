"""
grid_model.py
Renewable-integrated distribution feeder used for the GSSL-CMDI study.

Plant: modified IEEE 33-bus radial feeder (12.66 kV) behind a 10 MVA, 6 %
substation transformer, three PV inverters, two battery energy storage
systems (BESS), three controllable loads and a grid-interface converter (GIC)
at the point of common coupling. All numerical data come from config.yaml.

Modelling level: positive-sequence phasor (RMS) representation integrated at
the control interval dt. Each step solves the radial network with
    (I + Z_r diag(y_sh)) V = V_s 1 - Z_r (I_cp(V) - I_conv(V))     (Eqs. 3a-3b)
where Z_r is the radial path-impedance matrix (source impedance included),
y_sh holds constant-impedance loads and the fault shunt, I_cp the
constant-power load currents and I_conv the current-limited converter
injections. Branch currents follow from the path (BIBC) matrix.

Dynamic elements:
  * Karlsson-Hill exponential-recovery loads (post-fault demand overshoot)
  * first-order converter set-point lags, converter current limiting with
    reactive-current priority under low voltage
  * battery state-of-charge evolution (Eq. 3c)
  * PV low-voltage ride-through (LVRT) trip envelope
  * optional resistive DC-link fault current limiter (fcl_assessment.py)
Faults use sequence-network equivalents: the positive-sequence network sees
the shunt Z_eq = R_f (3LG), Z_2 + R_f (LL), Z_2 + Z_0 + 3R_f (SLG),
Z_2 || (Z_0 + 3R_f) (LLG); phase currents on the faulted path are scaled by
the type-specific phase factor.
"""
import numpy as np
from scipy.linalg import lu_factor, lu_solve

ACTION_NAMES = ["c_RE", "q_RE", "p_ST", "q_ST", "s_CL", "q_GI"]
ACTION_LOW = np.array([0.0, 0.0, -1.0, 0.0, 0.0, -0.5])
ACTION_HIGH = np.array([0.3, 1.0, 1.0, 1.0, 0.2, 1.0])
ZERO_ACTION = np.zeros(6)


class Feeder:
    """Static network data, impedance matrices and the radial power-flow solver."""

    def __init__(self, cfg):
        self.cfg = cfg
        net = cfg["network"]
        vb, sb = net["v_base_kv"], net["s_base_mva"]
        self.sbase = sb
        self.zbase = vb ** 2 / sb
        self.ibase_a = sb * 1e3 / (np.sqrt(3.0) * vb)
        br = np.array(net["branches"], dtype=float)
        self.nb, self.nl = 33, br.shape[0]
        self.f = br[:, 0].astype(int) - 1
        self.t = br[:, 1].astype(int) - 1
        self.z = (br[:, 2] + 1j * br[:, 3]) / self.zbase
        self.rating = br[:, 4] / self.ibase_a              # ampacity (p.u.)
        self.up = -np.ones(self.nb, dtype=int)              # upstream branch of each bus
        for k in range(self.nl):
            self.up[self.t[k]] = k
        self.path = np.zeros((self.nl, self.nb))           # BIBC: branch k carries bus b current
        for b in range(self.nb):
            x = b
            while x != 0:
                k = self.up[x]
                self.path[k, b] = 1.0
                x = self.f[k]
        self.zs = (net["source_r_ohm"] + 1j * net["source_x_ohm"]) / self.zbase
        self.Zr = self.zs + (self.path.T * self.z) @ self.path
        self.R, self.X = self.Zr.real, self.Zr.imag
        self.vs = net["source_voltage_pu"]
        self.p_load = np.zeros(self.nb)
        self.q_load = np.zeros(self.nb)
        for b, p, q in net["loads"]:
            self.p_load[int(b) - 1] = p / 1e3 / sb
            self.q_load[int(b) - 1] = q / 1e3 / sb
        res = cfg["resources"]
        self.pv_bus = np.array([int(b) - 1 for b, _ in res["pv"]])
        self.pv_rating = np.array([r for _, r in res["pv"]], float) / sb
        self.pv_s = self.pv_rating * res["pv_s_over_p"]
        self.bess_bus = np.array([int(r[0]) - 1 for r in res["bess"]])
        self.bess_p = np.array([r[1] for r in res["bess"]], float) / sb
        self.bess_e = np.array([r[2] for r in res["bess"]], float) / sb   # p.u.-h
        self.bess_soc0 = np.array([r[3] for r in res["bess"]], float)
        self.bess_s = self.bess_p * res["bess_s_over_p"]
        self.cl_bus = np.array([int(b) - 1 for b in res["controllable_loads"]])
        self.gic_bus = int(res["gic"]["bus"]) - 1
        self.gic_q = res["gic"]["q_rating_mvar"] / sb
        self.v_low_cp = 0.7                                  # constant-power -> impedance below this

    # -----------------------------------------------------------------
    def fault_shunt(self, ftype, bus, rf_ohm):
        """Positive-sequence fault shunt admittance (sequence-network equivalent)."""
        z1 = self.Zr[bus, bus]
        z2 = z1
        z0 = self.cfg["fault_model"]["z0_over_z1"] * z1
        rf = rf_ohm / self.zbase + 1e-6
        if ftype == "3LG":
            zeq = rf
        elif ftype == "LL":
            zeq = z2 + rf
        elif ftype == "SLG":
            zeq = z2 + z0 + 3.0 * rf
        elif ftype == "LLG":
            zeq = z2 * (z0 + 3.0 * rf) / (z2 + z0 + 3.0 * rf) + rf
        else:
            raise ValueError(ftype)
        return 1.0 / zeq

    # -----------------------------------------------------------------
    def solve(self, y_sh, s_cp, cb, cp, cq, cilim, v0=None, tol=1e-7, maxit=60):
        """Radial power flow (Eqs. 3a-3b). Converter arrays: bus, P, Q, current limit (p.u.).
        Returns V, drawn bus currents, converter injected currents, converter S."""
        M = np.eye(self.nb) + self.Zr * y_sh[None, :]
        lu = lu_factor(M)
        V = np.full(self.nb, self.vs, dtype=complex) if v0 is None else v0.copy()
        damp = 1.0
        for it in range(maxit):
            vm = np.maximum(np.abs(V), 1e-4)
            k = np.minimum(1.0, (vm / self.v_low_cp) ** 2)
            i_cp = np.conj(s_cp / V) * k
            ig, sc = self._converter_currents(V, cb, cp, cq, cilim)
            inj = np.zeros(self.nb, dtype=complex)
            np.add.at(inj, cb, ig)
            vn = lu_solve(lu, self.vs - self.Zr @ (i_cp - inj))
            err = np.max(np.abs(vn - V))
            V = V + damp * (vn - V)
            if err < tol:
                break
            if it == 20:
                damp = 0.6
        vm = np.maximum(np.abs(V), 1e-4)
        k = np.minimum(1.0, (vm / self.v_low_cp) ** 2)
        i_cp = np.conj(s_cp / V) * k
        ig, sc = self._converter_currents(V, cb, cp, cq, cilim)
        inj = np.zeros(self.nb, dtype=complex)
        np.add.at(inj, cb, ig)
        i_drawn = y_sh * V + i_cp - inj
        return V, i_drawn, ig, sc

    @staticmethod
    def _converter_currents(V, cb, cp, cq, cilim):
        vb = V[cb]
        vm = np.maximum(np.abs(vb), 1e-4)
        ip, iq = cp / vm, cq / vm
        mag = np.hypot(ip, iq)
        over = mag > cilim
        qprio = vm < 0.9
        # reactive-current priority under low voltage (grid-code FRT behaviour)
        iq_l = np.clip(iq, -cilim, cilim)
        ip_room = np.sqrt(np.maximum(cilim ** 2 - iq_l ** 2, 0.0))
        ip_l = np.sign(ip) * np.minimum(np.abs(ip), ip_room)
        scale = np.where(mag > 0, cilim / np.maximum(mag, 1e-9), 1.0)
        ip = np.where(over, np.where(qprio, ip_l, ip * scale), ip)
        iq = np.where(over, np.where(qprio, iq_l, iq * scale), iq)
        ig = (ip - 1j * iq) * vb / vm
        sc = vm * (ip + 1j * iq)
        return ig, sc


# =====================================================================
def make_profiles(cfg, scen, n_steps, dt):
    """Seeded renewable-availability and load-multiplier trajectories."""
    rng = np.random.default_rng(scen["seed"])
    sc = cfg["scenarios"]
    t = np.arange(n_steps) * dt
    lvl = scen["renewable_level"]
    irr = np.full(n_steps, lvl)
    depth = rng.uniform(*scen.get("cloud_event_depth", sc["cloud_event_depth"])) * lvl
    t0 = rng.uniform(0.8, 2.0)
    dur = rng.uniform(0.8, 1.6)
    ramp = scen.get("cloud_ramp_s", 0.4)
    env = np.clip((t - t0) / ramp, 0, 1) * np.clip((t0 + dur + ramp - t) / ramp, 0, 1)
    irr = irr - depth * env
    ou = np.zeros(n_steps)
    for k in range(1, n_steps):
        ou[k] = ou[k - 1] * (1 - dt / 0.5) + scen.get("pv_ou_sigma", sc["pv_ou_sigma"]) * np.sqrt(dt) * rng.standard_normal() * 3
    irr = np.clip(irr + ou * lvl, 0.0, 1.0)
    lm = np.full(n_steps, scen["load_level"])
    step_t = rng.uniform(1.2, 2.4)
    lm = lm * (1 + rng.uniform(*sc["load_step"]) * (t >= step_t))
    ou = np.zeros(n_steps)
    for k in range(1, n_steps):
        ou[k] = ou[k - 1] * (1 - dt / 0.8) + scen.get("load_ou_sigma", sc["load_ou_sigma"]) * np.sqrt(dt) * rng.standard_normal() * 3
    lm = lm * (1 + ou)
    return irr, lm


def fault_by_id(cfg, fid):
    for f in cfg["faults"]:
        if f[0] == fid:
            return {"id": f[0], "type": f[1], "bus": int(f[2]) - 1, "rf_ohm": float(f[3]), "dur_ms": float(f[4])}
    raise KeyError(fid)


def make_scenarios(cfg, purpose="eval", seeds=None, faults=None, renewable=None, load=None,
                   rf_override=None, dur_override=None):
    """Full-factorial scenario list. purpose='eval' uses seeds disjoint from training."""
    sc = cfg["scenarios"]
    seeds = sc["seeds_per_case"] if seeds is None else seeds
    faults = [f[0] for f in cfg["faults"]] if faults is None else faults
    renewable = sc["renewable_levels"] if renewable is None else renewable
    load = sc["load_levels"] if load is None else load
    base = sc["evaluation_seed_offset"] if purpose == "eval" else 0
    out = []
    n = 0
    for fi, fid in enumerate(faults):
        for ri, r in enumerate(renewable):
            for li, l in enumerate(load):
                for s in range(seeds):
                    fault = fault_by_id(cfg, fid)
                    if rf_override is not None:
                        fault["rf_ohm"] = float(rf_override)
                    if dur_override is not None:
                        fault["dur_ms"] = float(dur_override)
                    seed = base + 7919 * (fi + 1) + 104729 * ri + 1299709 * li + 15485863 * s + 31 * n
                    out.append({"trial": n, "fault": fault, "renewable_level": float(r), "load_level": float(l),
                                "seed": int(seed % (2 ** 31 - 1)), "rep": s})
                    n += 1
    return out


# =====================================================================
class GridPlant:
    """Time-stepped closed-loop plant. step(u) applies the normalised action
    u = [c_RE, q_RE, p_ST, q_ST, s_CL, q_GI] and returns measurements."""

    def __init__(self, cfg, feeder, scenario, fcl=False):
        self.cfg, self.fd, self.sc = cfg, feeder, scenario
        self.dt = cfg["run"]["dt"]
        self.n_steps = int(round(cfg["run"]["horizon_s"] / self.dt))
        self.t_f = cfg["run"]["fault_inception_s"]
        f = scenario["fault"]
        self.fault = f
        self.t_clr = self.t_f + f["dur_ms"] / 1e3
        self.y_f = feeder.fault_shunt(f["type"], f["bus"], f["rf_ohm"])
        self.k_phase = cfg["fault_model"]["phase_current_factor"][f["type"]]
        self.fault_path = feeder.path[:, f["bus"]] > 0
        self.irr, self.lm = make_profiles(cfg, scenario, self.n_steps, self.dt)
        self.rng = np.random.default_rng(scenario["seed"] + 17)
        self.fcl = fcl
        ld = cfg["network"]["load_dynamics"]
        self.ld = ld
        res = cfg["resources"]
        self.lvrt = np.array(res["pv_lvrt"], float)
        self.lim = cfg["limits"]
        obj = cfg["objective"]
        self.prices = (obj["price_grid_usd_kwh"], obj["price_bess_usd_kwh"],
                       obj["price_shed_usd_kwh"], obj["price_curt_usd_kwh"])
        self.reset()

    # -----------------------------------------------------------------
    def reset(self):
        fd = self.fd
        self.k = 0
        self.pv_on = np.ones(len(fd.pv_bus), bool)
        self.lvrt_timer = np.zeros((len(fd.pv_bus), len(self.lvrt)))
        self.act = ZERO_ACTION.copy()               # lagged actual normalised set-points
        self.soc = fd.bess_soc0.copy()
        self.xp = np.zeros(fd.nb)
        self.xq = np.zeros(fd.nb)
        self.V = None
        self.fcl_ins = np.zeros(len(fd.pv_bus) + len(fd.bess_bus), bool)
        self.fcl_rel_t = np.full(len(fd.pv_bus) + len(fd.bess_bus), -1e9)
        self.conv_sat = np.zeros(len(fd.pv_bus) + len(fd.bess_bus), bool)
        self.cost = np.zeros(4)
        self.energy_mwh = {"grid_import": 0.0, "bess_throughput": 0.0, "shed": 0.0, "curtailed": 0.0}
        # settle the initial operating point with u = 0
        for _ in range(30):
            out = self._network(self.act, 0, apply_fault=False)
            vm = np.abs(out["V"])
            p0, q0 = self._p0q0(0, self.act)
            self.xp = self.ld["kp"] * p0 * (vm ** self.ld["alpha_s"] - vm ** self.ld["alpha_t"])
            self.xq = self.ld["kq"] * q0 * (vm ** self.ld["alpha_s"] - vm ** self.ld["alpha_t"])
        self.last = self._measure(out, 0)
        return self.last

    def _p0q0(self, k, act):
        fd = self.fd
        p0 = fd.p_load * self.lm[k]
        q0 = fd.q_load * self.lm[k]
        shed = np.zeros(fd.nb)
        shed[fd.cl_bus] = act[4]
        return p0 * (1 - shed), q0 * (1 - shed)

    def converter_limits(self, t):
        res = self.cfg["resources"]
        fd = self.fd
        lim = np.concatenate([np.full(len(fd.pv_bus), res["pv_current_limit_pu"]) * fd.pv_s,
                              np.full(len(fd.bess_bus), res["bess_current_limit_pu"]) * fd.bess_s])
        if self.fcl:
            c = self.cfg["fcl"]
            nom = lim.copy()
            low = c["converter_limit_pu"] * np.concatenate([fd.pv_s, fd.bess_s])
            rec = np.where(self.fcl_rel_t > 0, 1 - np.exp(-(t - self.fcl_rel_t) / c["recovery_tau_s"]), 1.0)
            lim = np.where(self.fcl_ins, low, np.where(self.fcl_rel_t > 0, low + (nom - low) * rec, nom))
        return lim

    def _network(self, act, k, apply_fault=True):
        fd = self.fd
        t = k * self.dt
        p0, q0 = self._p0q0(k, act)
        y_sh = (p0 - 1j * q0).astype(complex)
        fault_on = apply_fault and (self.t_f <= t < self.t_clr - 1e-9)
        if fault_on:
            y_sh = y_sh.copy()
            y_sh[self.fault["bus"]] += self.y_f
        s_cp = self.xp + 1j * self.xq
        p_av = fd.pv_rating * self.irr[k] * self.pv_on
        p_pv = (1 - act[0]) * p_av
        q_pv = act[1] * np.sqrt(np.maximum(fd.pv_s ** 2 - p_pv ** 2, 0)) * self.pv_on
        p_b = act[2] * fd.bess_p
        p_b = np.where((self.soc <= self.lim["soc_min"]) & (p_b > 0), 0.0, p_b)
        p_b = np.where((self.soc >= self.lim["soc_max"]) & (p_b < 0), 0.0, p_b)
        q_b = act[3] * np.sqrt(np.maximum(fd.bess_s ** 2 - p_b ** 2, 0))
        clim = self.converter_limits(t)
        cb = np.concatenate([fd.pv_bus, fd.bess_bus, [fd.gic_bus]])
        cp = np.concatenate([p_pv, p_b, [0.0]])
        cq = np.concatenate([q_pv, q_b, [act[5] * fd.gic_q]])
        cil = np.concatenate([np.where(self.pv_on, clim[:len(fd.pv_bus)], 1e-6), clim[len(fd.pv_bus):], [fd.gic_q]])
        V, idr, ig, sc = fd.solve(y_sh, s_cp, cb, cp, cq, cil, v0=self.V)
        ibr = fd.path @ idr
        ibr_mag = np.abs(ibr)
        if fault_on:
            i_f = np.abs(self.y_f * V[self.fault["bus"]])
            ibr_mag = ibr_mag + (self.k_phase - 1.0) * i_f * self.fault_path
        itot = idr.sum()
        s_grid = V[0] * np.conj(itot)
        nconv = len(fd.pv_bus) + len(fd.bess_bus)
        iconv = np.abs(ig[:nconv])
        return {"V": V, "ibr": ibr_mag, "s_grid": s_grid, "sc": sc, "iconv": iconv, "clim": clim,
                "p_av": p_av, "p_pv_set": p_pv, "p_b_set": p_b, "p0": p0, "q0": q0, "fault_on": fault_on,
                "cb": cb}

    # -----------------------------------------------------------------
    def step(self, u):
        fd, dt = self.fd, self.dt
        u = np.clip(np.asarray(u, float), ACTION_LOW, ACTION_HIGH)
        res = self.cfg["resources"]
        lags = np.array([res["pv_lag_s"], res["pv_lag_s"], res["bess_lag_s"], res["bess_lag_s"],
                         dt, res["gic"]["lag_s"]])
        a = 1 - np.exp(-dt / lags)
        self.act = self.act + a * (u - self.act)
        self.k += 1
        k = min(self.k, self.n_steps - 1)
        t = k * dt
        out = self._network(self.act, k)
        if self.fcl:                               # DC-FCL insertion (2 ms) acts within the same interval
            c = self.cfg["fcl"]
            nom = np.concatenate([fd.pv_s, fd.bess_s])
            vm0 = np.abs(out["V"])[out["cb"][:len(nom)]]
            new = (out["iconv"] >= c["trigger_pu"] * nom * 0.999) & (vm0 < 0.9) & ~self.fcl_ins
            if new.any():
                self.fcl_ins |= new
                self.fcl_rel_t = np.where(new, -1e9, self.fcl_rel_t)
                out = self._network(self.act, k)
        self.V = out["V"]
        vm = np.abs(out["V"])
        # --- dynamic states --------------------------------------------------
        ld = self.ld
        p0, q0 = out["p0"], out["q0"]
        self.xp += dt / ld["tp_s"] * (-self.xp + ld["kp"] * p0 * (vm ** ld["alpha_s"] - vm ** ld["alpha_t"]))
        self.xq += dt / ld["tq_s"] * (-self.xq + ld["kq"] * q0 * (vm ** ld["alpha_s"] - vm ** ld["alpha_t"]))
        npv = len(fd.pv_bus)
        p_b = out["sc"][npv:npv + len(fd.bess_bus)].real
        dis, ch = np.maximum(p_b, 0), np.maximum(-p_b, 0)
        self.soc += (ch * res["bess_eta_ch"] - dis / res["bess_eta_dis"]) * dt / 3600.0 / fd.bess_e
        self.soc = np.clip(self.soc, 0.0, 1.0)
        vpv = vm[fd.pv_bus]
        for j, (vu, tmax) in enumerate(self.lvrt):
            below = vpv < vu
            self.lvrt_timer[:, j] = np.where(below, self.lvrt_timer[:, j] + dt, 0.0)
            self.pv_on &= ~(self.lvrt_timer[:, j] > tmax)
        if self.fcl:                               # release after clearing, recovery with tau
            vm_c = vm[out["cb"][:len(self.fcl_ins)]]
            release = self.fcl_ins & (vm_c > 0.9) & (not out["fault_on"])
            self.fcl_rel_t = np.where(release, t, self.fcl_rel_t)
            self.fcl_ins &= ~release
        # --- energy-scheduling cost ----------------------------------------
        h = dt / 3600.0
        pg = out["s_grid"].real * fd.sbase
        shed_mw = (fd.p_load * self.lm[k] * self.act[4])[fd.cl_bus].sum() * fd.sbase
        curt_mw = (out["p_av"] * self.act[0]).sum() * fd.sbase
        bthr = np.abs(p_b).sum() * fd.sbase
        e = np.array([max(pg, 0) * h, bthr * h, shed_mw * h, curt_mw * h])
        self.cost += 1e3 * e * np.array(self.prices)
        for key, val in zip(self.energy_mwh, e):
            self.energy_mwh[key] += val
        self.last = self._measure(out, k)
        return self.last

    # -----------------------------------------------------------------
    def _measure(self, out, k):
        fd = self.fd
        nm = self.cfg["network"]["measurement_noise"]
        vm = np.abs(out["V"])
        loading = out["ibr"] / fd.rating
        npv, nbs = len(fd.pv_bus), len(fd.bess_bus)
        sc = out["sc"]
        # P/Q demand of each bus (Karlsson-Hill + impedance part)
        pd = self.xp + out["p0"] * vm ** 2
        qd = self.xq + out["q0"] * vm ** 2
        noise = self.rng.standard_normal
        meas = {
            "t": k * self.dt,
            "k": k,
            "V": vm + nm["voltage_pu"] * noise(fd.nb),
            "loading": loading * (1 + nm["current_rel"] * noise(fd.nl)),
            "P_grid": out["s_grid"].real * (1 + nm["power_rel"] * noise()),
            "Q_grid": out["s_grid"].imag * (1 + nm["power_rel"] * noise()),
            "pv_P": sc[:npv].real, "pv_Q": sc[:npv].imag, "pv_avail": out["p_av"].copy(),
            "pv_I": out["iconv"][:npv] / fd.pv_s, "pv_on": self.pv_on.copy(),
            "bess_P": sc[npv:npv + nbs].real, "bess_Q": sc[npv:npv + nbs].imag,
            "bess_I": out["iconv"][npv:] / fd.bess_s, "soc": self.soc.copy(),
            "gic_Q": sc[-1].imag,
            "P_dem": pd * (1 + nm["power_rel"] * noise(fd.nb)),
            "Q_dem": qd * (1 + nm["power_rel"] * noise(fd.nb)),
            "irr": self.irr[k], "lm": self.lm[k],
            "act": self.act.copy(),
            "fcl_active": self.fcl_ins.copy() if self.fcl else np.zeros(npv + nbs, bool),
            "conv_limit": out["clim"].copy(),
            # ground truth (not visible to controllers)
            "true_V": vm, "true_loading": loading, "fault_on": out["fault_on"],
            "true_P_grid": out["s_grid"].real,
        }
        return meas

    def phase_truth(self, t):
        if t < self.t_f:
            return "pre"
        if t < self.t_clr:
            return "fault"
        return "post"
