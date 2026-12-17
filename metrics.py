"""
metrics.py
Success criterion, performance-metric formulas, reference values and
statistical uncertainty (Editor comment 1, Reviewer 3 comment 2).

Trial success (all three conditions, evaluated on the true plant variables):
  C1 voltage recovery : min_i V_i >= 0.90 p.u. for t >= t_clr + 0.5 s,
                        min_i V_i >= 0.95 p.u. for t >= t_clr + 2.0 s and
                        max_i V_i <= 1.05 p.u. for t >= t_clr + 0.5 s
  C2 current limits   : max_l I_l/I_l,rated <= 1.20 on [t_clr+0.5, t_clr+2.0] s
                        and <= 1.00 for t >= t_clr + 2.0 s
  C3 grid exchange    : -1.0 MW <= P_grid <= 4.5 MW for t >= t_clr + 0.5 s
Success rate  SR = n_success / n_trials,  95 % Wilson score interval     (Eq. 10)

Per-trial metrics (reference value = the base case without supervisory control
under the identical scenario, i.e. same fault, profiles and seed):
  T_rec  voltage-recovery time: first t >= t_clr after which min_i V_i stays
         >= V_target until t_clr + 3 s (capped at 3 s), with
         V_target = min(0.95, V_pre - 0.01) and V_pre the mean pre-fault
         minimum bus voltage over [t_f - 0.5 s, t_f)                      (S1)
  IVD    integrated voltage deficit  int_{t_clr}^{t_clr+3} mean_i max(0, 0.95 - V_i) dt            (S2)
  CS     peak current stress  max_{t in [t_clr, t_clr+2]} max_l I_l/I_l,rated  (S3)
  PGI    peak grid import  max_{t >= t_clr} P_grid  (MW)                    (S4)
  ESC    energy-scheduling cost  sum_t (c_g P_grid^+ + c_b |P_b| + c_s P_shed + c_c P_curt) dt  ($)  (S5)
Improvement of method m:  Delta_m = 100 (mean(M_ref) - mean(M_m)) / mean(M_ref)    (S6)
Uncertainty: paired bootstrap over trials (2000 resamples, percentile 95 % CI);
paired Wilcoxon signed-rank (continuous) and exact McNemar (success) tests
against the proposed method with Holm correction.
"""
import numpy as np
from scipy import stats


def trial_metrics(log, t_clr, cfg, plant):
    s = cfg["success"]
    w = cfg["run"]["recovery_window_s"]
    t = log["t"]
    vmin, vmax, lmax, pg = log["vmin"], log["vmax"], log["lmax"], log["pg_mw"]
    post1 = t >= t_clr + s["t1_s"]
    post2 = t >= t_clr + s["t2_s"]
    mid = post1 & ~post2
    c1 = (np.all(vmin[post1] >= s["v_recover_1"]) and np.all(vmin[post2] >= s["v_recover_2"])
          and np.all(vmax[post1] <= s["v_max"]))
    c2 = np.all(lmax[mid] <= s["i_emergency"]) and np.all(lmax[post2] <= s["i_continuous"])
    lim = cfg["limits"]
    c3 = np.all((pg[post1] >= lim["grid_p_min_mw"]) & (pg[post1] <= lim["grid_p_max_mw"]))
    win = (t >= t_clr) & (t <= t_clr + w)
    t_f = cfg["run"]["fault_inception_s"]
    v_pre = vmin[(t >= t_f - 0.5) & (t < t_f)].mean()
    v_target = min(s["v_recover_2"], v_pre - 0.01)
    tw, vw = t[win], vmin[win]
    bad = np.where(vw < v_target)[0]
    t_rec = 0.0 if len(bad) == 0 else min(w, tw[min(bad[-1] + 1, len(tw) - 1)] - t_clr)
    if len(bad) and bad[-1] == len(tw) - 1:
        t_rec = w
    dt = cfg["run"]["dt"]
    ivd = float(np.sum(log["vdef"][win]) * dt)
    cs_win = (t >= t_clr) & (t <= t_clr + 2.0)
    fault = (t >= cfg["run"]["fault_inception_s"]) & (t < t_clr)
    return {
        "success": bool(c1 and c2 and c3), "C1_voltage": bool(c1), "C2_current": bool(c2), "C3_grid": bool(c3),
        "T_rec_s": float(t_rec), "V_target_pu": float(v_target), "IVD_pu_s": ivd,
        "current_stress": float(lmax[cs_win].max()),
        "fault_interval_peak_loading": float(lmax[fault].max()) if fault.any() else np.nan,
        "peak_grid_import_mw": float(pg[t >= t_clr].max()),
        "cost_usd": float(plant.cost.sum()),
        "grid_import_mwh": plant.energy_mwh["grid_import"],
        "bess_throughput_mwh": plant.energy_mwh["bess_throughput"],
        "shed_mwh": plant.energy_mwh["shed"], "curtailed_mwh": plant.energy_mwh["curtailed"],
        "pv_tripped": int((~plant.pv_on).sum()),
    }


def wilson_ci(k, n, conf=0.95):
    if n == 0:
        return np.nan, np.nan
    z = stats.norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def improvement(ref, val):
    ref, val = np.asarray(ref, float), np.asarray(val, float)
    m = ref.mean()
    return 100.0 * (m - val.mean()) / m if m != 0 else np.nan


def bootstrap_improvement(ref, val, B=2000, conf=0.95, seed=0):
    ref, val = np.asarray(ref, float), np.asarray(val, float)
    rng = np.random.default_rng(seed)
    n = len(ref)
    idx = rng.integers(0, n, (B, n))
    rm, vm = ref[idx].mean(1), val[idx].mean(1)
    ok = rm != 0
    if ref.mean() == 0 or ok.sum() < 10:
        return np.nan, np.nan, np.nan                      # undefined when the reference value is zero
    d = 100.0 * (rm[ok] - vm[ok]) / rm[ok]
    a = (1 - conf) / 2
    return improvement(ref, val), float(np.quantile(d, a)), float(np.quantile(d, 1 - a))


def bootstrap_mean(val, B=2000, conf=0.95, seed=0):
    val = np.asarray(val, float)
    rng = np.random.default_rng(seed)
    m = val[rng.integers(0, len(val), (B, len(val)))].mean(1)
    a = (1 - conf) / 2
    return float(val.mean()), float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


def wilcoxon_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return 1.0
    try:
        return float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
    except ValueError:
        return 1.0


def mcnemar_p(sa, sb):
    sa, sb = np.asarray(sa, bool), np.asarray(sb, bool)
    b = int(np.sum(sa & ~sb))
    c = int(np.sum(~sa & sb))
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj
