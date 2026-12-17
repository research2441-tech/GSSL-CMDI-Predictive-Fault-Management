# Equation map: manuscript ↔ code

This file lists every equation used by the GSSL–CMDI framework, with its symbols, numerical values and the code that implements it. Equations (1)–(10) are numbered in the order they appear in the revised manuscript. Equation (7), the GSSL training loss, was missing from the earlier version and is restored here. Equations (S1)–(S9) are the evaluation formulas behind the reported metrics.

| Eq. | Content | Manuscript location | Code |
|---|---|---|---|
| (1) | Grid operating state | Sec. 3.2 | `graph_builder.py` → `GridGraph.node_features` |
| (2) | Unified objective, terms (2a)–(2f) | Sec. 3.3 | `cmdi_controller.py` → `Objective.terms`, `Objective.total` |
| (3) | Operating constraints, (3a)–(3d) | Sec. 3.4 | `grid_model.py` → `Feeder.solve`, `GridPlant.step`; `cmdi_controller.py` → `violation`, `local_sets` |
| (4) | GSSL latent-state transition | Sec. 4.2 | `gssl_model.py` → `GSSL.cell` |
| (5) | GSSL future-state prediction | Sec. 4.3 | `gssl_model.py` → `GSSL.cell` |
| (6) | CMDI constrained decision | Sec. 5.2 | `cmdi_controller.py` → `CMDIController.step` |
| (7) | GSSL training loss | Sec. 4.4 | `gssl_model.py` → `sequence_loss`, `train_sequence_model` |
| (8) | Normalised dynamic adjacency | Sec. 4.1 | `graph_builder.py` → `GridGraph.adjacency` |
| (9) | Node fault-state index | Sec. 4.1 | `graph_builder.py` → `GridGraph.node_features` |
| (10) | Success rate and Wilson interval | Sec. 7.3 | `metrics.py` → `trial_metrics`, `wilson_ci` |

---

## (1) Operating state

$$x_t=[V_t,\;I_t,\;P_t,\;Q_t,\;P^{RE}_t,\;P^{L}_t,\;SOC_t,\;F_t]^T$$

The state is stored per node as the 42 × 8 matrix $X_t$. The 42 nodes are the 33 buses, 3 PV units, 2 BESS units, 3 controllable loads and the GIC. Each feature is filled only on the node types where it exists (mask in `GridGraph.mask`).

## (2) Unified objective

$$J=\omega_1J_I+\omega_2J_V+\omega_3J_G+\omega_4J_C+\omega_5J_E+\omega_6J_M,\qquad \omega=[0.25,\,0.30,\,0.15,\,0.15,\,0.075,\,0.075]$$

| Term | Formula | Reference value | Weight |
|---|---|---|---|
| (2a) current stress | $J_I=\frac{1}{\lvert\mathcal L\rvert}\sum_{l}(I_l/I_l^{rated})^2 \,/\, 0.5^2$ | mean branch loading 0.5 | 0.25 |
| (2b) voltage deviation | $J_V=\frac{1}{\lvert\mathcal B\rvert}\sum_i (V_i-1)^2 \,/\, 0.05^2$ | 5 % RMS deviation | 0.30 |
| (2c) grid dependence | $J_G=\max(P_G,0)\,/\,3.715\ \text{MW}$ | base feeder demand | 0.15 |
| (2d) scheduling cost | $J_C=\dfrac{c_gP_G^{+}+c_b\lvert P_B\rvert+c_sP_{shed}+c_cP_{curt}}{c_g\cdot 3.715\ \text{MW}}$ | 445.8 \$/h | 0.15 |
| (2e) computational energy | $J_E=\sum_a \delta_a e_a \,/\, (H\sum_a e_a)$ | $H=10$ intervals | 0.075 |
| (2f) communication | $J_M=\sum_a \delta_a m_a \,/\, (H\sum_a m_a)$ | $H=10$ intervals | 0.075 |

Prices: $c_g$ = 0.12, $c_b$ = 0.02, $c_s$ = 0.50 and $c_c$ = 0.05 \$/kWh. $\delta_a=1$ when agent $a$'s set-point changes. Per-update energy $e_a$ = 0.020, 0.020, 0.010 and 0.010 J for the renewable, storage, load and grid agents. Messages per update $m_a$ = 6, 4, 6 and 2, counting one command and one acknowledgement per unit.

## (3) Operating constraints

$$z_{min}(\phi)\le z_t(u_t,x_t)\le z_{max}(\phi),\qquad u_t\in\mathcal U_t$$

(3a) Active-power balance, solved by the radial power flow at every step:

$$P_G+\sum_{j}P^{PV}_j+\sum_{b}P^{B}_b=\sum_i P^{L}_i(1-s_i)+P_{loss}$$

(3b) Reactive-power balance:

$$Q_G+Q_{GIC}+\sum_jQ^{PV}_j+\sum_bQ^B_b=\sum_iQ^L_i(1-s_i)+Q_{loss}$$

(3c) State-of-charge evolution, with $\eta_{ch}=\eta_{dis}=0.95$, $E_b$ = 1.0 MWh and $\Delta t$ = 20 ms:

$$SOC_{t+1}=SOC_t+\frac{\left(\eta_{ch}P^{ch}_t-P^{dis}_t/\eta_{dis}\right)\Delta t}{E_b}$$

(3d) Numerical limits, where $\phi$ is the operating phase detected by the controller:

| Quantity | Normal | Fault | Recovery (2 s) |
|---|---|---|---|
| Bus voltage (p.u.) | 0.95 – 1.05 | ≥ 0 (FRT), ≤ 1.10 | 0.90 – 1.05 |
| Branch loading $I/I^{rated}$ | ≤ 1.00 | ≤ 2.00 (non-fault branches) | ≤ 1.20 |
| Grid exchange (MW) | −1.0 – 4.5 | −1.0 – 4.5 | −1.0 – 4.5 |
| SoC | 0.10 – 0.90 | 0.10 – 0.90 | 0.10 – 0.90 |
| BESS power | ±0.5 MW per unit | | |
| PV power / reactive power | $0\le P\le P_{avail}$, $\lvert Q\rvert\le\sqrt{S^2-P^2}$, $S=1.1P_{rated}$ | | |
| Converter current | 1.2 × rated (0.8 × rated while a DC-FCL is inserted) | | |
| Load curtailment | 0 – 20 % of controllable demand | | |
| GIC reactive power | −0.5 – 1.0 Mvar | | |
| Ramp per interval | $c_{RE}$ 0.1, $q_{RE}$ 0.5, $p_{ST}$ 0.5, $q_{ST}$ 0.5, $s_{CL}$ 0.05, $q_{GI}$ 0.5 | | |

The fault phase starts when any bus voltage drops below 0.8 p.u. or any branch loading exceeds 1.6. During that phase, branches already loaded above their short-time limit carry fault current. They are left to protection and excluded from the CMDI current constraint.

## (4) GSSL latent-state transition

$$h_{t+1}=\tanh\!\left(A_t\tilde X_tW_g+h_tW_s+r_tW_r+b\right),\qquad r_t=X_t-X_{t-1}$$

$\tilde X_t$ is the z-scored $X_t$ with the 5-type node one-hot appended, so $d_{in}=13$. The latent dimension is $d=32$. Weight shapes: $W_g$ 13 × 32, $W_s$ 32 × 32, $W_r$ 8 × 32.

## (5) GSSL prediction

$$\hat x_{t+\tau}=\psi\!\left(h_{t+1}W_p+\tilde X_tW_c+b_p\right),\qquad \tau=5\ \text{intervals}=100\ \text{ms}$$

$\psi$ is the identity on the seven continuous channels and the logistic function on $F$. Weight shapes: $W_p$ 32 × 8, $W_c$ 13 × 8.

## (6) CMDI decision

$$u_t^*=\arg\min_{u\in\mathcal U_t}\Big[(1-\kappa)J\big(z_t(u)\big)+\kappa J\big(\hat z_{t+\tau}(u)\big)+\lambda\Big\lVert\tfrac{u-u_{t-1}}{\Delta u}\Big\rVert_2^2\Big],\qquad \kappa=0.6,\ \lambda=0.05$$

with $z(u)=z+S_t(u-u_{ref})$. $S_t$ holds the linearised voltage, loading and grid-import sensitivities computed from the radial impedance matrix. $u_{ref}$ is the command whose effect the latency-delayed measurement shows.

The action set has ranges, resolution and size as follows:

| Agent | Variables (range, step) | Candidates |
|---|---|---|
| Renewable | $c_{RE}\in[0,0.3]$ step 0.1; $q_{RE}\in[0,1]$ step 0.25 | 20 |
| Storage | $p_{ST}\in[-1,1]$ step 0.25; $q_{ST}\in[0,1]$ step 0.5 | 27 |
| Load | $s_{CL}\in[0,0.2]$ step 0.05 | 5 |
| Grid | $q_{GI}\in[-0.5,1]$ step 0.25 | 7 |
| Joint | full set 18 900; after agent pre-screening typically 100 – 3 400 | |

The problem is solved exactly over the discretised set. The steps are: agent-level pre-screening against ramp and SoC limits, Cartesian product of the screened sets, vectorised evaluation, constraint screening, then the arg-min. If no candidate is feasible, the controller applies the candidate with the minimum total normalised violation of (3d), breaking ties by $J$. Device limits are never relaxed. Each such interval is counted as a fallback event.

## (7) GSSL training loss

$$\mathcal L=\frac{\sum M\odot(\hat x-x)^2_{[1:7]}}{\sum M}+\beta\,\mathrm{BCE}(\hat F,F),\qquad \beta=0.5$$

The loss is computed after a 10-interval burn-in. Training uses AdamW (learning rate 0.002, weight decay $10^{-4}$), gradient clipping at 1.0, truncated BPTT over 40-interval windows, batch size 16, and at most 40 epochs with early-stopping patience 6. The data split is 70/15/15 by trial.

## (8) Normalised dynamic adjacency

$$A_t=D_t^{-1/2}(W_t+I)D_t^{-1/2}$$

Branch edges have weight $w_{ij}(t)=s_{ij}(t)\lvert y_{ij}\rvert/\max\lvert y\rvert$. Resource edges have weight $w(t)=\text{online}(t)\cdot I_{lim}(t)/I_{lim,nom}$. $A_t$ is recomputed only when a breaker status, an LVRT trip or a converter capability changes.

## (9) Node fault-state index

$$F_i=\mathrm{clip}\!\left(\max\!\left(\frac{1-V_i}{0.3},\ \frac{L_i-1}{1.0}\right),0,1\right)$$

$L_i$ is the loading of the branch that feeds bus $i$. The global fault-state index is $\max_i F_i$.

## (10) Fault-management success

A trial is successful only if all three conditions hold:

- **C1:** $\min_iV_i\ge0.90$ for $t\ge t_{clr}+0.5$ s, $\min_iV_i\ge0.95$ for $t\ge t_{clr}+2$ s, and $\max_iV_i\le1.05$ for $t\ge t_{clr}+0.5$ s.
- **C2:** loading ≤ 1.2 on $[t_{clr}+0.5,\,t_{clr}+2]$ s and ≤ 1.0 afterwards.
- **C3:** $-1\le P_G\le4.5$ MW for $t\ge t_{clr}+0.5$ s.

$$SR=\frac{n_s}{n},\qquad CI_{95}=\frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}},\ z=1.96$$

---

## Evaluation formulas

| Eq. | Quantity | Formula |
|---|---|---|
| (S1) | Voltage-recovery time | first $t\ge t_{clr}$ after which $\min_iV_i\ge V_{target}$ until $t_{clr}+3$ s, with $V_{target}=\min(0.95,V_{pre}-0.01)$; capped at 3 s |
| (S2) | Integrated voltage deficit | $\int_{t_{clr}}^{t_{clr}+3}\frac{1}{\lvert\mathcal B\rvert}\sum_i\max(0,0.95-V_i)\,dt$ |
| (S3) | Peak current stress | $\max_{t\in[t_{clr},t_{clr}+2]}\max_l I_l/I_l^{rated}$ |
| (S4) | Peak grid import | $\max_{t\ge t_{clr}}P_G$ (MW) |
| (S5) | Energy-scheduling cost | $\sum_t(c_gP_G^++c_b\lvert P_B\rvert+c_sP_{shed}+c_cP_{curt})\Delta t$ (\$) |
| (S6) | Improvement | $\Delta_m=100\,(\bar M_{ref}-\bar M_m)/\bar M_{ref}$, paired bootstrap 95 % CI (2000 resamples) |
| (S7) | Event-triggered uplink | node $i$ transmits if $\lVert x_i-x_i^{last}\rVert_\infty>0.01$ or 25 intervals have elapsed |
| (S8) | Computational energy | $E=\sum_tP_{cpu}\,t_{cpu,t}$ (RAPL package energy when readable) |
| (S9) | End-to-end control time | $T_{e2e}=T_{io}+T_{acq}+T_{up}+T_{gssl}+T_{cmdi}+T_{down}\le T_{deadline}=20$ ms |

Reference values: for the electrical metrics (S1)–(S5), the base case without supervisory control under the identical scenario. For (S7)–(S8), the dense reference configuration R0. Wherever the reference is the threshold controller, the tables label it explicitly.
