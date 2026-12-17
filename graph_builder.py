"""
graph_builder.py
Dynamic graph construction and updating for GSSL (Section 4.1, Eq. 1).

Node set N (42 nodes, fixed):
    0-32  network buses 1..33
    33-35 PV inverters (buses 18, 25, 33)
    36-37 BESS converters (buses 18, 33)
    38-40 controllable loads (buses 24, 25, 30)
    41    grid-interface converter / PCC (bus 1)
Edge set E_t (41 undirected edges):
    32 feeder branches   weight w_ij(t) = s_ij(t) |y_ij| / max|y|     (s = 1 closed, 0 open)
     9 resource-to-bus   weight w(t)  = online(t) * I_lim(t) / I_lim,nom
The edge weights change with breaker status, PV LVRT trips and converter
capability (e.g. while a DC fault current limiter is inserted), which is how
the graph tracks topology and resource availability over time.
Normalised adjacency (renormalisation trick):
    A_t = D_t^{-1/2} (W_t + I) D_t^{-1/2}                                  (Eq. 8)
Node features X_t (42 x 8) follow the state vector of Eq. (1):
    [V, I, P, Q, P_RE, P_L, SoC, F]
F is the measured fault-stress index of the node
    F_i = clip(max((1 - V_i)/0.3, (L_i - 1)/1.0), 0, 1)                    (Eq. 9)
with L_i the loading of the branch feeding bus i. Features are refreshed at
every control interval; edge weights are recomputed only when a status or
capability flag changes (topology/availability event).
"""
import numpy as np

FEATURES = ["V", "I", "P", "Q", "P_RE", "P_L", "SoC", "F"]
NODE_TYPES = ["bus", "pv", "bess", "cload", "gic"]


class GridGraph:
    def __init__(self, feeder):
        fd = feeder
        self.fd = fd
        self.n_bus = fd.nb
        self.idx_pv = np.arange(33, 33 + len(fd.pv_bus))
        self.idx_bess = np.arange(self.idx_pv[-1] + 1, self.idx_pv[-1] + 1 + len(fd.bess_bus))
        self.idx_cl = np.arange(self.idx_bess[-1] + 1, self.idx_bess[-1] + 1 + len(fd.cl_bus))
        self.idx_gic = int(self.idx_cl[-1] + 1)
        self.n = int(self.idx_gic + 1)
        self.nf = len(FEATURES)
        self.ntype = len(NODE_TYPES)
        self.node_type = np.zeros(self.n, dtype=int)
        self.node_type[self.idx_pv] = 1
        self.node_type[self.idx_bess] = 2
        self.node_type[self.idx_cl] = 3
        self.node_type[self.idx_gic] = 4
        self.type_onehot = np.eye(self.ntype)[self.node_type]
        self.res_bus = np.concatenate([fd.pv_bus, fd.bess_bus, fd.cl_bus, [fd.gic_bus]])
        self.res_idx = np.concatenate([self.idx_pv, self.idx_bess, self.idx_cl, [self.idx_gic]])
        y = np.abs(1.0 / fd.z)
        self.y_norm = y / y.max()
        self.edges = [(int(fd.f[k]), int(fd.t[k])) for k in range(fd.nl)]
        self.edges += [(int(b), int(i)) for b, i in zip(self.res_bus, self.res_idx)]
        self.n_edges = len(self.edges)
        # applicability mask of each feature for each node type (used in the loss)
        m = np.zeros((self.ntype, self.nf))
        m[0] = [1, 1, 1, 1, 1, 1, 0, 1]
        m[1] = [1, 1, 1, 1, 1, 0, 0, 1]
        m[2] = [1, 1, 1, 1, 0, 0, 1, 1]
        m[3] = [1, 0, 1, 1, 0, 1, 0, 1]
        m[4] = [1, 1, 1, 1, 0, 0, 0, 1]
        self.mask = m[self.node_type]
        self.branch_status = np.ones(fd.nl)
        self._key = None
        self._A = None

    # -----------------------------------------------------------------
    def edge_weights(self, meas):
        fd = self.fd
        w_br = self.branch_status * self.y_norm
        npv = len(fd.pv_bus)
        nom = np.concatenate([fd.pv_s, fd.bess_s]) * 1.2
        cap = np.clip(meas["conv_limit"] / nom, 0, 1)
        w_pv = meas["pv_on"].astype(float) * cap[:npv]
        w_bs = cap[npv:]
        w_res = np.concatenate([w_pv, w_bs, np.ones(len(fd.cl_bus)), [1.0]])
        return np.concatenate([w_br, w_res])

    def adjacency(self, meas):
        """Normalised dynamic adjacency A_t (Eq. 8); recomputed only on status changes."""
        w = self.edge_weights(meas)
        key = np.round(w, 4).tobytes()
        if key == self._key:
            return self._A
        W = np.zeros((self.n, self.n))
        for (i, j), wij in zip(self.edges, w):
            W[i, j] = W[j, i] = wij
        W += np.eye(self.n)
        d = W.sum(1)
        dinv = 1.0 / np.sqrt(d)
        self._A = (dinv[:, None] * W * dinv[None, :]).astype(np.float32)
        self._key = key
        return self._A

    def static_adjacency(self):
        W = np.zeros((self.n, self.n))
        for (i, j), wij in zip(self.edges, np.concatenate([self.y_norm, np.ones(self.n_edges - self.fd.nl)])):
            W[i, j] = W[j, i] = wij
        W += np.eye(self.n)
        d = W.sum(1)
        dinv = 1.0 / np.sqrt(d)
        return (dinv[:, None] * W * dinv[None, :]).astype(np.float32)

    # -----------------------------------------------------------------
    def node_features(self, meas):
        """Sensor-level node feature matrix X_t (42 x 8), Eq. (1)."""
        fd = self.fd
        X = np.zeros((self.n, self.nf))
        V = meas["V"]
        load_up = np.zeros(fd.nb)
        load_up[1:] = meas["loading"]
        s_head = np.hypot(meas["P_grid"], meas["Q_grid"]) / max(V[0], 1e-3)
        load_up[0] = s_head / fd.rating[0]
        F = np.clip(np.maximum((1 - V) / 0.3, (load_up - 1.0) / 1.0), 0, 1)
        p_gen = np.zeros(fd.nb)
        q_gen = np.zeros(fd.nb)
        np.add.at(p_gen, fd.pv_bus, meas["pv_P"])
        np.add.at(q_gen, fd.pv_bus, meas["pv_Q"])
        np.add.at(p_gen, fd.bess_bus, meas["bess_P"])
        np.add.at(q_gen, fd.bess_bus, meas["bess_Q"])
        q_gen[fd.gic_bus] += meas["gic_Q"]
        p_re = np.zeros(fd.nb)
        np.add.at(p_re, fd.pv_bus, meas["pv_avail"])
        nb = fd.nb
        X[:nb, 0] = V
        X[:nb, 1] = load_up
        X[:nb, 2] = p_gen - meas["P_dem"]
        X[:nb, 3] = q_gen - meas["Q_dem"]
        X[:nb, 4] = p_re
        X[:nb, 5] = meas["P_dem"]
        X[:nb, 7] = F
        ip, ib, ic, ig = self.idx_pv, self.idx_bess, self.idx_cl, self.idx_gic
        X[ip, 0] = V[fd.pv_bus]
        X[ip, 1] = meas["pv_I"]
        X[ip, 2] = meas["pv_P"]
        X[ip, 3] = meas["pv_Q"]
        X[ip, 4] = meas["pv_avail"]
        X[ip, 7] = F[fd.pv_bus]
        X[ib, 0] = V[fd.bess_bus]
        X[ib, 1] = meas["bess_I"]
        X[ib, 2] = meas["bess_P"]
        X[ib, 3] = meas["bess_Q"]
        X[ib, 6] = meas["soc"]
        X[ib, 7] = F[fd.bess_bus]
        X[ic, 0] = V[fd.cl_bus]
        X[ic, 2] = meas["P_dem"][fd.cl_bus]
        X[ic, 3] = meas["Q_dem"][fd.cl_bus]
        X[ic, 5] = meas["P_dem"][fd.cl_bus]
        X[ic, 7] = F[fd.cl_bus]
        X[ig, 0] = V[fd.gic_bus]
        X[ig, 1] = abs(meas["gic_Q"]) / fd.gic_q
        X[ig, 2] = meas["P_grid"]
        X[ig, 3] = meas["Q_grid"]
        X[ig, 7] = F[fd.gic_bus]
        return X

    # -----------------------------------------------------------------
    def network_view(self, X):
        """Quantities used by CMDI: bus voltages, branch loadings, grid import (p.u.)."""
        return X[:self.n_bus, 0], X[1:self.n_bus, 1], X[self.idx_gic, 2]

    @staticmethod
    def global_fault_state(X):
        return float(X[:, 7].max())
