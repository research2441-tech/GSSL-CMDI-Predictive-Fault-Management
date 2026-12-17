"""
gssl_model.py
Graph State Space Learning (GSSL), Section 4, and the reference predictors
trained with the identical protocol (LSTM, window-GCN).

GSSL state transition (Eq. 4), node-level latent state h_t in R^{N x d}:
    h_{t+1} = tanh( A_t X~_t W_g + h_t W_s + r_t W_r + b )
    X~_t = [X_t (z-scored), node-type one-hot]        (N x 13)
    r_t  = X_t - X_{t-1}  (recent operating context, z-scored units, N x 8)
Prediction (Eq. 5), horizon tau = 5 intervals (100 ms):
    x^_{t+tau} = psi( h_{t+1} W_p + X~_t W_c + b_p )
    psi = identity on [V, I, P, Q, P_RE, P_L, SoC], logistic on F
Training loss (Eq. 7), over steps after a burn-in of B intervals:
    L = sum(M o (x^ - x)^2)/sum(M) + beta * BCE(F^, F)       (+ AdamW weight decay)
    M = node-type applicability mask of each feature.
Parameter estimation: AdamW, truncated back-propagation through time over
40-interval windows, gradient clipping, early stopping on the validation loss.
Data split: by trial (70/15/15) so that no window of a validation/test trial
is ever seen in training; closed-loop evaluation scenarios use a disjoint
seed range (config.scenarios.evaluation_seed_offset).
"""
import json
import time
import numpy as np
import torch
import torch.nn as nn

from grid_model import GridPlant, ACTION_LOW, ACTION_HIGH
from graph_builder import GridGraph


# =====================================================================
class Normalizer:
    """Per-feature z-scoring over the nodes where the feature exists (mask);
    non-applicable entries are kept at zero. F stays in [0, 1]."""

    def __init__(self, mean=None, std=None, mask=None):
        self.mean, self.std, self.mask = mean, std, mask

    def fit(self, X, mask):
        nf = X.shape[-1]
        flat = X.reshape(-1, X.shape[-2], nf)
        self.mask = mask.astype(np.float32)
        self.mean = np.zeros(nf)
        self.std = np.ones(nf)
        for f in range(nf - 1):
            sel = mask[:, f] > 0
            v = flat[:, sel, f].ravel()
            self.mean[f] = v.mean()
            self.std[f] = max(v.std(), 0.02)
        return self

    def fwd(self, X):
        return ((X - self.mean) / self.std) * self.mask

    def inv(self, Z):
        return (Z * self.std + self.mean) * self.mask

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "mask": self.mask.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["mean"]), np.array(d["std"]), np.array(d["mask"], np.float32))


# =====================================================================
class GSSL(nn.Module):
    """Eqs. (4)-(5)."""
    kind = "gssl"

    def __init__(self, n_feat=8, n_type=5, latent=32):
        super().__init__()
        din = n_feat + n_type
        self.latent = latent
        self.W_g = nn.Linear(din, latent, bias=False)
        self.W_s = nn.Linear(latent, latent, bias=False)
        self.W_r = nn.Linear(n_feat, latent, bias=True)        # bias = b of Eq. (4)
        self.W_p = nn.Linear(latent, n_feat, bias=True)        # bias = b_p of Eq. (5)
        self.W_c = nn.Linear(din, n_feat, bias=False)
        nn.init.orthogonal_(self.W_s.weight, gain=0.9)

    def cell(self, A, xin, r, h):
        h_new = torch.tanh(self.W_g(A @ xin) + self.W_s(h) + self.W_r(r))
        out = self.W_p(h_new) + self.W_c(xin)
        return out, h_new

    def forward_seq(self, Xn, A, onehot, h0=None):
        """Xn: [B,T,N,8] z-scored, A: [B,T,N,N], onehot: [N,5] -> logits/pred [B,T,N,8]."""
        B, T, N, F = Xn.shape
        h = torch.zeros(B, N, self.latent) if h0 is None else h0
        oh = onehot.unsqueeze(0).expand(B, N, -1)
        prev = Xn[:, 0]
        outs = []
        for t in range(T):
            xin = torch.cat([Xn[:, t], oh], -1)
            r = Xn[:, t] - prev
            o, h = self.cell(A[:, t], xin, r, h)
            outs.append(o)
            prev = Xn[:, t]
        return torch.stack(outs, 1)


class LSTMPredictor(nn.Module):
    """Benchmark: sequence model on the flattened grid state (no topology)."""
    kind = "lstm"

    def __init__(self, n_nodes, n_feat=8, hidden=64):
        super().__init__()
        self.n, self.f = n_nodes, n_feat
        self.lstm = nn.LSTM(n_nodes * n_feat, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_nodes * n_feat)
        self.skip = nn.Linear(n_feat, n_feat)

    def forward_seq(self, Xn, A, onehot, state=None):
        B, T, N, F = Xn.shape
        y, state = self.lstm(Xn.reshape(B, T, N * F), state)
        out = self.head(y).reshape(B, T, N, F) + self.skip(Xn)
        self._state = state
        return out


class WindowGCN(nn.Module):
    """Benchmark/reference: 2-layer GCN on a sliding window of W snapshots with a
    fixed (static) adjacency - no latent state, no dynamic edge update."""
    kind = "gnn"

    def __init__(self, n_feat=8, n_type=5, hidden=32, window=5, A_static=None):
        super().__init__()
        self.window = window
        din = n_feat * window + n_type
        self.l1 = nn.Linear(din, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, n_feat)
        self.skip = nn.Linear(n_feat, n_feat)
        self.register_buffer("A_s", torch.tensor(A_static))

    def forward_window(self, Xw, onehot):
        """Xw: [B,W,N,F] -> [B,N,F]."""
        B, W, N, F = Xw.shape
        x = torch.cat([Xw.permute(0, 2, 1, 3).reshape(B, N, W * F), onehot.unsqueeze(0).expand(B, N, -1)], -1)
        h = torch.relu(self.l1(self.A_s @ x))
        h = torch.relu(self.l2(self.A_s @ h))
        return self.out(h) + self.skip(Xw[:, -1])

    def forward_seq(self, Xn, A, onehot):
        B, T, N, F = Xn.shape
        W = self.window
        pad = Xn[:, :1].expand(B, W - 1, N, F)
        Xp = torch.cat([pad, Xn], 1)
        outs = [self.forward_window(Xp[:, t:t + W], onehot) for t in range(T)]
        return torch.stack(outs, 1)


# =====================================================================
def exploration_policy(rng, cfg):
    lo, hi = cfg["gssl"]["exploration_hold_steps"]
    state = {"u": np.zeros(6), "left": 0}

    def act(meas):
        if state["left"] <= 0:
            if rng.random() < 0.3:
                state["u"] = np.zeros(6)
            else:
                state["u"] = rng.uniform(ACTION_LOW, ACTION_HIGH)
            state["left"] = rng.integers(lo, hi + 1)
        state["left"] -= 1
        return state["u"]
    return act


def collect_trajectories(cfg, feeder, graph, scenarios, log=print):
    """Open-loop exploratory runs used to estimate the predictor parameters."""
    data = []
    t0 = time.time()
    for i, sc in enumerate(scenarios):
        plant = GridPlant(cfg, feeder, sc)
        rng = np.random.default_rng(sc["seed"] + 3)
        pol = exploration_policy(rng, cfg)
        meas = plant.last
        Xs, keys, As, uniq = [], [], [], {}
        for k in range(plant.n_steps):
            X = graph.node_features(meas)
            A = graph.adjacency(meas)
            key = A.tobytes()
            if key not in uniq:
                uniq[key] = len(As)
                As.append(A)
            Xs.append(X)
            keys.append(uniq[key])
            if k < plant.n_steps - 1:
                meas = plant.step(pol(meas))
        data.append({"X": np.array(Xs, np.float32), "aidx": np.array(keys), "A": np.array(As, np.float32),
                     "t_clr": plant.t_clr})
        if (i + 1) % 20 == 0:
            log(f"  collected {i + 1}/{len(scenarios)} trajectories ({time.time() - t0:.0f} s)")
    return data


def split_trials(n, split, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    a = int(round(split[0] * n))
    b = a + int(round(split[1] * n))
    return idx[:a], idx[a:b], idx[b:]


def _windows(traj, L, tau, n_win, rng, t_f_idx, focus=0.5):
    T = traj["X"].shape[0]
    out = []
    for _ in range(n_win):
        if rng.random() < focus:
            s = int(rng.integers(max(0, t_f_idx - 60), min(T - L - tau, t_f_idx + 50)))
        else:
            s = int(rng.integers(0, T - L - tau))
        out.append(s)
    return out


def _batch(data, items, L, tau, norm):
    X, Y, A = [], [], []
    for ti, s in items:
        tr = data[ti]
        X.append(norm.fwd(tr["X"][s:s + L]))
        Y.append(tr["X"][s + tau:s + L + tau])
        A.append(tr["A"][tr["aidx"][s:s + L]])
    X = torch.tensor(np.array(X), dtype=torch.float32)
    Yraw = np.array(Y)
    A = torch.tensor(np.array(A), dtype=torch.float32)
    return X, Yraw, A


def sequence_loss(pred, Yraw, norm, mask_t, burn, beta):
    Yn = torch.tensor(norm.fwd(Yraw), dtype=torch.float32)
    Fy = torch.tensor(Yraw[..., 7], dtype=torch.float32)
    p = pred[:, burn:]
    m = mask_t[..., :7]
    mse = (((p[..., :7] - Yn[:, burn:, :, :7]) ** 2) * m).sum() / (m.sum() * p.shape[0] * p.shape[1])
    bce = nn.functional.binary_cross_entropy_with_logits(p[..., 7], Fy[:, burn:].clamp(0, 1))
    return mse + beta * bce, mse.item(), bce.item()


def train_sequence_model(model, data, train_idx, val_idx, graph, cfg, norm, log=print, epochs=None, tag="gssl"):
    g = cfg["gssl"]
    L, tau, burn = g["sequence_length"], g["horizon_steps"], g["burn_in"]
    beta = g["fault_loss_weight"]
    epochs = g["epochs"] if epochs is None else epochs
    rng = np.random.default_rng(cfg["run"]["seed"])
    onehot = torch.tensor(graph.type_onehot, dtype=torch.float32)
    mask_t = torch.tensor(graph.mask, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=g["learning_rate"], weight_decay=g["weight_decay"])
    T = data[0]["X"].shape[0]
    t_f_idx = int(cfg["run"]["fault_inception_s"] / cfg["run"]["dt"])
    val_items = [(i, s) for i in val_idx for s in range(0, T - L - tau, L)]
    n_per_epoch = max(1, len(train_idx) * (T // L) // g["batch_size"])
    best, best_state, bad, hist = 1e9, None, 0, []
    for ep in range(epochs):
        model.train()
        tl = []
        for _ in range(n_per_epoch):
            tis = rng.choice(train_idx, g["batch_size"])
            items = [(int(ti), _windows(data[ti], L, tau, 1, rng, t_f_idx)[0]) for ti in tis]
            X, Y, A = _batch(data, items, L, tau, norm)
            pred = model.forward_seq(X, A, onehot)
            loss, _, _ = sequence_loss(pred, Y, norm, mask_t, burn, beta)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), g["grad_clip"])
            opt.step()
            tl.append(loss.item())
        model.eval()
        vl = []
        with torch.no_grad():
            for j in range(0, len(val_items), 32):
                X, Y, A = _batch(data, val_items[j:j + 32], L, tau, norm)
                vl.append(sequence_loss(model.forward_seq(X, A, onehot), Y, norm, mask_t, burn, beta)[0].item())
        v = float(np.mean(vl))
        hist.append({"epoch": ep + 1, "train_loss": float(np.mean(tl)), "val_loss": v})
        log(f"  [{tag}] epoch {ep + 1:3d}  train {np.mean(tl):.4f}  val {v:.4f}")
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= g["patience"]:
                log(f"  [{tag}] early stop at epoch {ep + 1}")
                break
    model.load_state_dict(best_state)
    return hist


def evaluate_predictor(model, data, test_idx, graph, cfg, norm):
    """Test-set accuracy per channel and per operating phase, against persistence."""
    tau = cfg["gssl"]["horizon_steps"]
    dt = cfg["run"]["dt"]
    t_f = cfg["run"]["fault_inception_s"]
    onehot = torch.tensor(graph.type_onehot, dtype=torch.float32)
    rows = []
    err = {ph: {"model": [], "persist": [], "Fm": [], "Fp": []} for ph in ["pre", "fault", "post", "all"]}
    with torch.no_grad():
        for ti in test_idx:
            tr = data[ti]
            T = tr["X"].shape[0]
            X = torch.tensor(norm.fwd(tr["X"]), dtype=torch.float32)[None]
            A = torch.tensor(tr["A"][tr["aidx"]], dtype=torch.float32)[None]
            out = model.forward_seq(X, A, onehot)[0].numpy()
            pred = norm.inv(out)
            pred[..., 7] = 1 / (1 + np.exp(-np.clip(out[..., 7], -30, 30)))
            for t in range(10, T - tau):
                tt = (t + tau) * dt
                ph = "pre" if tt < t_f else ("fault" if tt < tr["t_clr"] else "post")
                y = tr["X"][t + tau]
                for key, p in (("model", pred[t]), ("persist", tr["X"][t])):
                    e = (p - y) * graph.mask
                    err[ph][key].append(e[:, :7] ** 2)
                    err["all"][key].append(e[:, :7] ** 2)
                err[ph]["Fm"].append(abs(pred[t][:, 7].max() - y[:, 7].max()))
                err[ph]["Fp"].append(abs(tr["X"][t][:, 7].max() - y[:, 7].max()))
                err["all"]["Fm"].append(err[ph]["Fm"][-1])
                err["all"]["Fp"].append(err[ph]["Fp"][-1])
    names = ["V", "I", "P", "Q", "P_RE", "P_L", "SoC"]
    msum = graph.mask[:, :7].sum(0)
    for ph, d in err.items():
        if not d["model"]:
            continue
        for key in ("model", "persist"):
            se = np.array(d[key]).sum(0)                      # N x 7
            rmse = np.sqrt(se.sum(0) / (msum * len(d[key])))
            row = {"phase": ph, "predictor": key, "n_samples": len(d[key])}
            row.update({f"RMSE_{n}": float(r) for n, r in zip(names, rmse)})
            row["MAE_fault_state"] = float(np.mean(d["Fm" if key == "model" else "Fp"]))
            rows.append(row)
    return rows


# =====================================================================
class OnlinePredictor:
    """Closed-loop wrapper used by the controllers (one call per interval)."""

    def __init__(self, model, norm, graph, kind="gssl"):
        self.model, self.norm, self.graph, self.kind = model, norm, graph, kind
        self.onehot = torch.tensor(graph.type_onehot, dtype=torch.float32)
        self.reset()

    def reset(self):
        self.h = None
        self.prev = None
        self.state = None
        self.buf = []

    @torch.no_grad()
    def step(self, X, A):
        xn = torch.tensor(self.norm.fwd(X), dtype=torch.float32)
        if self.kind == "gssl":
            if self.h is None:
                self.h = torch.zeros(X.shape[0], self.model.latent)
                self.prev = xn
            xin = torch.cat([xn, self.onehot], -1)
            out, self.h = self.model.cell(torch.tensor(A), xin, xn - self.prev, self.h)
            self.prev = xn
        elif self.kind == "lstm":
            B = 1
            y, self.state = self.model.lstm(xn.reshape(1, 1, -1), self.state)
            out = (self.model.head(y).reshape(X.shape) + self.model.skip(xn))
        else:                                                    # window GCN: recompute window
            self.buf.append(xn)
            W = self.model.window
            if len(self.buf) > W:
                self.buf.pop(0)
            win = self.buf if len(self.buf) == W else [self.buf[0]] * (W - len(self.buf)) + self.buf
            out = self.model.forward_window(torch.stack(win)[None], self.onehot)[0]
        o = out.numpy()
        pred = self.norm.inv(o)
        pred[:, 7] = 1 / (1 + np.exp(-np.clip(o[:, 7], -30, 30)))
        return pred


class PersistencePredictor:
    """'Without GSSL' ablation: x^_{t+tau} = x_t."""

    def reset(self):
        pass

    def step(self, X, A):
        return X.copy()


def save_model(path, model, norm, meta):
    torch.save({"state": model.state_dict(), "norm": norm.to_dict(), "meta": meta}, path)


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))
