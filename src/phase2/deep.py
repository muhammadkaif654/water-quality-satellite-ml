"""Deep models for Phase 2 and one shared training loop (runs on Kaggle GPU or local CPU).

Models (all map a window x of shape (batch, lookback, stations, channels) to (batch, stations)):
    LSTM           per-station 2-layer LSTM + station embedding         (time only)
    TCN            per-station dilated causal convolutions + embedding  (time only)
    GraphWaveNet   Wu et al. (IJCAI 2019): gated dilated convolutions + diffusion graph
                   convolution over a fixed graph and a learned (adaptive) graph   (time + space)
    GraphWaveNet with use_graph=False is the same network without any graph layer:
    the ablation that isolates what the station graph adds (research question 3).
    Graph variants (build_model names): GraphWaveNet = water-system groups + learned graph,
    GraphWaveNet-adaptive-only = learned graph only, GraphWaveNet-basin = basin-aware distance graph
    (USGS coordinates and river basins) + learned graph, GraphWaveNet-basin-fixed = basin graph only,
    GraphWaveNet-flow(-fixed) = the same with a directed downstream graph (flow_adjacency).

Forecasting (h >= 1) predicts the CHANGE from the last observed pH (residual target);
the soft sensor (h = 0) predicts pH directly and never sees pH.
This module only imports numpy and torch, so the Kaggle notebooks embed it unchanged.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ graphs

def group_adjacency(groups: np.ndarray) -> np.ndarray:
    """1 between stations of the same water system (no self loops)."""
    A = (groups[:, None] == groups[None, :]).astype(np.float32)
    np.fill_diagonal(A, 0.0)
    return A


def great_circle_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat), np.radians(lon)
    dlat, dlon = lat[:, None] - lat[None, :], lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def distance_adjacency(lat: np.ndarray, lon: np.ndarray, basins: np.ndarray | None = None,
                       k: int = 5) -> np.ndarray:
    """Basin-aware distance graph.

    Each station is linked to its k nearest stations IN THE SAME RIVER BASIN (all stations if basins is
    None), with Gaussian weights exp(-(d / sigma)^2) on great-circle distance d in km; sigma is the median
    distance to the k-th neighbour. Edges are symmetric. A station alone in its basin has no edges
    (the adaptive graph of Graph WaveNet can still connect it).
    """
    D = great_circle_km(np.asarray(lat, float), np.asarray(lon, float))
    basins = None if basins is None else np.asarray(basins, dtype=object)
    same = np.ones_like(D, bool) if basins is None else (basins[:, None] == basins[None, :])
    np.fill_diagonal(same, False)
    Dm = np.where(same, D, np.inf)
    order = np.argsort(Dm, axis=1)
    keep = np.zeros_like(D, dtype=bool)
    kth = []
    for i in range(len(D)):
        nb = [j for j in order[i, :k] if np.isfinite(Dm[i, j])]
        keep[i, nb] = True
        if nb:
            kth.append(D[i, nb[-1]])
    sigma = float(np.median(kth)) if kth else 1.0
    W = np.where(keep | keep.T, np.exp(-(D / sigma) ** 2), 0.0)
    np.fill_diagonal(W, 0.0)
    return W.astype(np.float32)


def flow_adjacency(lat: np.ndarray, lon: np.ndarray, basins: np.ndarray, area: np.ndarray, k: int = 5) -> np.ndarray:
    """Directed river-flow graph: the basin-aware distance graph, but each link points downstream, from the
    station with the smaller drainage area to the one with the larger area. Links touching a station without a
    drainage area (tidal river) stay two-way, because tides move water both ways."""
    W = distance_adjacency(lat, lon, basins, k)
    area = np.asarray(area, float)
    known = ~np.isnan(area)
    both = known[:, None] & known[None, :]
    downstream = area[:, None] < area[None, :]          # i -> j when i drains less area than j
    return np.where(both, np.where(downstream, W, 0.0), W).astype(np.float32)


def transition_supports(A: np.ndarray) -> list[torch.Tensor]:
    """Forward and backward random-walk matrices used by diffusion convolution."""
    def rw(M):
        d = M.sum(1, keepdims=True)
        d[d == 0] = 1.0
        return (M / d).astype(np.float32)
    return [torch.tensor(rw(A)), torch.tensor(rw(A.T))]


# ------------------------------------------------------------------ models

class LSTMModel(nn.Module):
    def __init__(self, n_in: int, n_nodes: int, hidden: int = 64, layers: int = 2, emb: int = 8,
                 dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(n_nodes, emb)
        self.lstm = nn.LSTM(n_in + emb, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden + emb, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def forward(self, x):                                     # x (B, L, N, C)
        B, L, N, C = x.shape
        e = self.emb.weight                                   # (N, emb)
        z = x.permute(0, 2, 1, 3).reshape(B * N, L, C)
        ez = e.unsqueeze(0).expand(B, N, -1).reshape(B * N, 1, -1)
        out, _ = self.lstm(torch.cat([z, ez.expand(-1, L, -1)], dim=2))
        h = torch.cat([out[:, -1], ez[:, 0]], dim=1)
        return self.head(h).view(B, N)


class _TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, k, d, dropout):
        super().__init__()
        self.pad = (k - 1) * d
        self.c1 = nn.utils.parametrizations.weight_norm(nn.Conv1d(c_in, c_out, k, dilation=d))
        self.c2 = nn.utils.parametrizations.weight_norm(nn.Conv1d(c_out, c_out, k, dilation=d))
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        y = self.drop(F.relu(self.c1(F.pad(x, (self.pad, 0)))))
        y = self.drop(F.relu(self.c2(F.pad(y, (self.pad, 0)))))
        return F.relu(y + self.res(x))


class TCNModel(nn.Module):
    def __init__(self, n_in: int, n_nodes: int, channels: int = 64, kernel: int = 3,
                 dilations=(1, 2, 4, 8), emb: int = 8, dropout: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(n_nodes, emb)
        blocks, c = [], n_in + emb
        for d in dilations:
            blocks.append(_TCNBlock(c, channels, kernel, d, dropout))
            c = channels
        self.net = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(channels + emb, channels), nn.ReLU(), nn.Linear(channels, 1))

    def forward(self, x):
        B, L, N, C = x.shape
        e = self.emb.weight.unsqueeze(0).expand(B, N, -1).reshape(B * N, -1)
        z = x.permute(0, 2, 3, 1).reshape(B * N, C, L)
        z = torch.cat([z, e.unsqueeze(2).expand(-1, -1, L)], dim=1)
        h = self.net(z)[:, :, -1]
        return self.head(torch.cat([h, e], dim=1)).view(B, N)


class _DiffusionGCN(nn.Module):
    def __init__(self, c_in, c_out, n_supports, order=2, dropout=0.3):
        super().__init__()
        self.order, self.dropout = order, dropout
        self.mlp = nn.Conv2d(c_in * (order * n_supports + 1), c_out, 1)

    def forward(self, x, supports):                           # x (B, C, N, L)
        out = [x]
        for A in supports:
            x1 = torch.einsum("bcvl,vw->bcwl", x, A)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x1 = torch.einsum("bcvl,vw->bcwl", x1, A)
                out.append(x1)
        return F.dropout(self.mlp(torch.cat(out, dim=1)), self.dropout, self.training)


class GraphWaveNet(nn.Module):
    """Graph WaveNet with optional fixed supports and an adaptive adjacency matrix."""

    def __init__(self, n_in: int, n_nodes: int, supports: list[torch.Tensor] | None = None,
                 adaptive: bool = True, use_graph: bool = True, residual_ch: int = 32,
                 dilation_ch: int = 32, skip_ch: int = 128, end_ch: int = 256, kernel: int = 2,
                 blocks: int = 2, dilations=(1, 2, 4, 8), dropout: float = 0.3, node_emb: int = 10,
                 station_emb: int = 8):
        super().__init__()
        self.use_graph = use_graph
        self.adaptive = adaptive and use_graph
        self.register_buffer("_dummy", torch.zeros(1))
        self.supports = nn.ParameterList(
            [nn.Parameter(s, requires_grad=False) for s in (supports or [])] if use_graph else [])
        n_sup = len(self.supports) + (1 if self.adaptive else 0)
        if self.adaptive:
            self.e1 = nn.Parameter(torch.randn(n_nodes, node_emb) * 0.1)
            self.e2 = nn.Parameter(torch.randn(node_emb, n_nodes) * 0.1)
        self.station = nn.Embedding(n_nodes, station_emb)
        self.start = nn.Conv2d(n_in + station_emb, residual_ch, 1)
        self.filt, self.gate, self.skip, self.gcn, self.res, self.bn = (nn.ModuleList() for _ in range(6))
        self.rf = 1
        for _ in range(blocks):
            for d in dilations:
                self.filt.append(nn.Conv2d(residual_ch, dilation_ch, (1, kernel), dilation=(1, d)))
                self.gate.append(nn.Conv2d(residual_ch, dilation_ch, (1, kernel), dilation=(1, d)))
                self.skip.append(nn.Conv2d(dilation_ch, skip_ch, 1))
                if use_graph and n_sup > 0:
                    self.gcn.append(_DiffusionGCN(dilation_ch, residual_ch, n_sup, dropout=dropout))
                else:
                    self.res.append(nn.Conv2d(dilation_ch, residual_ch, 1))
                self.bn.append(nn.BatchNorm2d(residual_ch))
                self.rf += d * (kernel - 1)
        self.end1 = nn.Conv2d(skip_ch, end_ch, 1)
        self.end2 = nn.Conv2d(end_ch, 1, 1)

    def adjacency(self):
        if not self.adaptive:
            return None
        return F.softmax(F.relu(self.e1 @ self.e2), dim=1)

    def forward(self, x):                                     # x (B, L, N, C)
        B, L, N, C = x.shape
        z = x.permute(0, 3, 2, 1)                             # (B, C, N, L)
        e = self.station.weight.t()[None, :, :, None].expand(B, -1, -1, L)
        z = torch.cat([z, e], dim=1)
        if L < self.rf:
            z = F.pad(z, (self.rf - L, 0))
        z = self.start(z)
        supports = list(self.supports)
        if self.adaptive:
            supports = supports + [self.adjacency()]
        skip = 0
        for i in range(len(self.filt)):
            residual = z
            z = torch.tanh(self.filt[i](z)) * torch.sigmoid(self.gate[i](z))
            s = self.skip[i](z)
            skip = s + (skip[..., -s.size(3):] if torch.is_tensor(skip) else 0)
            z = self.gcn[i](z, supports) if len(self.gcn) else self.res[i](z)
            z = self.bn[i](z + residual[..., -z.size(3):])
        out = self.end2(F.relu(self.end1(F.relu(skip[..., -1:]))))   # (B, 1, N, 1)
        return out[:, 0, :, 0]


def build_model(name: str, n_in: int, n_nodes: int, supports=None, **kw) -> nn.Module:
    if name == "LSTM":
        return LSTMModel(n_in, n_nodes, **kw)
    if name == "TCN":
        return TCNModel(n_in, n_nodes, **kw)
    if name in ("GraphWaveNet", "GraphWaveNet-basin", "GraphWaveNet-flow"):   # fixed graph + learned graph
        return GraphWaveNet(n_in, n_nodes, supports=supports, **kw)
    if name in ("GraphWaveNet-basin-fixed", "GraphWaveNet-flow-fixed"):       # fixed graph only, nothing learned
        return GraphWaveNet(n_in, n_nodes, supports=supports, adaptive=False, **kw)
    if name == "GraphWaveNet-adaptive-only":
        return GraphWaveNet(n_in, n_nodes, supports=None, adaptive=True, **kw)
    if name == "GraphWaveNet-no-graph":
        return GraphWaveNet(n_in, n_nodes, supports=None, use_graph=False, **kw)
    raise ValueError(name)


# ------------------------------------------------------------------ data preparation

def prepare(win: dict, residual: bool, ph_channel: int | None) -> dict:
    """Normalise channels and targets with training-window statistics only.

    Targets may contain NaN (days on which pH was not measured): they get mask 0 and are skipped by the loss and
    the validation score. Inputs must be complete (fill gaps before make_windows). Without missing targets this is
    exactly the original behaviour.
    """
    x, y = win["x"], win["y"]
    tr = (win["split"] == "train") & ~win["is_val"]
    mu = x[tr].reshape(-1, x.shape[-1]).mean(0)
    sd = x[tr].reshape(-1, x.shape[-1]).std(0) + 1e-6
    base = x[:, -1, :, ph_channel].copy() if residual else np.zeros_like(y)
    target = y - base
    t_mu, t_sd = float(np.nanmean(target[tr])), float(np.nanstd(target[tr]) + 1e-8)
    t = (target - t_mu) / t_sd
    mask = ~np.isnan(t)
    return {"x": ((x - mu) / sd).astype(np.float32), "t": np.nan_to_num(t).astype(np.float32),
            "m": mask.astype(np.float32), "base": base.astype(np.float32), "y": y.astype(np.float32),
            "t_mu": t_mu, "t_sd": t_sd, "fit": tr, "val": win["is_val"].astype(bool), "test": win["split"] == "test",
            "target_day": win["target_day"]}


# ------------------------------------------------------------------ training

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def predict(model, d, idx, device, batch=64) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            xb = torch.from_numpy(d["x"][idx[i:i + batch]]).to(device)
            out.append(model(xb).float().cpu().numpy())
    z = np.concatenate(out) if out else np.zeros((0, d["y"].shape[1]), np.float32)
    return d["base"][idx] + z * d["t_sd"] + d["t_mu"]


def train(model: nn.Module, d: dict, device, lr=1e-3, weight_decay=1e-4, batch=16, max_epochs=300,
          patience=30, grad_clip=5.0, log_every=25, verbose=True) -> tuple[nn.Module, dict]:
    """Train with L1 loss, early stopping on validation MAE (pH scale). Returns the best model."""
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=patience // 3)
    fit_idx, val_idx = np.flatnonzero(d["fit"]), np.flatnonzero(d["val"])
    X, Tt = torch.from_numpy(d["x"]), torch.from_numpy(d["t"])
    Mm = torch.from_numpy(d.get("m", np.ones_like(d["t"])))
    best, best_state, wait, hist = np.inf, None, 0, []
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(fit_idx)
        losses = []
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            xb, tb = X[b].to(device, non_blocking=True), Tt[b].to(device, non_blocking=True)
            mb = Mm[b].to(device, non_blocking=True)
            if mb.sum() == 0:
                continue
            loss = ((model(xb) - tb).abs() * mb).sum() / mb.sum()        # L1 over measured targets only
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            losses.append(loss.item())
        val_mae = float(np.nanmean(np.abs(predict(model, d, val_idx, device) - d["y"][val_idx])))
        sched.step(val_mae)
        hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_MAE": val_mae})
        if val_mae < best - 1e-7:
            best, best_state, wait = val_mae, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if verbose and (epoch % log_every == 0 or epoch == 1):
            print(f"    epoch {epoch:3d}  train L1 {np.mean(losses):.4f}  val MAE {val_mae:.5f}  "
                  f"best {best:.5f}  ({time.time() - t0:.0f}s)")
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    return model, {"best_val_MAE": best, "epochs": epoch, "history": hist, "seconds": time.time() - t0}
