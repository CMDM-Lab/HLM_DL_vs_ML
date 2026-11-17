#!/usr/bin/env python
"""
Step 4b - Model zoo: eight families behind one interface.

    classical (CPU)            representation
        RF        random forest            ecfp4
        LGBM      LightGBM                 ecfp4
        SVR       support vector, RBF      ecfp4
        kNN       k nearest neighbours     ecfp4 (Jaccard metric)

    deep (GPU where available)
        MLP       deep net on fingerprints ecfp4
        GCN       graph convolution        graph
        DMPNN     directed message passing graph
        ChemBERTa pretrained transformer   smiles

Every family exposes the same two entry points:

    suggest(trial)                     -> a hyperparameter dict
    fit_predict(params, D, tr, va, te, seed, device)
                                       -> {"valid": y_hat, "test": y_hat,
                                           "fit_s": float, "predict_s": float, ...}

so that the runner can give each family an identical wall-clock tuning budget
without knowing anything about it. Fit and predict are timed separately; for the
deep families the number of epochs actually run is also returned, because
early stopping makes epochs a variable cost rather than a constant.

The GCN reproduces the architecture of the previously validated PyTorch model in
HLM/new_codes/code/gnn.py. The D-MPNN follows Yang et al. (Chemprop): messages
live on directed edges, and the message into edge (u->v) excludes the reverse
edge (v->u).
"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Project root. Defaults to the local read-write directory; set HLM_ROOT on the
# GCP VM (or anywhere else) to point the same code at a different checkout.
import os

RW = Path(os.environ.get("HLM_ROOT", "/Users/wangpeihua/Documents/HLM Claude Science"))

# Local, self-contained copy prepared by src/prepare_chemberta.py from
# DeepChem/ChemBERTa-77M-MTR. "77M" names the pretraining corpus (77 million
# molecules), not the parameter count: the checkpoint is 3.4 M parameters,
# 3 layers, hidden size 384, vocabulary 591. Using a local directory keeps the
# VM run independent of huggingface.co.
CHEMBERTA = str(RW / "data" / "chemberta")


# ============================================================ data container
@dataclass
class Data:
    y: np.ndarray
    ecfp4: np.ndarray
    rdkit2d: np.ndarray
    graphs: list
    smiles: list
    atom_fdim: int
    bond_fdim: int


def load_data(tag: str = "") -> Data:
    """Load the cached representations. `tag` selects the dataset variant,
    e.g. load_data("v2_strict") reads features_v2_strict.npz."""
    import pandas as pd
    suf = f"_{tag}" if tag else ""
    f = np.load(RW / "data" / f"features{suf}.npz")
    with open(RW / "data" / f"graphs{suf}.pkl", "rb") as fh:
        g = pickle.load(fh)
    sm = pd.read_csv(RW / "data" / f"smiles{suf}.csv")
    return Data(y=f["y_ln"].astype(np.float32), ecfp4=f["ecfp4"].astype(np.float32),
                rdkit2d=f["rdkit2d"].astype(np.float32), graphs=g["graphs"],
                smiles=sm.canonical_smiles.tolist(),
                atom_fdim=g["atom_fdim"], bond_fdim=g["bond_fdim"])


# ============================================================ classical
def _classical_estimator(family: str, p: dict, seed: int):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR
    if family == "RF":
        return RandomForestRegressor(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"],
            max_features=p["max_features"], min_samples_leaf=p["min_samples_leaf"],
            n_jobs=-1, random_state=seed)
    if family == "LGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(
            n_estimators=p.get("n_estimators", LGBM_MAX_TREES),
            learning_rate=p["learning_rate"],
            num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"],
            subsample=p["subsample"], subsample_freq=1,
            colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"],
            n_jobs=-1, random_state=seed, verbose=-1)
    if family == "SVR":
        return SVR(C=p["C"], gamma=p["gamma"], epsilon=p["epsilon"])
    if family == "kNN":
        return KNeighborsRegressor(n_neighbors=p["n_neighbors"], weights=p["weights"],
                                   metric=p["metric"], n_jobs=-1)
    raise KeyError(family)


def suggest_classical(family: str, trial) -> dict:
    if family == "RF":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
                "max_depth": trial.suggest_categorical("max_depth", [None, 10, 20, 40]),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.1, 0.3]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8)}
    if family == "LGBM":
        # n_estimators is NOT tuned: it is fixed at LGBM_MAX_TREES as an upper bound and
        # the actual tree count is chosen by early stopping on the fold's validation
        # partition, exactly as the deep families do. Tuning it as well would be
        # redundant, and an un-interruptible 1500-tree fit was overrunning the
        # per-fold wall-clock budget by up to 6x.
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}
    if family == "SVR":
        return {"C": trial.suggest_float("C", 0.1, 300.0, log=True),
                "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
                "epsilon": trial.suggest_float("epsilon", 0.01, 0.5, log=True)}
    if family == "kNN":
        return {"n_neighbors": trial.suggest_int("n_neighbors", 1, 30),
                "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
                "metric": trial.suggest_categorical("metric", ["jaccard", "euclidean", "cosine"])}
    raise KeyError(family)


def fit_predict_classical(family, params, D, tr, va, te, seed, device="cpu") -> dict:
    X, y = D.ecfp4, D.y
    est = _classical_estimator(family, params, seed)
    t0 = time.perf_counter()
    if family == "LGBM":
        import lightgbm as lgb
        cb = [lgb.early_stopping(LGBM_PATIENCE, verbose=False), lgb.log_evaluation(0)]
        # LightGBM >=4.6 renamed eval_set -> eval_X/eval_y and deprecates the old
        # name; the GCP image may carry either, so support both.
        try:
            est.fit(X[tr], y[tr], eval_X=X[va], eval_y=y[va],
                    eval_metric="l2", callbacks=cb)
        except TypeError:
            est.fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
                    eval_metric="l2", callbacks=cb)
    else:
        est.fit(X[tr], y[tr])
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pv, pt = est.predict(X[va]), est.predict(X[te])
    pred_s = time.perf_counter() - t0
    return {"valid": pv, "test": pt, "fit_s": fit_s, "predict_s": pred_s, "epochs": np.nan}


# ============================================================ graph batching
class GraphBatcher:
    """Block-diagonal batching with cached per-molecule arrays."""

    def __init__(self, graphs):
        self.X = [g[0] for g in graphs]
        self.E = [g[1] for g in graphs]
        self.B = [g[2] for g in graphs]
        self.n = np.array([len(g[0]) for g in graphs])
        self.m = np.array([g[1].shape[1] for g in graphs])

    def __call__(self, idx, device):
        idx = np.asarray(idx)
        noff = np.concatenate([[0], np.cumsum(self.n[idx])[:-1]])
        X = np.concatenate([self.X[i] for i in idx])
        src = np.concatenate([self.E[i][0] + o for i, o in zip(idx, noff)])
        dst = np.concatenate([self.E[i][1] + o for i, o in zip(idx, noff)])
        B = np.concatenate([self.B[i] for i in idx]) if self.m[idx].sum() else \
            np.zeros((0, self.B[0].shape[1]), np.float32)
        gidx = np.repeat(np.arange(len(idx)), self.n[idx])
        t = lambda a, d: torch.as_tensor(a, dtype=d, device=device)
        return (t(X, torch.float32), t(src, torch.long), t(dst, torch.long),
                t(B, torch.float32), t(gidx, torch.long), len(idx))


# ============================================================ deep models
class MLP(nn.Module):
    def __init__(self, din, width=512, n_layers=3, dropout=0.3):
        super().__init__()
        layers, d = [], din
        for _ in range(n_layers):
            layers += [nn.Linear(d, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class GraphConv(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.self_w = nn.Linear(din, dout)
        self.nei_w = nn.Linear(din, dout, bias=False)

    def forward(self, x, src, dst):
        agg = torch.zeros_like(x).index_add_(0, dst, x[src])
        return F.relu(self.self_w(x) + self.nei_w(agg))


class GCN(nn.Module):
    """Architecture of the validated model in new_codes/code/gnn.py."""

    def __init__(self, atom_fdim, n_conv_layers=3, conv_width=128, dense_size=128, dropout=0.1):
        super().__init__()
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        d = atom_fdim
        for _ in range(n_conv_layers):
            self.convs.append(GraphConv(d, conv_width))
            self.bns.append(nn.BatchNorm1d(conv_width))
            d = conv_width
        self.dense = nn.Linear(d, dense_size)
        self.bn_dense = nn.BatchNorm1d(dense_size)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(dense_size, 1)

    def forward(self, x, src, dst, bf, gidx, n_graphs):
        for conv, bn in zip(self.convs, self.bns):
            x = self.drop(bn(conv(x, src, dst)))
            if src.numel():                      # GraphPool: max over closed neighbourhood
                x = x.clone().index_reduce_(0, dst, x[src], "amax", include_self=True)
        x = self.bn_dense(self.dense(x))
        s = torch.zeros(n_graphs, x.shape[1], dtype=x.dtype, device=x.device).index_add_(0, gidx, x)
        cnt = torch.zeros(n_graphs, dtype=x.dtype, device=x.device).index_add_(
            0, gidx, torch.ones_like(gidx, dtype=x.dtype)).clamp(min=1).unsqueeze(1)
        return self.out(torch.tanh(s / cnt)).squeeze(-1)


class DMPNN(nn.Module):
    """Directed message passing (Yang et al., Chemprop).

    Edges are stored in reverse-adjacent pairs, so the reverse of edge e is e^1.
    The message into edge (u->v) sums incoming messages at u and subtracts the
    reverse edge, which is what keeps information from walking straight back.
    """

    def __init__(self, atom_fdim, bond_fdim, hidden=300, depth=3, dropout=0.1, ffn_hidden=300):
        super().__init__()
        self.W_i = nn.Linear(atom_fdim + bond_fdim, hidden, bias=False)
        self.W_h = nn.Linear(hidden, hidden, bias=False)
        self.W_o = nn.Linear(atom_fdim + hidden, hidden)
        self.depth = depth
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.Linear(hidden, ffn_hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(ffn_hidden, 1))

    def forward(self, x, src, dst, bf, gidx, n_graphs):
        n_edges = src.shape[0]
        if n_edges == 0:
            h_v = F.relu(self.W_o(torch.cat([x, torch.zeros(x.shape[0], self.W_h.out_features,
                                                            device=x.device)], 1)))
        else:
            rev = torch.arange(n_edges, device=x.device) ^ 1
            h0 = F.relu(self.W_i(torch.cat([x[src], bf], dim=1)))
            h = h0
            for _ in range(self.depth - 1):
                # a[u] = sum of messages on edges ending at u
                a = torch.zeros_like(h).index_add_(0, dst, h)
                m = a[src] - h[rev]
                h = self.drop(F.relu(h0 + self.W_h(m)))
            a = torch.zeros(x.shape[0], h.shape[1], dtype=h.dtype,
                            device=h.device).index_add_(0, dst, h)
            h_v = self.drop(F.relu(self.W_o(torch.cat([x, a], dim=1))))
        s = torch.zeros(n_graphs, h_v.shape[1], dtype=h_v.dtype,
                        device=h_v.device).index_add_(0, gidx, h_v)
        cnt = torch.zeros(n_graphs, dtype=h_v.dtype, device=h_v.device).index_add_(
            0, gidx, torch.ones_like(gidx, dtype=h_v.dtype)).clamp(min=1).unsqueeze(1)
        return self.ffn(s / cnt).squeeze(-1)


def suggest_deep(family: str, trial) -> dict:
    if family == "MLP":
        return {"width": trial.suggest_categorical("width", [128, 256, 512, 1024]),
                "n_layers": trial.suggest_int("n_layers", 1, 4),
                "dropout": trial.suggest_float("dropout", 0.0, 0.5),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128])}
    if family == "GCN":
        return {"conv_width": trial.suggest_categorical("conv_width", [64, 128, 256]),
                "n_conv_layers": trial.suggest_int("n_conv_layers", 2, 4),
                "dense_size": trial.suggest_categorical("dense_size", [64, 128, 256]),
                "dropout": trial.suggest_float("dropout", 0.0, 0.4),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128])}
    if family == "DMPNN":
        return {"hidden": trial.suggest_categorical("hidden", [150, 300, 600]),
                "depth": trial.suggest_int("depth", 2, 5),
                "ffn_hidden": trial.suggest_categorical("ffn_hidden", [150, 300, 600]),
                "dropout": trial.suggest_float("dropout", 0.0, 0.4),
                "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128])}
    if family == "ChemBERTa":
        return {"lr": trial.suggest_float("lr", 5e-6, 1e-4, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
                "dropout": trial.suggest_float("dropout", 0.0, 0.3),
                "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64])}
    raise KeyError(family)


MAX_EPOCHS = {"MLP": 300, "GCN": 300, "DMPNN": 200, "ChemBERTa": 40}
PATIENCE = {"MLP": 30, "GCN": 30, "DMPNN": 25, "ChemBERTa": 8}


def _torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def fit_predict_deep(family, params, D, tr, va, te, seed, device="cpu",
                     max_seconds: float | None = None) -> dict:
    """Train with early stopping on the validation partition; never touches test."""
    _torch_seed(seed)
    dev = torch.device(device)
    y = torch.as_tensor(D.y, dtype=torch.float32, device=dev)
    # target standardisation uses TRAINING statistics only
    mu, sd = float(D.y[tr].mean()), float(D.y[tr].std() + 1e-8)

    if family == "MLP":
        Xall = torch.as_tensor(D.ecfp4, dtype=torch.float32, device=dev)
        model = MLP(D.ecfp4.shape[1], params["width"], params["n_layers"], params["dropout"])
        fwd = lambda idx: model(Xall[idx])
    elif family in ("GCN", "DMPNN"):
        batcher = GraphBatcher(D.graphs)
        if family == "GCN":
            model = GCN(D.atom_fdim, params["n_conv_layers"], params["conv_width"],
                        params["dense_size"], params["dropout"])
        else:
            model = DMPNN(D.atom_fdim, D.bond_fdim, params["hidden"], params["depth"],
                          params["dropout"], params["ffn_hidden"])
        fwd = lambda idx: model(*batcher(idx, dev))
    elif family == "ChemBERTa":
        return _fit_predict_chemberta(params, D, tr, va, te, seed, dev, max_seconds)
    else:
        raise KeyError(family)

    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"],
                           weight_decay=params["weight_decay"])
    bs = params["batch_size"]
    rng = np.random.default_rng(seed)
    best, best_state, bad, epochs_run = np.inf, None, 0, 0
    t0 = time.perf_counter()

    for epoch in range(MAX_EPOCHS[family]):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = F.mse_loss(fwd(b), (y[b] - mu) / sd)
            loss.backward()
            opt.step()
        epochs_run = epoch + 1
        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(fwd(va), (y[va] - mu) / sd).item()
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE[family]:
                break
        if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
            break
    fit_s = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        pv = (fwd(va).cpu().numpy() * sd + mu)
        pt = (fwd(te).cpu().numpy() * sd + mu)
    pred_s = time.perf_counter() - t0
    return {"valid": pv, "test": pt, "fit_s": fit_s, "predict_s": pred_s, "epochs": epochs_run}


def _fit_predict_chemberta(params, D, tr, va, te, seed, dev, max_seconds):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    _torch_seed(seed)
    tok = AutoTokenizer.from_pretrained(CHEMBERTA)
    # the checkpoint's head is a 199-task multi-task regressor; it is discarded and
    # a fresh single-output head is initialised, which is the intended fine-tuning path
    model = AutoModelForSequenceClassification.from_pretrained(
        CHEMBERTA, num_labels=1, problem_type="regression",
        hidden_dropout_prob=params["dropout"], ignore_mismatched_sizes=True).to(dev)
    enc = tok(D.smiles, padding=True, truncation=True, max_length=256, return_tensors="pt")
    ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
    y = torch.as_tensor(D.y, dtype=torch.float32, device=dev)
    mu, sd = float(D.y[tr].mean()), float(D.y[tr].std() + 1e-8)
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"],
                            weight_decay=params["weight_decay"])
    bs, rng = params["batch_size"], np.random.default_rng(seed)
    best, best_state, bad, epochs_run = np.inf, None, 0, 0

    def predict(idx):
        out = []
        for i in range(0, len(idx), 128):
            b = idx[i:i + 128]
            out.append(model(input_ids=ids[b], attention_mask=mask[b]).logits.squeeze(-1))
        return torch.cat(out)

    t0 = time.perf_counter()
    for epoch in range(MAX_EPOCHS["ChemBERTa"]):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = F.mse_loss(
                model(input_ids=ids[b], attention_mask=mask[b]).logits.squeeze(-1),
                (y[b] - mu) / sd)
            loss.backward()
            opt.step()
        epochs_run = epoch + 1
        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(predict(va), (y[va] - mu) / sd).item()
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE["ChemBERTa"]:
                break
        if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
            break
    fit_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        pv = predict(va).cpu().numpy() * sd + mu
        pt = predict(te).cpu().numpy() * sd + mu
    pred_s = time.perf_counter() - t0
    return {"valid": pv, "test": pt, "fit_s": fit_s, "predict_s": pred_s, "epochs": epochs_run}


# ============================================================ registry
# LightGBM: upper bound on trees; early stopping on the validation partition picks
# the realised count. See suggest_classical() for why n_estimators is not tuned.
LGBM_MAX_TREES = 2000
LGBM_PATIENCE = 50

CLASSICAL = ["RF", "LGBM", "SVR", "kNN"]
DEEP = ["MLP", "GCN", "DMPNN", "ChemBERTa"]
ALL_FAMILIES = CLASSICAL + DEEP
REPRESENTATION = {"RF": "ecfp4", "LGBM": "ecfp4", "SVR": "ecfp4", "kNN": "ecfp4",
                  "MLP": "ecfp4", "GCN": "graph", "DMPNN": "graph", "ChemBERTa": "smiles"}


def suggest(family, trial):
    return suggest_classical(family, trial) if family in CLASSICAL else suggest_deep(family, trial)


def fit_predict(family, params, D, tr, va, te, seed, device="cpu", max_seconds=None):
    if family in CLASSICAL:
        return fit_predict_classical(family, params, D, tr, va, te, seed, device)
    return fit_predict_deep(family, params, D, tr, va, te, seed, device, max_seconds)
