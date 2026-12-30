"""Optional challenger: combined actuarial neural network (CANN).

The network starts at the spline GLM and learns only what the GLM misses
(Schelldorfer and Wüthrich, 2019). Needs PyTorch: pip install -e ".[challenger]"
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from claims.data import CATEGORICAL, FEATURES, NUMERIC, SEED
from claims.frequency import balance, fit_model


class CANN(nn.Module):
    def __init__(self, n_numeric, levels, width=(64, 32), dim=3):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(n + 1, dim) for n in levels)
        layers, size = [], n_numeric + dim * len(levels)
        for w in width:
            layers += [nn.Linear(size, w), nn.Tanh(), nn.Dropout(0.05)]
            size = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(size, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, c, log_glm):
        h = torch.cat([x, *[e(c[:, i]) for i, e in enumerate(self.emb)]], dim=1)
        return log_glm + self.head(self.body(h)).squeeze(1)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, n_nets: int = 3, epochs: int = 40) -> np.ndarray:
    """Average of several networks. Early stopping uses a part of the training data."""
    glm = fit_model("Spline GLM", train)
    mean, sd = train[NUMERIC].mean(), train[NUMERIC].std()

    def tensors(d):
        x = torch.tensor(((d[NUMERIC] - mean) / sd).to_numpy(), dtype=torch.float32)
        c = torch.tensor(np.column_stack([d[k].cat.codes for k in CATEGORICAL]).astype(np.int64))
        g = torch.tensor(np.log(glm.predict(d[FEATURES])), dtype=torch.float32)
        return x, c, g

    X, y = tensors(train), torch.tensor(train["Claims"].to_numpy(), dtype=torch.float32)
    v, T = torch.tensor(train["Exposure"].to_numpy(), dtype=torch.float32), tensors(test)

    def loss(net, i):
        eta = net(X[0][i], X[1][i], X[2][i])
        return (v[i] * torch.exp(eta) - y[i] * eta).sum() / v[i].sum()

    pred_train, pred_test = 0, 0
    for k in range(n_nets):
        torch.manual_seed(SEED + k)
        net = CANN(len(NUMERIC), [len(train[c].cat.categories) for c in CATEGORICAL])
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        perm = torch.randperm(len(y))
        hold, fit = perm[: len(y) // 10], perm[len(y) // 10 :]
        best, wait, state = np.inf, 0, None
        for _ in range(epochs):
            net.train()
            for i in fit[torch.randperm(len(fit))].split(5000):
                opt.zero_grad()
                loss(net, i).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                now = loss(net, hold).item()
            if now < best - 1e-6:
                best, wait, state = now, 0, {n: p.clone() for n, p in net.state_dict().items()}
            else:
                wait += 1
                if wait >= 5:
                    break
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            pred_train = pred_train + torch.exp(net(*X)).numpy() / n_nets
            pred_test = pred_test + torch.exp(net(*T)).numpy() / n_nets
    return pred_test * balance(pred_train, train["Claims"].to_numpy(), train["Exposure"].to_numpy())


def cross_predict(df: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(df))
    for fold in sorted(df["fold"].unique()):
        test = (df["fold"] == fold).to_numpy()
        out[test] = fit_predict(df[~test], df[test])
        print(f"fold {fold} done", flush=True)
    return out
