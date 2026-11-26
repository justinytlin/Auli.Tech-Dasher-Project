"""EEGNet (Lawhern et al. 2018) with global time pooling, plus Euclidean alignment.

Global pooling makes the net independent of window length, so the same weights
can score 2 s or 3 s windows online.
"""
import numpy as np
import torch
from torch import nn


def pick_device():
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


class EEGNet(nn.Module):
    def __init__(self, n_ch, n_classes, sfreq=160, F1=8, D=2, dropout=0.25):
        super().__init__()
        F2 = F1 * D
        k = int(sfreq // 2)
        self.temporal = nn.Sequential(nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
                                      nn.BatchNorm2d(F1))
        # Depthwise spatial filter, written as an einsum: the equivalent grouped
        # Conv2d with an (n_ch, 1) kernel does not train on Apple's MPS backend.
        self.spatial = nn.Parameter(torch.randn(F1, D, n_ch) / np.sqrt(n_ch))
        self.rest = nn.Sequential(
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            nn.Conv2d(F2, F2, (1, 16), padding=(0, 8), groups=F2, bias=False),
            nn.Conv2d(F2, F2, 1, bias=False), nn.BatchNorm2d(F2),
            nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
        )
        self.head = nn.Linear(F2, n_classes)

    def forward(self, x):  # x: (batch, ch, time)
        h = self.temporal(x[:, None])                         # (b, F1, ch, t)
        h = torch.einsum("bfct,fdc->bfdt", h, self.spatial)   # (b, F1, D, t)
        h = h.flatten(1, 2)[:, :, None]                       # (b, F2, 1, t)
        return self.head(self.rest(h).mean(dim=(2, 3)))


def alignment_matrix(X, shrink=0.0):
    """Euclidean alignment (He & Wu 2020): R^-1/2 of the mean spatial covariance.

    X: (n, ch, t) of *any* EEG from one user/session, labels not needed.
    Multiply every window by the returned matrix before the net.
    """
    X = X.astype(np.float64)
    R = np.einsum("nct,ndt->cd", X, X) / (X.shape[0] * X.shape[2])
    if shrink:  # needed for dense montages, where R is badly conditioned
        R = (1 - shrink) * R + shrink * np.trace(R) / len(R) * np.eye(len(R))
    w, v = np.linalg.eigh(R)
    return ((v / np.sqrt(np.maximum(w, 1e-10))) @ v.T).astype(np.float32)


def train_eegnet(X, y, n_classes, win, sfreq=160, epochs=40, lr=2e-3, batch=64, seed=0, device=None,
                 min_start=40, F1=8, init=None, class_weight=None):
    """X: aligned trials (n, ch, t) float32. Trains on random `win`-sample crops."""
    device = device or pick_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xt = torch.from_numpy(X).to(device)
    yt = torch.from_numpy(y.astype(np.int64)).to(device)
    if init is None:
        net = EEGNet(X.shape[1], n_classes, sfreq, F1=F1).to(device)
    else:  # fine-tune a copy of an existing net (per-user calibration)
        import copy
        net = copy.deepcopy(init).to(device)
    cw = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * int(np.ceil(len(X) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    max_start = X.shape[2] - win
    for _ in range(epochs):
        net.train()
        perm = torch.from_numpy(rng.permutation(len(X))).to(device)
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            s = int(rng.integers(min_start, max_start + 1))
            loss = nn.functional.cross_entropy(net(Xt[idx, :, s:s + win]), yt[idx], weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


@torch.no_grad()
def predict_proba(net, W, batch=512):
    """W: aligned windows (n, ch, win) float32 -> class probabilities (n, n_classes)."""
    device = next(net.parameters()).device
    out = [torch.softmax(net(torch.from_numpy(W[i:i + batch]).to(device)), 1).cpu().numpy()
           for i in range(0, len(W), batch)]
    return np.concatenate(out)
