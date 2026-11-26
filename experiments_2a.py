"""Tongue as the fourth class: BCI Competition IV 2a (9 subjects, 22 channels).

    .venv/bin/python experiments_2a.py

A. New user, no labelled data (leave-one-subject-out):
     4dir  left / right / feet / tongue
     lr    left vs right          ud   tongue vs feet (the up/down axis with tongue = up)
     3dir  left / right / feet
B. Per-user model, 4 classes: train on day 1 (or its first 48 / 144 trials), test on day 2.
     cov            tangent space + LR on the user's own data only
     eegnet-scratch EEGNet on the user's own data only
     eegnet-ft      EEGNet pre-trained on the other 8 subjects, fine-tuned on the user
Same windows (3 s), features and nets as the PhysioNet experiments.
Results are appended to results/experiments.json under "2a/...".
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import experiments as E
from mi import data2a as D
from mi import model, net

SF, WIN = E.SF, 3.0
N_WIN = int(WIN * SF)
TASKS = {"4dir": [D.LEFT, D.RIGHT, D.FEET, D.TONGUE], "lr": [D.LEFT, D.RIGHT],
         "ud": [D.TONGUE, D.FEET], "3dir": [D.LEFT, D.RIGHT, D.FEET]}
CALIB_SIZES = [48, 144, 288]  # trials of day 1 used (48 = one 6-minute run)


def windows(X):
    W = np.concatenate([X[:, :, int(st * SF):int(st * SF) + N_WIN] for st in E.STARTS[WIN]])
    return W, np.tile(np.arange(len(X)), len(E.STARTS[WIN]))


def load():
    """Per-trial arrays for all subjects; alignment / recentring is per subject-session, unlabelled."""
    Xa, F, y, subj, ses, order = [], [], [], [], [], []
    sos = butter(4, (8, 30), "band", fs=SF, output="sos")
    for s in D.SUBJECTS:
        X, ys, ss, _ = D.load_subject(s)
        for k in (0, 1):
            Xk = X[ss == k]
            Xa.append(np.einsum("cd,ndt->nct", net.alignment_matrix(Xk), Xk).astype(np.float32))
            W, tr = windows(sosfiltfilt(sos, Xk.astype(np.float64), axis=-1))
            C, _ = model.recenter(model.covariances(W))
            T = E.tangent_identity(C).astype(np.float32)
            F.append(np.stack([T[tr == i] for i in range(len(Xk))]))  # (n_trials, n_windows, d)
            y.append(ys[ss == k].astype(int)), subj.append(np.full(len(Xk), s))
            ses.append(np.full(len(Xk), k)), order.append(np.arange(len(Xk)))
    return tuple(np.concatenate(a) for a in (Xa, F, y, subj, ses, order))


def relabel(task, y):
    remap = np.full(4, -1)
    remap[TASKS[task]] = np.arange(len(TASKS[task]))
    return remap[y]


def report(name, task, res):
    E.record(name, res)
    labels = [D.NAMES[c] for c in TASKS[task]]
    print("      rows = true, cols = predicted:", labels)
    for lab, row in zip(labels, res["confusion"]):
        print(f"      {lab:6s}", "  ".join(f"{v:.2f}" for v in row), flush=True)
    print("      per subject:", {k: round(v, 2) for k, v in res["per_subject_trial"].items()}, flush=True)


def cov_fit_predict(Ftr, ytr, Fte):
    """Train on every window of the training trials; return per-window probabilities."""
    n_w = Ftr.shape[1]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    clf.fit(Ftr.reshape(-1, Ftr.shape[-1]), np.repeat(ytr, n_w))
    return clf.predict_proba(Fte.reshape(-1, Fte.shape[-1]))


def net_predict(m, X):
    W, tr = windows(X)
    p = net.predict_proba(m, W)
    return np.concatenate([p[tr == i] for i in range(len(X))])  # trial-major order, like cov


def expand(a, n_w):
    return np.repeat(a, n_w)


if __name__ == "__main__":
    Xa, F, y_all, subj, ses, order = load()
    n_w = F.shape[1]
    trial_id = np.arange(len(y_all))
    within = {f"{m}/{n}": [] for m in ("cov", "eegnet-scratch", "eegnet-ft") for n in CALIB_SIZES}
    within["eegnet-pretrained-only/0"] = []

    for task in TASKS:
        keep = np.isin(y_all, TASKS[task])
        y = relabel(task, y_all)
        k = len(TASKS[task])
        P_cov, P_net = np.zeros((len(y), n_w, k)), np.zeros((len(y), n_w, k))
        for s in D.SUBJECTS:
            tr, te = keep & (subj != s), keep & (subj == s)
            P_cov[te] = cov_fit_predict(F[tr], y[tr], F[te]).reshape(-1, n_w, k)
            m = net.train_eegnet(Xa[tr], y[tr], k, N_WIN, SF, epochs=40)
            P_net[te] = net_predict(m, Xa[te]).reshape(-1, n_w, k)

            if task == "4dir":  # ---- B: per-user models, test on this subject's day 2
                day2 = te & (ses == 1)
                rec = dict(y=y[day2], g=subj[day2], t=trial_id[day2])
                within["eegnet-pretrained-only/0"].append((net_predict(m, Xa[day2]), rec))
                for n in CALIB_SIZES:
                    cal = te & (ses == 0) & (order < n)
                    within[f"cov/{n}"].append((cov_fit_predict(F[cal], y[cal], F[day2]), rec))
                    ft = net.train_eegnet(Xa[cal], y[cal], k, N_WIN, SF, epochs=30, lr=5e-4, batch=16, init=m)
                    within[f"eegnet-ft/{n}"].append((net_predict(ft, Xa[day2]), rec))
                    sc = net.train_eegnet(Xa[cal], y[cal], k, N_WIN, SF, epochs=150, batch=32)
                    within[f"eegnet-scratch/{n}"].append((net_predict(sc, Xa[day2]), rec))
            print(f"  [{task}] subject {s} done", flush=True)

        for name, P in (("cov", P_cov), ("eegnet", P_net)):
            res = E.score(expand(y[keep], n_w), P[keep].reshape(-1, k), expand(subj[keep], n_w),
                          expand(trial_id[keep], n_w))
            report(f"2a/cross-subject/{task}/{name}", task, res)

    for name, parts in within.items():
        proba = np.concatenate([p for p, _ in parts])
        yy, gg, tt = (np.concatenate([expand(r[key], n_w) for _, r in parts]) for key in ("y", "g", "t"))
        report(f"2a/day1-to-day2/4dir/{name}-trials", "4dir", E.score(yy, proba, gg, tt))
