"""Can we add left/right? Cross-subject tests on PhysioNet using all six imagery runs.

    .venv/bin/python experiments_4dir.py

Imagined movements available in the dataset:
    left fist, right fist   (runs 4, 8, 12)
    both fists, both feet   (runs 6, 10, 14)
Class sets tested (same 5 subject-level folds as experiments.py, 94 dev subjects):
    lr    left vs right                      -> horizontal axis on its own
    ud    both hands vs feet                 -> vertical axis on its own (reference)
    3dir  left / right / feet
    4dir  left / right / both hands / feet   -> one decoder for all four directions
Results are appended to results/experiments.json under "4dir/...".
"""
import time

import numpy as np
from joblib import Parallel, delayed
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import experiments as E
from mi import data, model, net

SF = E.SF
TASKS = {
    "lr": [data.LEFT, data.RIGHT],
    "ud": [data.HANDS, data.FOOT],
    "3dir": [data.LEFT, data.RIGHT, data.FOOT],
    "4dir": [data.LEFT, data.RIGHT, data.HANDS, data.FOOT],
}
NAMES = {data.LEFT: "left", data.RIGHT: "right", data.HANDS: "hands", data.FOOT: "feet"}


def picks_for(chan):
    ch = data.load_subject_wide(1)[2]
    return list(range(64)) if E.CHANNELS[chan] is None else [ch.index(c) for c in E.CHANNELS[chan]]


def select(task, y, *arrays):
    """Keep only the task's classes and relabel them 0..k-1 in TASKS order."""
    classes = TASKS[task]
    keep = np.isin(y, classes)
    remap = np.full(8, -1)
    remap[classes] = np.arange(len(classes))
    return (remap[y[keep]],) + tuple(a[keep] for a in arrays)


def report(name, task, res):
    E.record(name, res)
    labels = [NAMES[c] for c in TASKS[task]]
    print("      rows = true, cols = predicted:", labels)
    for lab, row in zip(labels, res["confusion"]):
        print(f"      {lab:6s}", "  ".join(f"{v:.2f}" for v in row), flush=True)


# ------------------------------------------------------------------ EEGNet
def load_aligned(chan):
    picks = picks_for(chan)
    Xs, ys, gs = [], [], []
    for s in E.DEV:
        X, y, _ = data.load_subject_4dir(s)
        X = X[:, picks]
        # one alignment matrix per subject from all their trials (unlabelled)
        Xs.append(np.einsum("cd,ndt->nct", net.alignment_matrix(X), X).astype(np.float32))
        ys.append(y.astype(int)), gs.append(np.full(len(y), s))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)


def run_net(task, chan, win, bundle):
    X, y, g = bundle
    y, X, g = select(task, y, X, g)
    k = len(TASKS[task])
    W, yw, gw, trial = E.test_windows(X, y, g, win)
    proba = np.zeros((len(yw), k))
    t0 = time.time()
    for tr_s, te_s in E.subject_folds():
        tr = np.isin(g, tr_s)
        m = net.train_eegnet(X[tr], y[tr], k, int(win * SF), SF, epochs=40)
        te = np.isin(gw, te_s)
        proba[te] = net.predict_proba(m, W[te])
    res = E.score(yw, proba, gw, trial)
    res["minutes"] = (time.time() - t0) / 60
    report(f"4dir/{task}/eegnet/{chan}/{win:.0f}s", task, res)


# ------------------------------------------------------------------ covariance model
def subject_cov(s, picks, win):
    X, y, _ = data.load_subject_4dir(s)
    X = sosfiltfilt(butter(4, (8, 30), "band", fs=SF, output="sos"), X[:, picks].astype(np.float64), axis=-1)
    n_win = int(win * SF)
    W = np.concatenate([X[:, :, int(st * SF):int(st * SF) + n_win] for st in E.STARTS[win]])
    C, _ = model.recenter(model.covariances(W))
    trial = np.tile(np.arange(len(X)), len(E.STARTS[win])) + s * 10000  # unique across subjects
    return E.tangent_identity(C).astype(np.float32), y[trial - s * 10000].astype(int), np.full(len(trial), s), trial


def run_cov(task, chan, win, feats):
    F, y, g, trial = feats
    y, F, g, trial = select(task, y, F, g, trial)
    k = len(TASKS[task])
    proba = np.zeros((len(y), k))
    for tr_s, te_s in E.subject_folds():
        tr, te = np.isin(g, tr_s), np.isin(g, te_s)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        proba[te] = clf.fit(F[tr], y[tr]).predict_proba(F[te])
    report(f"4dir/{task}/cov/{chan}/8-30/{win:.0f}s", task, E.score(y, proba, g, trial))


if __name__ == "__main__":
    chan = "motor21"
    parts = Parallel(n_jobs=6)(delayed(subject_cov)(s, picks_for(chan), 3.0) for s in E.DEV)
    feats = tuple(np.concatenate(p) for p in zip(*parts))
    for task in TASKS:
        run_cov(task, chan, 3.0, feats)
    del feats, parts

    bundle = load_aligned(chan)
    for task in TASKS:
        for win in (2.0, 3.0):
            run_net(task, chan, win, bundle)
    del bundle

    bundle = load_aligned("all64")
    for task in ("lr", "4dir"):
        run_net(task, "all64", 3.0, bundle)
