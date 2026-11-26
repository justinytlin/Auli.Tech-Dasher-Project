"""Compare ways of improving the baseline, all on the same subject-level folds.

    .venv/bin/python experiments.py cov     # covariance / tangent-space variants
    .venv/bin/python experiments.py net     # EEGNet variants

Every number is cross-subject (test subjects never seen in training) on the
94 dev subjects; the 10 held-out subjects stay untouched for the final model.
Reported per config: mean-over-subjects accuracy per window and per trial
(trial = average probability over that trial's windows).
Results are appended to results/experiments.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mi import data, model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "experiments.json"
SF = int(data.SFREQ)
N_HOLDOUT = 10
DEV, HOLDOUT = data.SUBJECTS[:-N_HOLDOUT], data.SUBJECTS[-N_HOLDOUT:]

CHANNELS = dict(data.CHANNEL_SETS, motor21=[
    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"])
BANDS = {"8-30": [(8, 30)], "4-40": [(4, 40)], "fb3": [(8, 13), (13, 20), (20, 30)],
         "fb5": [(4, 8), (8, 13), (13, 20), (20, 30), (30, 40)]}
# Fixed test/train window starts (seconds after cue) for each window length.
STARTS = {2.0: [0.5, 1.0, 1.5, 2.0], 3.0: [0.5, 1.0], 1.0: [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]}


def subject_folds(seed=0):
    dev = np.array(DEV)
    return [(dev[tr], dev[te]) for tr, te in KFold(5, shuffle=True, random_state=seed).split(dev)]


def score(y, proba, g, trial):
    """Mean over subjects of window accuracy and trial accuracy."""
    pred = proba.argmax(1)
    win_acc, trial_acc = [], []
    for s in np.unique(g):
        m = g == s
        win_acc.append((pred[m] == y[m]).mean())
        t_ids = np.unique(trial[m])
        hits = [proba[m][trial[m] == t].mean(0).argmax() == y[m][trial[m] == t][0] for t in t_ids]
        trial_acc.append(np.mean(hits))
    k = proba.shape[1]
    conf = np.array([[np.mean(pred[y == a] == b) for b in range(k)] for a in range(k)])  # rows = true class
    return {"balanced": float(np.mean(np.diag(conf))), "confusion": conf.round(3).tolist(),
            "window": float(np.mean(win_acc)), "window_std": float(np.std(win_acc)),
            "trial": float(np.mean(trial_acc)), "frac_subj_above_70": float(np.mean(np.array(trial_acc) >= 0.7)),
            "per_subject_trial": dict(zip(map(int, np.unique(g)), map(float, trial_acc)))}


def record(name, res):
    allr = json.loads(OUT.read_text()) if OUT.exists() else {}
    allr[name] = res
    OUT.write_text(json.dumps(allr, indent=1))
    print(f"{name:52s} window {res['window']:.3f}  balanced {res['balanced']:.3f}  trial {res['trial']:.3f}  "
          f"(>=70%: {res['frac_subj_above_70']:.0%} of subjects)", flush=True)


# --------------------------------------------------------------------------- covariance models
def tangent_identity(covs):
    """Log-map at identity -> vectorised upper triangle (valid because data are recentred)."""
    w, v = np.linalg.eigh(covs)
    L = (v * np.log(w)[:, None, :]) @ np.swapaxes(v, 1, 2)
    iu = np.triu_indices(covs.shape[1])
    return L[:, iu[0], iu[1]] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2))


def subject_cov_features(s, picks, bands, win):
    X, y, _ = data.load_subject_wide(s)
    X = X[:, picks].astype(np.float64)
    n_win = int(win * SF)
    feats = []
    for lo, hi in bands:
        Xb = X if (lo, hi) == (4, 40) else sosfiltfilt(butter(4, (lo, hi), "band", fs=SF, output="sos"), X, axis=-1)
        W = np.concatenate([Xb[:, :, int(st * SF):int(st * SF) + n_win] for st in STARTS[win]])
        C, _ = model.recenter(model.covariances(W))  # unlabelled, uses rest windows too
        feats.append(tangent_identity(C))
    trial = np.tile(np.arange(len(X)), len(STARTS[win]))
    return np.hstack(feats).astype(np.float32), y[trial].astype(int), np.full(len(trial), s), trial


def run_cov(chan, band, win, n_classes, C=0.1):
    ch = data.load_subject_wide(1)[2]
    picks = list(range(64)) if CHANNELS[chan] is None else [ch.index(c) for c in CHANNELS[chan]]
    parts = Parallel(n_jobs=6)(delayed(subject_cov_features)(s, picks, BANDS[band], win) for s in DEV)
    F, y, g, trial = (np.concatenate(p) for p in zip(*parts))
    if n_classes == 2:
        keep = y < 2
        F, y, g, trial = F[keep], y[keep], g[keep], trial[keep]
    proba = np.zeros((len(y), n_classes))
    for tr_s, te_s in subject_folds():
        tr, te = np.isin(g, tr_s), np.isin(g, te_s)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        proba[te] = clf.fit(F[tr], y[tr]).predict_proba(F[te])
    record(f"cov/{chan}/{band}/{win:.0f}s/{n_classes}cls", score(y, proba, g, trial))


# --------------------------------------------------------------------------- EEGNet
def load_aligned(subjects, picks, shrink=0.0):
    from mi import net
    Xs, ys, gs = [], [], []
    for s in subjects:
        X, y, _ = data.load_subject_wide(s)
        X = X[:, picks]
        Xs.append(np.einsum("cd,ndt->nct", net.alignment_matrix(X, shrink), X).astype(np.float32))
        ys.append(y.astype(int)), gs.append(np.full(len(y), s))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)


def test_windows(X, y, g, win):
    n_win = int(win * SF)
    W = np.concatenate([X[:, :, int(st * SF):int(st * SF) + n_win] for st in STARTS[win]])
    trial = np.tile(np.arange(len(X)), len(STARTS[win]))
    return W, y[trial], g[trial], trial


def run_net(chan, win, n_classes, epochs=40, F1=8, shrink=0.0, class_weight=None, calib=False, tag="", cache={}):
    """calib=True additionally fine-tunes on each test subject's first third of trials
    (about one 2-minute run) and scores base vs fine-tuned on the remaining two thirds."""
    from mi import net
    ch = data.load_subject_wide(1)[2]
    picks = list(range(64)) if CHANNELS[chan] is None else [ch.index(c) for c in CHANNELS[chan]]
    if (chan, shrink) not in cache:
        cache.clear()
        cache[(chan, shrink)] = load_aligned(DEV, picks, shrink)
    X, y, g = cache[(chan, shrink)]
    if n_classes == 2:
        keep = y < 2
        X, y, g = X[keep], y[keep], g[keep]
    # position of each trial within its subject's session, 0..1 (trials are chronological)
    pos = np.concatenate([np.arange(n) / n for n in [np.sum(g == s) for s in np.unique(g)]])
    W, yw, gw, trial = test_windows(X, y, g, win)
    posw = pos[trial]
    proba, proba_ft = np.zeros((len(yw), n_classes)), np.zeros((len(yw), n_classes))
    t0 = time.time()
    for tr_s, te_s in subject_folds():
        tr = np.isin(g, tr_s)
        m = net.train_eegnet(X[tr], y[tr], n_classes, int(win * SF), SF, epochs=epochs, F1=F1,
                             class_weight=class_weight)
        te = np.isin(gw, te_s)
        proba[te] = net.predict_proba(m, W[te])
        if calib:
            for s in te_s:
                c = (g == s) & (pos < 1 / 3)
                ft = net.train_eegnet(X[c], y[c], n_classes, int(win * SF), SF, epochs=30, lr=5e-4,
                                      batch=16, init=m, class_weight=class_weight)
                w = gw == s
                proba_ft[w] = net.predict_proba(ft, W[w])
    name = f"eegnet/{chan}/4-40/{win:.0f}s/{n_classes}cls{tag}"
    res = score(yw, proba, gw, trial)
    res["minutes"] = (time.time() - t0) / 60
    record(name, res)
    np.save(ROOT / "results" / (name.replace("/", "_") + "_proba.npy"), proba)
    if calib:
        late = posw >= 1 / 3
        record(name + " [last 2/3, no calibration]", score(yw[late], proba[late], gw[late], trial[late]))
        record(name + " [last 2/3, fine-tuned on first 1/3]", score(yw[late], proba_ft[late], gw[late], trial[late]))


if __name__ == "__main__":
    stage = sys.argv[1]
    OUT.parent.mkdir(exist_ok=True)
    if stage == "cov":
        for chan, band, win in [("motor11", "8-30", 2.0), ("motor11", "8-30", 3.0), ("motor11", "fb3", 2.0),
                                ("motor11", "fb3", 3.0), ("motor11", "fb5", 3.0), ("motor21", "8-30", 3.0),
                                ("motor21", "fb3", 2.0), ("motor21", "fb3", 3.0), ("all64", "8-30", 3.0),
                                ("c3czc4", "fb3", 3.0)]:
            run_cov(chan, band, win, 2)
        for chan, band, win in [("motor21", "fb3", 2.0), ("motor21", "fb3", 3.0)]:
            run_cov(chan, band, win, 3)
    elif stage == "net":
        for chan, win, k in [("all64", 2.0, 2), ("all64", 3.0, 2), ("motor21", 2.0, 2), ("motor21", 3.0, 2),
                             ("all64", 2.0, 3), ("motor21", 2.0, 3)]:
            run_net(chan, win, k)
    elif stage == "net2":
        run_net("motor21", 3.0, 2, epochs=100, tag="/100ep")
        run_net("motor21", 3.0, 2, epochs=100, F1=16, tag="/100ep-F16")
        run_net("motor21", 2.0, 2, calib=True, tag="/calib")
        run_net("motor21", 2.0, 3, class_weight=[1.0, 1.0, 0.5], calib=True, tag="/weighted")
        run_net("all64", 3.0, 2, shrink=0.1, tag="/shrinkEA")
    elif stage == "net3":  # after fixing the spatial layer for MPS
        run_net("motor21", 3.0, 2, tag="/v2")
        run_net("motor21", 2.0, 2, calib=True, tag="/v2")
        run_net("motor11", 3.0, 2, tag="/v2")
        run_net("motor21", 2.0, 3, class_weight=[1.0, 1.0, 0.5], tag="/v2-weighted")
        run_net("all64", 3.0, 2, tag="/v2")
        run_net("all64", 2.0, 2, calib=True, tag="/v2")
        run_net("all64", 3.0, 2, shrink=0.1, tag="/v2-shrinkEA")
        run_net("all64", 2.0, 3, class_weight=[1.0, 1.0, 0.5], tag="/v2-weighted")
