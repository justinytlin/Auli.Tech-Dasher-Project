"""Feature extraction and classifiers for hand-vs-foot motor imagery.

Everything works on spatial covariance matrices of short band-passed EEG windows,
which is what both CSP and Riemannian tangent-space classifiers consume.
"""
import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.spatialfilters import CSP
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.mean import mean_riemann
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WIN_SEC = 2.0   # classifier window length
STEP_SEC = 0.5  # hop between training windows cut from one trial


def cut_windows(X, sfreq, win=WIN_SEC, step=STEP_SEC):
    """(n_trials, ch, t) -> (n_trials * k, ch, win) plus the trial index of each window."""
    n_win, n_step = int(win * sfreq), int(step * sfreq)
    starts = range(0, X.shape[-1] - n_win + 1, n_step)
    W = np.concatenate([X[:, :, s:s + n_win] for s in starts])
    trial = np.tile(np.arange(len(X)), len(starts))
    return W, trial


def covariances(W):
    """Shrinkage (OAS) covariance per window; float64 for numerical stability."""
    return Covariances(estimator="oas").transform(W.astype(np.float64))


def recenter(covs, ref=None):
    """Whiten covariances by a reference (default: their own Riemannian mean).

    Doing this per subject/session removes most of the between-person shift and
    needs no labels, so it can be done online from a minute or two of any EEG.
    """
    if ref is None:
        ref = mean_riemann(covs)
    w = invsqrtm(ref)
    return w @ covs @ w, ref


def recenter_by_group(covs, groups):
    out = np.empty_like(covs)
    for g in np.unique(groups):
        m = groups == g
        out[m], _ = recenter(covs[m])
    return out


def make_csp_lda(n_ch):
    return make_pipeline(CSP(nfilter=min(6, n_ch), log=True), LinearDiscriminantAnalysis())


def make_ts_lr():
    return make_pipeline(TangentSpace(metric="riemann"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000))
