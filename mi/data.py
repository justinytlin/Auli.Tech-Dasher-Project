"""Load hand-vs-foot motor imagery trials from the PhysioNet EEG Motor
Movement/Imagery dataset (EEGBCI; Schalk et al. 2004, 109 subjects, 64 ch, 160 Hz).

Runs 6, 10, 14 are *imagined* movement: T1 = both fists, T2 = both feet.
Labels used throughout this project:  1 = hand (cursor UP),  0 = foot (cursor DOWN).
"""
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"

IMAGERY_RUNS = [6, 10, 14]  # imagine both fists vs both feet
# Subjects with known annotation / sampling-rate problems in this dataset.
BAD_SUBJECTS = {88, 89, 92, 100, 104}
SUBJECTS = [s for s in range(1, 110) if s not in BAD_SUBJECTS]

SFREQ = 160.0
BAND = (8.0, 30.0)  # mu + beta, where hand/foot ERD lives
TMIN, TMAX = 0.5, 4.0  # seconds after cue kept for each trial

# Channel subsets, to estimate what a sparser headset would give us.
CHANNEL_SETS = {
    "all64": None,
    "motor11": ["FC3", "FCz", "FC4", "C3", "C1", "Cz", "C2", "C4", "CP3", "CPz", "CP4"],
    "c3czc4": ["C3", "Cz", "C4"],
}


def load_raw(subject: int, runs=IMAGERY_RUNS, band=BAND) -> mne.io.Raw:
    """Download (if needed) and return band-passed continuous data for one subject."""
    DATA_DIR.mkdir(exist_ok=True)
    files = eegbci.load_data(subject, runs, path=str(DATA_DIR), update_path=False, verbose="error")
    raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True, verbose="error") for f in files])
    eegbci.standardize(raw)  # "C3.." -> "C3"
    raw.set_montage("standard_1005", verbose="error")
    if raw.info["sfreq"] != SFREQ:
        raw.resample(SFREQ, verbose="error")
    if band:
        raw.filter(*band, fir_design="firwin", skip_by_annotation="edge", verbose="error")
    return raw


def load_subject(subject: int):
    """Return (X, y, ch_names): X is (n_trials, 64, n_times) float32 in volts*1e6."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"S{subject:03d}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return d["X"], d["y"], list(d["ch_names"])
    raw = load_raw(subject)
    events, _ = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 0}, verbose="error")
    epochs = mne.Epochs(raw, events, {"hand": 1, "foot": 0}, TMIN, TMAX,
                        baseline=None, preload=True, verbose="error")
    X = (epochs.get_data(copy=False) * 1e6).astype(np.float32)
    y = epochs.events[:, 2].astype(np.int8)
    np.savez_compressed(cache, X=X, y=y, ch_names=np.array(epochs.ch_names))
    return X, y, epochs.ch_names


WIDE_BAND = (4.0, 40.0)


def load_subject_wide(subject: int):
    """Like load_subject but 4-40 Hz, 0-4 s, and with rest trials.

    Labels: 0 = foot, 1 = hand, 2 = rest.  Sub-bands / crops are taken downstream.
    """
    cache = CACHE_DIR / f"wide_S{subject:03d}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return d["X"], d["y"], list(d["ch_names"])
    raw = load_raw(subject, band=WIDE_BAND)
    events, _ = mne.events_from_annotations(raw, event_id={"T0": 2, "T1": 1, "T2": 0}, verbose="error")
    epochs = mne.Epochs(raw, events, {"rest": 2, "hand": 1, "foot": 0}, 0.0, 4.0,
                        baseline=None, preload=True, verbose="error")
    X = (epochs.get_data(copy=False) * 1e6).astype(np.float32)
    y = epochs.events[:, 2].astype(np.int8)
    np.savez(cache, X=X, y=y, ch_names=np.array(epochs.ch_names))
    return X, y, epochs.ch_names


LR_RUNS = [4, 8, 12]  # imagine left fist (T1) vs right fist (T2)
# Unified labels across both run types.
FOOT, HANDS, REST, LEFT, RIGHT = 0, 1, 2, 3, 4


def load_subject_lr(subject: int):
    """Left/right fist imagery runs, 4-40 Hz, 0-4 s. Labels: 3 = left, 4 = right, 2 = rest."""
    cache = CACHE_DIR / f"lr_S{subject:03d}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return d["X"], d["y"], list(d["ch_names"])
    raw = load_raw(subject, LR_RUNS, band=WIDE_BAND)
    events, _ = mne.events_from_annotations(raw, event_id={"T0": REST, "T1": LEFT, "T2": RIGHT}, verbose="error")
    epochs = mne.Epochs(raw, events, {"rest": REST, "left": LEFT, "right": RIGHT}, 0.0, 4.0,
                        baseline=None, preload=True, verbose="error")
    X = (epochs.get_data(copy=False) * 1e6).astype(np.float32)
    y = epochs.events[:, 2].astype(np.int8)
    np.savez(cache, X=X, y=y, ch_names=np.array(epochs.ch_names))
    return X, y, epochs.ch_names


def load_subject_4dir(subject: int):
    """All six imagery runs of one subject: foot / both hands / rest / left / right."""
    Xa, ya, ch = load_subject_wide(subject)
    Xb, yb, _ = load_subject_lr(subject)
    return np.concatenate([Xa, Xb]), np.concatenate([ya, yb]), ch


def load_all(subjects=SUBJECTS, loader=None):
    """Return X, y, groups (subject id per trial), ch_names for many subjects."""
    Xs, ys, gs, ch_names = [], [], [], None
    for s in subjects:
        X, y, ch_names = (loader or load_subject)(s)
        Xs.append(X), ys.append(y), gs.append(np.full(len(y), s))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), ch_names


if __name__ == "__main__":
    for s in SUBJECTS:
        X, y, _ = load_subject(s)
        print(f"S{s:03d}: {X.shape[0]} trials ({int(y.sum())} hand / {int((1 - y).sum())} foot)", flush=True)
