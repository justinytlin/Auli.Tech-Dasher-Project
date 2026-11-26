"""BCI Competition IV 2a (BNCI2014_001): 9 subjects, 22 EEG channels, 250 Hz,
two sessions on different days, 72 trials per class per session.
Classes: left hand, right hand, feet, tongue.

Trials are resampled to 160 Hz, band-passed 4-40 Hz and cut to the 4 s imagery
period so the PhysioNet code (windows, EEGNet, tangent space) runs unchanged.
"""
import os
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MNE_DATASETS_BNCI_PATH", str(ROOT / "data"))
CACHE = ROOT / "data" / "cache"
SUBJECTS = list(range(1, 10))
SFREQ = 160.0
LEFT, RIGHT, FEET, TONGUE = 0, 1, 2, 3
CLASSES = {"left_hand": LEFT, "right_hand": RIGHT, "feet": FEET, "tongue": TONGUE}
NAMES = ["left", "right", "feet", "tongue"]
# In this (NEMAR/BIDS) distribution the annotations sit at cue onset, i.e. imagery
# is 0-4 s after the marker. Verified empirically: left/right decodability peaks at
# +0..+4 s and is at chance before 0. (MOABB's `interval=[2, 6]` is relative to trial start.)
CUE_SEC = 0.0


def load_subject(subject: int):
    """Return X (n, 22, 641) float32 in microvolts, y, session (0 = day 1, 1 = day 2), ch_names."""
    cache = CACHE / f"bci2a_S{subject}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return d["X"], d["y"], d["session"], list(d["ch_names"])
    from moabb.datasets import BNCI2014_001
    sessions = BNCI2014_001().get_data(subjects=[subject])[subject]
    Xs, ys, ss = [], [], []
    for si, sname in enumerate(sorted(sessions)):
        for rname in sorted(sessions[sname]):
            raw = sessions[sname][rname].copy().pick("eeg")
            raw.filter(4.0, 40.0, fir_design="firwin", verbose="error")
            events, eid = mne.events_from_annotations(raw, event_id=CLASSES, verbose="error")
            if len(events) == 0:
                continue
            ep = mne.Epochs(raw, events, eid, CUE_SEC, CUE_SEC + 4.0 + 1 / raw.info["sfreq"],
                            baseline=None, preload=True, verbose="error")
            ep.resample(SFREQ, verbose="error")
            X = ep.get_data(copy=False)[:, :, :641] * 1e6
            Xs.append(X.astype(np.float32)), ys.append(ep.events[:, 2]), ss.append(np.full(len(X), si))
            ch = ep.ch_names
    CACHE.mkdir(parents=True, exist_ok=True)
    X, y, s = np.concatenate(Xs), np.concatenate(ys).astype(np.int8), np.concatenate(ss).astype(np.int8)
    np.savez(cache, X=X, y=y, session=s, ch_names=np.array(ch))
    return X, y, s, ch


if __name__ == "__main__":
    import collections
    for s in SUBJECTS:
        X, y, ses, ch = load_subject(s)
        print(f"S{s}: {X.shape}, per class {dict(sorted(collections.Counter(y.tolist()).items()))}, "
              f"per session {dict(collections.Counter(ses.tolist()))}", flush=True)
    print(ch)
