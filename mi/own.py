"""Our own recordings (record_mi.py, Unicorn Hybrid Black) in the training format.

    .venv/bin/python -m mi.own data/own/S001/mi_<timestamp>.h5

load_recording() mirrors data.load_subject(): same 8-30 Hz band, same 160 Hz
rate, same 0.5-4.0 s window after the cue, same labels (1 = hand, 0 = foot),
microvolts. Only the channels differ: the Unicorn has 8 fixed electrodes.
"""
import sys
from pathlib import Path

import mne
import numpy as np

from . import data

OWN_DIR = data.DATA_DIR / "own"
SFREQ_RAW = 250  # Unicorn Hybrid Black, fixed
# Unicorn Hybrid Black electrode positions, in device channel order
EEG_CHANNELS = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
# Marker codes written at cue onset -> training label (data.py: 1 hand, 0 foot)
CODES = {"hand": 1, "foot": 2}
CODE_TO_LABEL = {1: 1, 2: 0}


def load_raw(path, bandpass=True) -> mne.io.RawArray:
    """One recording as an MNE Raw in volts, cues as annotations 'hand'/'foot'."""
    import gpype as gp

    reader = gp.HDF5Reader(file_name=str(path), mode="batch")
    with gp.Pipeline() as p:
        p.connect(reader, gp.Collector())
        result = p.run()
    result = next(iter(result.values())) if isinstance(result, dict) else result

    labels = list(result.labels)
    eeg = [labels.index(c) for c in EEG_CHANNELS]
    scale = np.array([result.channels[i].si_scale for i in eeg], dtype=float)
    info = mne.create_info(EEG_CHANNELS, result.rate, "eeg")
    raw = mne.io.RawArray(result.data[:, eeg].T * scale[:, None], info, verbose="error")
    raw.set_montage("standard_1005", verbose="error")

    # Cue onsets: where the marker channel steps from 0 to a code
    m = result.data[:, labels.index("marker")]
    onsets = np.flatnonzero((m != 0) & (np.r_[0, m[:-1]] != m))
    names = {v: k for k, v in CODES.items()}
    raw.set_annotations(mne.Annotations(onsets / result.rate, 0.0,
                                        [names[int(m[i])] for i in onsets]))
    if bandpass:
        raw.filter(*data.BAND, fir_design="firwin", verbose="error")
    return raw


def load_recording(path):
    """Return (X, y, ch_names): X is (n_trials, 8, n_times) float32 microvolts."""
    raw = load_raw(path)
    raw.resample(data.SFREQ, verbose="error")  # annotations are in seconds, so they follow
    events, _ = mne.events_from_annotations(raw, event_id={"hand": 1, "foot": 0},
                                            verbose="error")
    epochs = mne.Epochs(raw, events, {"hand": 1, "foot": 0}, data.TMIN, data.TMAX,
                        baseline=None, preload=True, verbose="error")
    X = (epochs.get_data(copy=False) * 1e6).astype(np.float32)
    return X, epochs.events[:, 2].astype(np.int8), epochs.ch_names


if __name__ == "__main__":
    for f in sys.argv[1:]:
        X, y, ch = load_recording(Path(f))
        print(f"{f}\n  {X.shape[0]} trials ({int(y.sum())} hand / {int((1 - y).sum())} foot), "
              f"{X.shape[1]} channels {ch}, {X.shape[2]} samples at {data.SFREQ:g} Hz, "
              f"rms {X.std():.1f} uV")
