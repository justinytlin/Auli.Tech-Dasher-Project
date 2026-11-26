"""Simulated online cursor control on a subject the model has never seen.

    .venv/bin/python demo_cursor.py              # first held-out subject, saves a PNG
    .venv/bin/python demo_cursor.py --subject 105 --live   # animated window

The recording is replayed as if it were streaming from a headset:
  * causal 4-40 Hz band-pass (no look-ahead)
  * run 1 (~2 min) is used only as *unlabelled* calibration to estimate the
    user's alignment matrix; runs 2-3 are the test stream
  * every 0.25 s the last 2 s of EEG is classified:
        P(hand) high -> cursor up,   P(hand) low -> cursor down
"""
import argparse
from pathlib import Path

import matplotlib
import mne
import numpy as np
import torch
from scipy.signal import butter, sosfilt

from mi import data, net

ROOT = Path(__file__).resolve().parent
HOP_SEC = 0.25
DEAD_ZONE = 0.10   # |P(hand) - 0.5| below this -> cursor does not move
SMOOTH = 0.6       # exponential smoothing of P(hand) across hops


def stream(subject, runs, bundle):
    """Causally filtered continuous data (ch, t) in microvolts + cue events."""
    raw = data.load_raw(subject, runs, band=None)
    if bundle["channels"]:
        raw.pick(bundle["channels"])
    sos = butter(4, bundle["band"], btype="band", fs=raw.info["sfreq"], output="sos")
    x = sosfilt(sos, raw.get_data() * 1e6, axis=-1)
    events, _ = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 0}, verbose="error")
    return x, events


def sliding_windows(x, sfreq, win_sec):
    n_win, n_hop = int(win_sec * sfreq), int(HOP_SEC * sfreq)
    ends = np.arange(n_win, x.shape[1] + 1, n_hop)
    W = np.stack([x[:, e - n_win:e] for e in ends]).astype(np.float32)
    return W, ends / sfreq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int)
    ap.add_argument("--live", action="store_true", help="show an animated cursor window")
    args = ap.parse_args()
    if not args.live:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bundle = torch.load(ROOT / "models" / "eegnet_hand_foot.pt", weights_only=False)
    clf = net.EEGNet(len(bundle["channels"]), bundle["n_classes"], int(bundle["sfreq"]))
    clf.load_state_dict(bundle["state_dict"])
    clf.eval()
    subject = args.subject or bundle["holdout_subjects"][0]
    if subject not in bundle["holdout_subjects"]:
        print(f"warning: subject {subject} was in the training set")
    sfreq, win = bundle["sfreq"], bundle["win_sec"]

    # Unlabelled calibration on the first run -> alignment matrix for this user.
    calib, _ = stream(subject, [data.IMAGERY_RUNS[0]], bundle)
    A = net.alignment_matrix(calib[None, :, int(2 * sfreq):])  # skip filter warm-up

    x, events = stream(subject, data.IMAGERY_RUNS[1:], bundle)
    W, t = sliding_windows(x, sfreq, win)
    p_raw = net.predict_proba(clf, np.einsum("cd,ndt->nct", A, W).astype(np.float32))[:, 1]
    p = np.empty_like(p_raw)
    acc = 0.5
    for i, v in enumerate(p_raw):
        acc = SMOOTH * acc + (1 - SMOOTH) * v
        p[i] = acc
    vel = np.where(np.abs(p - 0.5) > DEAD_ZONE, (p - 0.5) * 2, 0.0)

    # Score: windows lying entirely inside a cue period (cue lasts ~4 s).
    cue = np.full(len(t), -1)
    for samp, _, lab in events:
        t0 = samp / sfreq
        cue[(t - win >= t0 + 0.5 - 1e-9) & (t <= t0 + 4.1)] = lab
    m = cue >= 0
    win_acc = ((p[m] > 0.5) == cue[m]).mean()
    trial_hits = []
    for samp, _, lab in events:
        t0 = samp / sfreq
        k = (t > t0 + 0.5) & (t <= t0 + 4.1)
        if k.any():
            trial_hits.append((vel[k].sum() > 0) == bool(lab))  # did the cursor end up the right way?
    print(f"Subject {subject}: window accuracy {win_acc:.1%} on {m.sum()} windows; "
          f"cursor moved the cued direction in {np.mean(trial_hits):.1%} of {len(trial_hits)} trials")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    for samp, _, lab in events:
        t0 = samp / sfreq
        for a in (a1, a2):
            a.axvspan(t0, t0 + 4.1, color="tab:blue" if lab else "tab:orange", alpha=0.18, lw=0)
    a1.plot(t, p, "k", lw=1)
    a1.axhline(0.5, color="gray", lw=0.5)
    a1.set(ylabel="P(hand)", ylim=(0, 1),
           title=f"Held-out subject {subject} — blue = imagine hands (up), orange = imagine feet (down)  "
                 f"| window acc {win_acc:.0%}, trials correct {np.mean(trial_hits):.0%}")
    # Cursor resets to centre at every cue so each trial is readable on its own.
    y = np.zeros(len(t))
    onsets = events[:, 0] / sfreq
    for i in range(1, len(t)):
        y[i] = 0.0 if np.any((onsets > t[i - 1]) & (onsets <= t[i])) else y[i - 1] + vel[i] * HOP_SEC
    a2.plot(t, y, "k", lw=1)
    a2.axhline(0, color="gray", lw=0.5)
    a2.set(ylabel="cursor y (reset at each cue)", xlabel="time (s)")
    fig.tight_layout()
    out = ROOT / "results" / f"cursor_demo_S{subject:03d}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")

    if args.live:
        from matplotlib.animation import FuncAnimation
        f2, ax = plt.subplots(figsize=(4, 7))
        ax.set(xlim=(-1, 1), ylim=(-3, 3), xticks=[], title="")
        dot, = ax.plot([0], [0], "o", ms=22, color="k")

        def step(i):
            dot.set_data([0], [np.clip(y[i], -3, 3)])
            c = cue[i]
            ax.set_title({1: "cue: HAND  (up)", 0: "cue: FOOT  (down)"}.get(c, "rest"),
                         color={1: "tab:blue", 0: "tab:orange"}.get(c, "gray"))
            return dot,

        _anim = FuncAnimation(f2, step, frames=len(t), interval=HOP_SEC * 1000 / 4, repeat=False)
        plt.show()


if __name__ == "__main__":
    main()
