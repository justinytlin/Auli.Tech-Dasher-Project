"""Train the best configuration found by experiments.py and test it once on the
10 held-out subjects.

    .venv/bin/python train_final.py

EEGNet, 21 motor-area channels, 4-40 Hz, 2 s windows, hand vs foot, with
per-subject Euclidean alignment. Saves models/eegnet_hand_foot.pt.
"""
import json
from pathlib import Path

import numpy as np
import torch

import experiments as E
from mi import data, net

ROOT = Path(__file__).resolve().parent
CHAN, WIN = "motor21", 2.0


def main():
    ch = data.load_subject_wide(1)[2]
    channels = E.CHANNELS[CHAN]
    picks = [ch.index(c) for c in channels]

    X, y, g = E.load_aligned(E.DEV, picks)
    keep = y < 2
    model = net.train_eegnet(X[keep], y[keep], 2, int(WIN * E.SF), E.SF, epochs=40)

    Xh, yh, gh = E.load_aligned(E.HOLDOUT, picks)
    keep = yh < 2
    W, yw, gw, trial = E.test_windows(Xh[keep], yh[keep], gh[keep], WIN)
    res = E.score(yw, net.predict_proba(model, W), gw, trial)
    print(f"HELD-OUT ({len(E.HOLDOUT)} subjects): window {res['window']:.3f} ± {res['window_std']:.3f}, "
          f"trial {res['trial']:.3f}")
    print("per-subject trial accuracy:", {k: round(v, 2) for k, v in res["per_subject_trial"].items()})

    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "channels": channels, "band": data.WIDE_BAND,
                "sfreq": data.SFREQ, "win_sec": WIN, "n_classes": 2,
                "labels": {1: "hand/up", 0: "foot/down"}, "holdout_subjects": E.HOLDOUT},
               ROOT / "models" / "eegnet_hand_foot.pt")
    (ROOT / "results" / "final_holdout.json").write_text(json.dumps(res, indent=1))
    print("Saved models/eegnet_hand_foot.pt and results/final_holdout.json")


if __name__ == "__main__":
    main()
