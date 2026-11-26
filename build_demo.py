"""Build the four-button cursor demo page (demo/index.html).

    .venv/bin/python build_demo.py

For each demo participant (BCI Competition IV 2a):
  * train a per-user EEGNet on their day-1 session (288 labelled trials)
  * decode every day-2 trial (never seen in training) with a 2 s window sliding
    every 0.25 s, exactly as an online system would
  * export, per day-2 trial: what was imagined, the decoder probabilities over
    time, a few EEG channels, and a per-electrode band-power map
The page replays these recorded trials; nothing in it is scripted or simulated EEG.

The page's "Dasher words" task drives dasher-js (https://github.com/jbrew/dasher-js, MIT,
cloned into vendor/dasher-js) with the four buttons; its sources are bundled into the page.

    .venv/bin/python build_demo.py --page-only   # rebuild the page without retraining
"""
import base64
import json
import re
import sys
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from mi import data2a as D
from mi import net

ROOT = Path(__file__).resolve().parent
SF = int(D.SFREQ)
WIN, HOP = 2.0, 0.25
SUBJECTS = {3: "Participant A (strong)", 9: "Participant B (typical)", 6: "Participant C (weak)"}
SHOW = ["FCz", "C5", "C3", "Cz", "C4", "C6", "CPz", "Pz"]  # traces drawn on the page
TRACE_HZ = 80
TRACE_CLIP_UV = 30.0


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a.astype(dtype)).tobytes()).decode()


def electrode_xy(ch_names):
    """Top-down 2D positions (nose up), unit circle ~ head outline."""
    pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    out = []
    for c in ch_names:
        x, y, z = pos[c]
        r = np.linalg.norm([x, y, z])
        theta = np.arccos(z / r) / (np.pi / 2)  # 0 at vertex, 1 at ear level
        phi = np.arctan2(y, x)
        out.append([round(float(theta * np.cos(phi)), 3), round(float(theta * np.sin(phi)), 3)])
    return out


def log_power(X):
    """Per-trial, per-channel log variance of 8-30 Hz activity during 0.5-4 s."""
    sos = butter(4, (8, 30), "band", fs=SF, output="sos")
    Xb = sosfiltfilt(sos, X.astype(np.float64), axis=-1)[:, :, int(0.5 * SF):]
    return np.log(Xb.var(axis=-1))


def build_subject(s):
    X, y, ses, ch = D.load_subject(s)
    d1, d2 = ses == 0, ses == 1
    # Unlabelled per-session alignment (an online system would estimate it from the
    # first minutes of the session; here the whole session is used).
    A1, A2 = net.alignment_matrix(X[d1]), net.alignment_matrix(X[d2])
    X1 = np.einsum("cd,ndt->nct", A1, X[d1]).astype(np.float32)
    X2 = np.einsum("cd,ndt->nct", A2, X[d2]).astype(np.float32)
    model = net.train_eegnet(X1, y[d1].astype(int), 4, int(WIN * SF), SF, epochs=150, batch=32)

    n_win, n_hop = int(WIN * SF), int(HOP * SF)
    ends = np.arange(n_win, X2.shape[2] + 1, n_hop)
    P = np.stack([net.predict_proba(model, X2[:, :, e - n_win:e]) for e in ends], axis=1)  # (trials, T, 4)
    y2 = y[d2].astype(int)
    acc = float((P.mean(1).argmax(1) == y2).mean())
    conf = [[float(np.mean(P.mean(1).argmax(1)[y2 == a] == b)) for b in range(4)] for a in range(4)]
    print(f"S{s}: day-2 accuracy per trial {acc:.3f} (chance 0.25); confusion rows",
          [[round(v, 2) for v in r] for r in conf], flush=True)

    # Band-power maps: each trial relative to the day-2 average; class templates from day 1.
    lp1, lp2 = log_power(X[d1]), log_power(X[d2])
    maps2 = lp2 - lp2.mean(0)
    templates = np.stack([lp1[y[d1] == c].mean(0) - lp1.mean(0) for c in range(4)])
    map_scale = float(np.percentile(np.abs(maps2), 98))

    idx = [ch.index(c) for c in SHOW]
    traces = X[d2][:, idx, ::SF // TRACE_HZ][:, :, :int(4 * TRACE_HZ)]
    traces = np.clip(traces / TRACE_CLIP_UV, -1, 1) * 127

    return {
        "name": SUBJECTS[s], "accuracy": acc, "n_trials": int(len(y2)),
        "labels": y2.tolist(),
        "probs": b64(np.round(P * 255), np.uint8), "n_steps": int(P.shape[1]),
        "traces": b64(np.round(traces), np.int8), "trace_len": int(traces.shape[2]),
        "maps": b64(np.clip(maps2 / map_scale, -1, 1) * 127, np.int8),
        "templates": (templates / np.abs(templates).max()).round(3).tolist(),
    }


DASHER_SRC = ["core/DasherModel.js", "core/DasherView.js", "core/DasherRenderer.js",
              "models/localNgrams.js", "models/NgramLanguageModel.js"]
DASHER_API = ["DasherModel", "DasherView", "render", "NgramLanguageModel", "buildNgramIndex",
              "NORMALIZATION", "ORIGIN_X", "ORIGIN_Y", "MAX_Y"]


def dasher_bundle():
    """dasher-js ES modules as one plain script exposing the global DJS, plus our button controller."""
    lib = ROOT / "vendor" / "dasher-js"
    parts = []
    for f in DASHER_SRC:
        js = (lib / "src" / f).read_text()
        js = re.sub(r"^import\s[\s\S]*?from\s*[\"'][^\"']+[\"'];?\s*$", "", js, flags=re.M)
        js = re.sub(r"^export default \w+;\s*$", "", js, flags=re.M)
        parts.append(re.sub(r"^export\s+", "", js, flags=re.M))
    notice = "/* dasher-js (c) 2026 Jamie Brew, MIT License: https://github.com/jbrew/dasher-js\n" + \
        (lib / "LICENSE").read_text() + "*/\n"
    return (notice + "const DJS = (() => {\n" + "\n".join(parts) + "\nreturn {" + ", ".join(DASHER_API) + "};\n})();\n"
            + (ROOT / "demo" / "dasher_task.js").read_text())


def write_page(payload_json):
    template = (ROOT / "demo" / "template.html").read_text()
    out = ROOT / "demo" / "index.html"
    out.write_text(template.replace("/*__DASHER__*/", dasher_bundle()).replace("/*__DATA__*/null", payload_json))
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main():
    cache = ROOT / "data" / "cache" / "demo_payload.json"
    if "--page-only" in sys.argv:
        return write_page(cache.read_text())
    ch = D.load_subject(1)[3]
    payload = {
        "classes": [{"key": "left", "imagery": "Left hand", "arrow": "←", "dx": -1, "dy": 0},
                    {"key": "right", "imagery": "Right hand", "arrow": "→", "dx": 1, "dy": 0},
                    {"key": "feet", "imagery": "Both feet", "arrow": "↓", "dx": 0, "dy": 1},
                    {"key": "tongue", "imagery": "Tongue", "arrow": "↑", "dx": 0, "dy": -1}],
        "channels": ch, "xy": electrode_xy(ch), "trace_channels": SHOW, "trace_hz": TRACE_HZ,
        "trace_clip_uv": TRACE_CLIP_UV, "win_sec": WIN, "hop_sec": HOP, "trial_sec": 4.0,
        "subjects": [build_subject(s) for s in SUBJECTS],
    }
    cache.write_text(json.dumps(payload, separators=(",", ":")))
    write_page(cache.read_text())


if __name__ == "__main__":
    main()
