# Motor imagery cursor control (proof of concept)

Imagine moving **hands → cursor up**, imagine moving **feet → cursor down**.
Trained on public data until we record our own.

## Dataset

PhysioNet EEG Motor Movement/Imagery (Schalk et al. 2004): 109 subjects, 64 channels, 160 Hz.
Also on OpenNeuro as `ds004362`. We use the imagery runs 6, 10, 14 (both fists vs both feet,
~45 trials per subject) and drop subjects 88, 89, 92, 100, 104 (known recording problems),
leaving 104 subjects / 4,657 trials.

## Run

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m mi.data        # download + cache (~1.5 GB, resumable)
.venv/bin/python train.py          # baseline covariance models (models/hand_foot.joblib)
.venv/bin/python experiments.py cov   # improvement experiments: covariance variants
.venv/bin/python experiments.py net3  # improvement experiments: EEGNet variants
.venv/bin/python experiments_4dir.py  # left/right and four-direction tests (downloads runs 4, 8, 12)
.venv/bin/python experiments_2a.py    # tongue as the fourth class (BCI Competition IV 2a)
.venv/bin/python train_final.py    # train + hold-out test the chosen EEGNet (models/eegnet_hand_foot.pt)
.venv/bin/python demo_cursor.py    # simulated online cursor on a held-out subject (add --live to animate)
```

## Method

8–30 Hz band-pass → 2 s windows → OAS covariance → classifier. Three classifiers
(CSP+LDA, tangent space + logistic regression, and the same after per-subject
"recentering", an unlabelled whitening by the subject's mean covariance) on three
channel layouts (all 64; 11 over motor cortex; C3/Cz/C4 only).

## Results (2 s windows, chance = 50%)

Mean accuracy across subjects, from `results/train.log`:

| Channels | Classifier | New user (cross-subject CV, 94 subj.) | Own data (within-subject CV) |
|---|---|---|---|
| all 64 | CSP + LDA | 61.5% | 66.5% |
| all 64 | tangent space + LR | 59.0% | 67.4% |
| all 64 | tangent space + LR, recentered | 63.1% | – |
| motor 11 | CSP + LDA | 60.0% | 66.3% |
| motor 11 | tangent space + LR | 61.5% | 65.9% |
| motor 11 | **tangent space + LR, recentered** | **66.1%** | – |
| C3/Cz/C4 | CSP + LDA | 56.6% | 61.9% |
| C3/Cz/C4 | tangent space + LR | 58.6% | 61.5% |
| C3/Cz/C4 | tangent space + LR, recentered | 60.8% | – |

Saved model (motor 11, recentered) on the 10 held-out subjects: **62.3%** (range 46–70%).
Simulated online cursor on those same subjects (causal filter, first run as unlabelled
calibration): 58.9% of windows correct, cursor ended in the cued direction in 58.0% of trials.

Subject spread is large (std ≈ 13–15 points): about 40% of subjects are above 70%, many are near chance.

## Improvement round (`experiments.py`, `results/experiments.json`)

All cross-subject on the 94 dev subjects, same folds. "Trial" = average the windows of one 4 s trial.

| Change | Window acc. | Trial acc. |
|---|---|---|
| Baseline: motor 11, 8–30 Hz, tangent space + LR, 2 s | 66.5% | 67.9% |
| + 3 s windows | 68.1% | 68.3% |
| + 3-band filter bank, 3 s | 68.5% | 69.1% |
| 21 motor channels, 8–30 Hz, 3 s | 69.1% | 69.2% |
| All 64 channels, 8–30 Hz, 3 s | 63.9% | 64.2% |
| **EEGNet, 21 motor channels, 4–40 Hz, 2 s** | **68.4%** | **70.4%** |
| EEGNet, 21 motor channels, 3 s | 69.7% | 70.2% |
| EEGNet, 11 motor channels, 3 s | 68.2% | 68.8% |
| EEGNet, all 64 channels, 3 s | 68.3% | 68.6% |
| EEGNet 21 ch, 2 s, fine-tuned on user's first third of trials* | 69.5% | 71.3% |

\* scored on the last two thirds of each subject's trials; the same net without fine-tuning gets 67.9% / 70.2% there.

Longer training (100 epochs) and a wider net made no difference. Everything lands at 68–71%:
the classifier is not the bottleneck. Per-subject trial accuracy for the EEGNet is bimodal —
median 70%, a third of subjects ≥ 80%, a quarter below 60%.

**Rest class (up / down / stay):** balanced accuracy 51% (21 ch) to 54% (64 ch) against 33% chance;
rest is recognised only 44–54% of the time. Not good enough to use as a "stay" state, so the
saved model stays two-class.

**Final model** (`train_final.py`: EEGNet, 21 motor channels, 2 s) on the 10 held-out subjects:
63.1% per window, 64.6% per trial (baseline: 62.3% per window). Simulated online cursor on the
same subjects: 62.4% of windows correct (baseline 58.9%), cursor ended in the cued direction in
59.3% of trials (baseline 58.0%). With only 10 subjects these gains are within noise.

Note: on Apple-silicon GPUs (MPS) the standard EEGNet depthwise spatial `Conv2d` did not train with
64 channels; `mi/net.py` implements that layer as an einsum instead. Earlier `eegnet/…` entries in
`experiments.json` without `/v2` in the name predate the fix.

## Adding left / right (`experiments_4dir.py`, `results/exp_4dir.log`)

Uses the dataset's left-fist vs right-fist imagery runs (4, 8, 12) alongside the hands/feet runs.
Cross-subject, 94 dev subjects, same folds, 21 motor channels, 3 s windows, accuracy per trial.

| Classes | Chance | Tangent space + LR | EEGNet |
|---|---|---|---|
| left vs right hand | 50% | 66.2% | 67.9% |
| both hands vs feet (reference) | 50% | 69.0% | 69.1% |
| left / right / feet | 33% | 52.6% | 54.8% |
| left / right / both hands / feet | 25% | 42.6% | 44.2% |

- Left vs right decodes about as well as hands vs feet. All 64 channels gave the same 67.9%.
- In the four-class model "both hands" is the weakest class (39% recall) and is mostly mistaken
  for left or right; feet is the strongest (49%).
- The same people do well on both axes (per-subject correlation 0.65): 37% of subjects are ≥ 70%
  on both left/right and hands/feet, 16% are ≥ 80% on both.
- Four-class per-subject spread: median 42%, top quartile ≥ 57%, top decile ≥ 65%.
- Not tested: tongue as the "up" class (not in this dataset), and anything on held-out subjects —
  no four-direction model has been saved.

## Tongue as "up" (`experiments_2a.py`, `results/exp_2a.log`)

BCI Competition IV 2a: 9 subjects, 22 channels, two recording days, 144 trials per class per subject.
Classes left hand / right hand / feet / tongue. 3 s windows, accuracy per trial, chance 25% for four classes.
A different dataset from PhysioNet, so compare across the two with care.

New user, no labelled data (leave-one-subject-out):

| Classes | Chance | Tangent space + LR | EEGNet |
|---|---|---|---|
| left / right / feet / tongue | 25% | 50.8% | 50.8% |
| left vs right | 50% | 68.8% | 72.6% |
| tongue vs feet | 50% | 64.6% | 65.5% |
| left / right / feet | 33% | 58.1% | 57.9% |

Tongue is recognised 52–53% of the time and is confused mainly with feet (23–25%), rarely with
either hand (7–14%). On PhysioNet, "both hands" was recognised 39% and confused with the single hands.

Per-user four-class model, trained on day 1 and tested on day 2:

| Day-1 trials used | Tangent space + LR | EEGNet, user only | EEGNet, pre-trained + fine-tuned |
|---|---|---|---|
| 0 (other users only) | – | – | 51.0% |
| 48 (one 6-min run) | 57.6% | 54.1% | 55.5% |
| 144 | 64.8% | 63.7% | 61.5% |
| 288 (full day) | 67.6% | **70.6%** | 65.8% |

Per subject with 288 trials (EEGNet, user only): 47% to 88%; five of nine are at 78% or above.
Note: the markers in the NEMAR copy of 2a are at cue onset (imagery = 0–4 s after), not 2 s before it.

## Four-button cursor demo (`build_demo.py` → `demo/index.html`)

A single self-contained web page (open `demo/index.html` in any browser; no server or headset needed).
It replays real second-day 2a trials through per-user EEGNet decoders trained on the first day:
left hand = ←, right hand = →, feet = ↓, tongue = ↑. Each 4 s trial is scored with a 2 s window
every 0.25 s, the scores are averaged, and the top class presses its button if it clears a
confidence line. Auto mode steers a cursor to targets by drawing an unused recorded trial of the
needed movement; manual mode lets the viewer choose the imagined movement with the arrow keys.

Decoders in the demo (accuracy per trial on the unseen day, chance 25%): participant A 85% (subject 3),
B 76% (subject 9), C 50% (subject 6). `demo/template.html` is the page source; `build_demo.py`
retrains the decoders and injects the data.

### Dasher words task (dasher-js)

The page's **Task** switch swaps the cursor grid for [dasher-js](https://github.com/jbrew/dasher-js)
(MIT, Jamie Brew) in word mode, driven by the same four decoded buttons:
tongue ↑ / feet ↓ move a highlight through the predicted next words, right hand → zooms into the
highlighted word (writes it), left hand ← zooms back out (removes the last word).
`demo/dasher_task.js` is the controller; `build_demo.py` bundles it with the dasher-js sources into the page.

```bash
git clone https://github.com/jbrew/dasher-js vendor/dasher-js   # once
.venv/bin/python build_demo.py --page-only                      # rebuild the page without retraining
```

- Uses dasher-js's own model, view, renderer and word n-gram model. Added here: the button mode
  (Dasher is normally steered with a pointer), a cut to the 9 most likely words per step with the
  most likely in the middle, and box sizes limited to 6–40% so every word stays readable.
- The word model is trained on 43 short example phrases in `demo/dasher_task.js`; only those words can be written.
  With no decoder errors a word costs 1.9 presses on average (including the end-of-phrase press).
- Simulated hour of auto mode (600 decisions at 6 s each, confidence line 40%, recorded trials reused
  once each class runs out): participant A 3.6 correct words/min (88% of presses correct),
  B 1.7 words/min (68%), C 0 words/min (48%; errors undo words as fast as they are written).

## Limitations

- Above chance but not usable as a cursor yet.
- No usable rest class (see above): the model always leans hand or foot.
- The within-subject numbers come from only ~36 training trials per person.
- The recentered cross-subject numbers use each test subject's whole (unlabelled) recording
  for whitening; the online demo, which only uses the first run, is the stricter figure.
