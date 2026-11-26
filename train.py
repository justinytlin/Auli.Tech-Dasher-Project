"""Train and evaluate hand-vs-foot motor imagery classifiers on PhysioNet EEGBCI.

    .venv/bin/python train.py

Reports
  1. cross-subject accuracy  (5-fold over subjects: the "new user, no labelled
     calibration" case, which is what matters before we have our own data)
  2. within-subject accuracy (5-fold over each subject's own 45 trials)
  3. accuracy of the final saved model on 10 subjects it never saw
and writes  models/hand_foot.joblib  +  results/metrics.json.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from mi import data, model

ROOT = Path(__file__).resolve().parent
N_HOLDOUT = 10 if len(sys.argv) == 1 else 2
FINAL = ("motor11", "ts_lr_recentered")  # config saved for the cursor demo


def summarize(acc_by_subject):
    a = np.array(list(acc_by_subject.values()))
    return {"mean": float(a.mean()), "std": float(a.std()), "median": float(np.median(a)),
            "frac_above_70": float((a >= 0.70).mean()), "n_subjects": len(a)}


def per_subject_acc(y, pred, groups):
    return {int(g): float((pred[groups == g] == y[groups == g]).mean()) for g in np.unique(groups)}


def main():
    subjects = data.SUBJECTS[:int(sys.argv[1])] if len(sys.argv) > 1 else data.SUBJECTS  # N for a quick test
    dev, holdout = subjects[:-N_HOLDOUT], subjects[-N_HOLDOUT:]
    print(f"Loading {len(subjects)} subjects ({len(dev)} dev / {len(holdout)} held out)...", flush=True)
    X, y_trial, g_trial, ch_names = data.load_all(subjects)
    W, trial = model.cut_windows(X, data.SFREQ)
    y, g = y_trial[trial].astype(int), g_trial[trial]
    del X
    print(f"{len(y_trial)} trials -> {len(y)} windows of {model.WIN_SEC:.0f}s, "
          f"{y.mean():.1%} hand", flush=True)
    is_dev = np.isin(g, dev)
    metrics = {"cross_subject": {}, "within_subject": {}, "holdout": {}}

    for cs_name, chans in data.CHANNEL_SETS.items():
        picks = slice(None) if chans is None else [ch_names.index(c) for c in chans]
        n_ch = len(ch_names) if chans is None else len(chans)
        C = model.covariances(W[:, picks])
        C_rc = model.recenter_by_group(C, g)
        variants = {
            "csp_lda": (C, lambda: model.make_csp_lda(n_ch)),
            "ts_lr": (C, model.make_ts_lr),
            "ts_lr_recentered": (C_rc, model.make_ts_lr),
        }

        # 1. cross-subject CV on dev subjects
        for name, (feats, make) in variants.items():
            pred = np.zeros(is_dev.sum(), int)
            Cd, yd, gd = feats[is_dev], y[is_dev], g[is_dev]
            for tr, te in GroupKFold(5).split(Cd, yd, gd):
                pred[te] = make().fit(Cd[tr], yd[tr]).predict(Cd[te])
            s = summarize(per_subject_acc(yd, pred, gd))
            metrics["cross_subject"][f"{cs_name}/{name}"] = s
            print(f"cross-subject  {cs_name:8s} {name:17s} {s['mean']:.3f} ± {s['std']:.3f}", flush=True)

        # 2. within-subject CV (windows of one trial never straddle train/test)
        for name in ("csp_lda", "ts_lr"):
            make = variants[name][1]
            accs = {}
            for s_id in subjects:
                m = g == s_id
                Cs, ys, ts = C[m], y[m], trial[m]
                pred = np.zeros(len(ys), int)
                for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Cs, ys, ts):
                    pred[te] = make().fit(Cs[tr], ys[tr]).predict(Cs[te])
                accs[s_id] = float((pred == ys).mean())
            s = summarize(accs)
            metrics["within_subject"][f"{cs_name}/{name}"] = s
            print(f"within-subject {cs_name:8s} {name:17s} {s['mean']:.3f} ± {s['std']:.3f}", flush=True)

        # 3. final model: fit on dev subjects, test once on held-out subjects
        if cs_name == FINAL[0]:
            feats, make = variants[FINAL[1]]
            clf = make().fit(feats[is_dev], y[is_dev])
            pred = clf.predict(feats[~is_dev])
            accs = per_subject_acc(y[~is_dev], pred, g[~is_dev])
            metrics["holdout"] = {"config": "/".join(FINAL), "per_subject": accs, **summarize(accs)}
            print(f"HELD-OUT       {cs_name:8s} {FINAL[1]:17s} "
                  f"{metrics['holdout']['mean']:.3f} ± {metrics['holdout']['std']:.3f}", flush=True)
            (ROOT / "models").mkdir(exist_ok=True)
            joblib.dump({"clf": clf, "channels": chans, "band": data.BAND, "sfreq": data.SFREQ,
                         "win_sec": model.WIN_SEC, "labels": {1: "hand/up", 0: "foot/down"},
                         "holdout_subjects": holdout},
                        ROOT / "models" / "hand_foot.joblib")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved models/hand_foot.joblib and results/metrics.json")


if __name__ == "__main__":
    main()
