"""How much labelled data is needed? Learning curves on English (3 shared classes).

Two curves, both with speaker-independent test folds:
  * clips per class in training (speakers drawn freely), and
  * number of training speakers (all their clips).

The curves are used to estimate how many Azerbaijani clips and speakers the
team should annotate. Fixed hyperparameters (logistic regression, C=0.1, on
MFCC + prosody), so nothing is tuned on test data.

    python src/learning_curve.py
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.base import clone

from datasets import SHARED_LABELS, load_english, speaker_folds
from evaluation import classification_metrics
from models import classical_model
from run_experiments import EXPERIMENTS, SEED, Corpus

CLIPS_PER_CLASS = [5, 10, 20, 40, 80, 160]
SPEAKERS = [2, 4, 8, 12, 16, 20]
REPEATS = 10


def main() -> None:
    en = Corpus("en", load_english())
    idx = en.subset(SHARED_LABELS)
    x, y, spk = en.features("mfcc_prosody")[idx], en.y[idx], en.speakers[idx]
    folds = speaker_folds(en.frame.iloc[idx], 6)
    base, _ = classical_model("logreg", SEED)
    base.set_params(clf__C=0.1)
    rng = np.random.default_rng(SEED)
    start = time.time()

    clips_curve = {n: [] for n in CLIPS_PER_CLASS}
    speaker_curve = {n: [] for n in SPEAKERS}
    for k in np.unique(folds):
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        for n in CLIPS_PER_CLASS:
            for _ in range(REPEATS):
                chosen = np.concatenate([
                    rng.choice(tr[y[tr] == label], size=min(n, (y[tr] == label).sum()), replace=False)
                    for label in SHARED_LABELS
                ])
                model = clone(base).fit(x[chosen], y[chosen])
                clips_curve[n].append(classification_metrics(y[te], model.predict(x[te]), SHARED_LABELS)["macro_f1"])
        train_speakers = np.unique(spk[tr])
        for n in SPEAKERS:
            for _ in range(REPEATS):
                chosen_spk = rng.choice(train_speakers, size=n, replace=False)
                chosen = tr[np.isin(spk[tr], chosen_spk)]
                model = clone(base).fit(x[chosen], y[chosen])
                speaker_curve[n].append(classification_metrics(y[te], model.predict(x[te]), SHARED_LABELS)["macro_f1"])

    def summary(curve):
        return {str(n): {"mean": float(np.mean(v)), "std": float(np.std(v)), "runs": len(v)} for n, v in curve.items()}

    payload = {
        "protocol": "English 3-class (neutral, happy, angry); 6 speaker-independent folds; "
                    f"{REPEATS} random draws per point; logistic regression C=0.1 on MFCC+prosody.",
        "clips_per_class": summary(clips_curve),
        "training_speakers": summary(speaker_curve),
        "clips_per_speaker_in_english_3class": float(len(idx) / en.frame.iloc[idx].speaker_id.nunique()),
        "seconds": round(time.time() - start, 1),
    }
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    (EXPERIMENTS / "learning_curve.json").write_text(json.dumps(payload, indent=2))
    for name in ["clips_per_class", "training_speakers"]:
        print(name, {k: round(v["mean"], 3) for k, v in payload[name].items()})


if __name__ == "__main__":
    main()
