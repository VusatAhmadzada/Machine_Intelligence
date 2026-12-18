"""Supporting statistics quoted in the report and slides, plus leakage checks.

Run after run_experiments.py:  python supporting_stats.py
Writes results/experiments/supporting_stats.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from datasets import ENGLISH4_LABELS, load_azerbaijani, load_english, speaker_folds
from run_experiments import EXPERIMENTS, RESULTS, Corpus

PROSODY_INDEX = {"pitch_semitones": 0, "log_energy": 6, "centroid_khz": 11}
PILOT_COMMIT = "1b56327"  # first full run: 3 classes, leave-one-speaker-out within Qaynana


def load(name: str) -> dict:
    return json.loads((EXPERIMENTS / f"{name}.json").read_text())


def class_mean_ranges(corpus: Corpus, mask: np.ndarray) -> dict:
    """Range of the per-emotion means of selected prosodic features."""
    x = corpus.features("prosody")
    labels = corpus.frame["label"].to_numpy()
    out = {}
    for name, col in PROSODY_INDEX.items():
        means = [float(x[mask & (labels == lab), col].mean()) for lab in ENGLISH4_LABELS]
        out[name] = {"by_label": dict(zip(ENGLISH4_LABELS, np.round(means, 3))),
                     "min": round(min(means), 3), "max": round(max(means), 3),
                     "span": round(max(means) - min(means), 3)}
    return out


def chance_macro_f1(labels: np.ndarray, classes: list[str]) -> float:
    """Expected macro-F1 of guessing each class with probability 1/K."""
    q = 1 / len(classes)
    p = np.array([np.mean(labels == c) for c in classes])
    return float(np.mean(2 * p * q / (p + q)))


def predicted_share(run: dict, label: str) -> float:
    cm = np.array(run["confusion_matrix"])
    return float(cm[:, run["labels"].index(label)].sum() / cm.sum())


def row_share(run: dict, true: str, pred: str) -> float:
    cm = np.array(run["confusion_matrix"])
    i, j = run["labels"].index(true), run["labels"].index(pred)
    return float(cm[i, j] / cm[i].sum())


def leakage_checks(en_frame: pd.DataFrame, az_frame: pd.DataFrame) -> dict:
    sub = en_frame[en_frame["label"].isin(ENGLISH4_LABELS)]
    folds = speaker_folds(sub, 6)
    speakers_per_fold = sub.assign(fold=folds).groupby("speaker_id")["fold"].nunique()
    ada = az_frame[az_frame["speaker_id"].str.startswith("film_")]
    own = az_frame[~az_frame.index.isin(ada.index)]
    return {
        "english_speaker_in_one_fold_only": bool((speakers_per_fold == 1).all()),
        "english_folds": int(len(np.unique(folds))),
        "azerbaijani_film_groups": int(az_frame["group_id"].nunique()),
        "azerbaijani_film_in_one_group_only": bool(az_frame.groupby("source_title")["group_id"].nunique().eq(1).all()),
        "films_shared_by_ada_and_own_annotations": sorted(set(ada["source_title"]) & set(own["source_title"])),
        "speakers_shared_between_languages": sorted(set(en_frame["speaker_id"]) & set(az_frame["speaker_id"])),
        "duplicate_clip_ids": int(pd.concat([en_frame["clip_id"], az_frame["clip_id"]]).duplicated().sum()),
    }


def pilot_result() -> dict | None:
    try:
        text = subprocess.run(["git", "show", f"{PILOT_COMMIT}:results/experiments/within_azerbaijani.json"],
                              capture_output=True, text=True, check=True, cwd=RESULTS.parent).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    run = json.loads(text)["runs"]["logreg|prosody"]
    return {"commit": PILOT_COMMIT, "task": "3 classes, leave-one-speaker-out within Qaynana",
            "clips": run["n"], "macro_f1": round(run["macro_f1"], 3),
            "macro_f1_ci95": [round(v, 2) for v in run["macro_f1_ci95"]]}


def length_match() -> dict | None:
    """ADA clip length vs annotated time range (needs the private per-clip checks)."""
    path = RESULTS / "tables/ada_clip_checks.csv"
    if not path.exists():
        return None
    checks = pd.read_csv(path).dropna(subset=["decoded_seconds"])
    diff = (checks["decoded_seconds"] - checks["annotated_seconds"]).abs()
    a = checks["annotated_seconds"].to_numpy()
    random_pairing = np.mean(np.abs(a[:, None] - a[None, :]) < 0.01)
    return {"clips": int(len(checks)), "max_abs_diff_s": round(float(diff.max()), 4),
            "share_within_10ms_if_randomly_paired": round(float(random_pairing), 4)}


def main() -> None:
    en_frame, az_frame = load_english(), load_azerbaijani()
    en, az = Corpus("en", en_frame), Corpus("az", az_frame)
    ada = az.frame["speaker_id"].str.startswith("film_").to_numpy()
    en4 = en.frame["label"].isin(ENGLISH4_LABELS).to_numpy()

    within_az, cross = load("within_azerbaijani"), load("cross_language")
    rf = within_az["4class"]["runs"]["random_forest|mfcc"]
    clips = az.frame.groupby(["group_id", "label"]).size().unstack(fill_value=0).reindex(columns=ENGLISH4_LABELS,
                                                                                        fill_value=0)
    stats = {
        "class_mean_ranges": {"ravdess": class_mean_ranges(en, en4), "ada_films": class_mean_ranges(az, ada)},
        "chance_macro_f1": {"english_4class": round(chance_macro_f1(en.frame.label[en4].to_numpy(), ENGLISH4_LABELS), 3),
                            "azerbaijani_4class": round(chance_macro_f1(az.frame.label.to_numpy(), ENGLISH4_LABELS), 3)},
        "en_to_az_predicted_sad_share": {
            m: round(predicted_share(cross["4class"]["runs"][f"en_to_az|{m}|mfcc_prosody|none"], "sad"), 3)
            for m in ["logreg", "svm"]},
        "az_rf_mfcc_confusions": {
            "happy_as_angry": round(row_share(rf, "happy", "angry"), 3),
            "angry_as_happy": round(row_share(rf, "angry", "happy"), 3),
            "sad_as_neutral": round(row_share(rf, "sad", "neutral"), 3)},
        "clips_per_film": {"min": int(clips.sum(axis=1).min()), "max": int(clips.sum(axis=1).max()),
                           "films_missing_an_emotion": {g: [c for c in clips.columns if clips.loc[g, c] == 0]
                                                        for g in clips.index if (clips.loc[g] == 0).any()}},
        "leakage_checks": leakage_checks(en_frame, az_frame),
        "pilot_result": pilot_result(),
        "ada_length_match": length_match(),
    }
    path = EXPERIMENTS / "supporting_stats.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if stats["ada_length_match"] is None and old.get("ada_length_match"):
        stats["ada_length_match"] = old["ada_length_match"]  # private file absent: keep the earlier value
    path.write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
