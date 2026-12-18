"""Run every experiment of the project and write the results to ``results/``.

Experiments (each writes one JSON file in results/experiments/):

  within_english      6-fold speaker-independent CV on RAVDESS (4 shared
                      classes; 3-class and 8-class runs for reference),
                      feature sets x models, plus the log-Mel CNN.
  within_azerbaijani  leave-one-film-out CV on the Azerbaijani film clips
                      (4 classes; 3-class run for reference).
  cross_language      train on one language, test on all clips of the other
                      (4 classes and the 3-class reference).
  combined            train on both languages, test on held-out English actors
                      or held-out Azerbaijani films (4 classes).
  noise               English models from within_english tested with white
                      noise and real film background noise at 20/10/5/0 dB SNR.
  efficiency          training time, CPU latency, memory and size of final models.

Tuning uses only training folds (speaker-grouped inner CV). Test folds are
never used to choose hyperparameters, features or epochs.

Usage:
    python src/run_experiments.py                    # everything
    python src/run_experiments.py --only within_english noise
    python src/run_experiments.py --pretrained facebook/wav2vec2-base
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd
import torch

from datasets import (
    ENGLISH4_LABELS, PROJECT_ROOT, RAVDESS8_LABELS, SHARED_LABELS,
    load_audio, load_azerbaijani, load_english, load_waveforms, speaker_folds,
)
from evaluation import add_noise, classification_metrics, speaker_bootstrap_ci
from features import FEATURE_SETS, feature_matrix, log_mel
from models import CLASSICAL_MODELS, CNNClassifier, fit_classical

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

RESULTS = PROJECT_ROOT / "results"
CACHE = RESULTS / "cache"
EXPERIMENTS = RESULTS / "experiments"
MODELS_DIR = RESULTS / "models"
N_FOLDS_EN = 6
SNRS = [20, 10, 5, 0]
SEED = 42


# ---------------------------------------------------------------------------
# data and feature caches
# ---------------------------------------------------------------------------

class Corpus:
    """Clip table + waveforms + cached features for one language."""

    def __init__(self, name: str, frame: pd.DataFrame):
        self.name = name
        self.frame = frame.reset_index(drop=True)
        self.waves = load_waveforms(self.frame, cache=CACHE / f"waves_{name}.npz")
        self._features: dict[str, np.ndarray] = {}
        self._mels: list[np.ndarray] | None = None

    def subset(self, labels: list[str]) -> np.ndarray:
        return np.flatnonzero(self.frame["label"].isin(labels).to_numpy())

    def features(self, feature_set: str) -> np.ndarray:
        if feature_set not in self._features:
            path = CACHE / f"features_{self.name}_{feature_set}.npy"
            ids_path = CACHE / f"features_{self.name}_ids.json"
            ids = self.frame["clip_id"].tolist()
            if path.exists() and ids_path.exists() and json.loads(ids_path.read_text()) == ids:
                self._features[feature_set] = np.load(path)
            else:
                matrix = feature_matrix([self.waves[c] for c in ids], feature_set)
                CACHE.mkdir(parents=True, exist_ok=True)
                np.save(path, matrix)
                ids_path.write_text(json.dumps(ids))
                self._features[feature_set] = matrix
        return self._features[feature_set]

    def mels(self) -> list[np.ndarray]:
        if self._mels is None:
            self._mels = [log_mel(self.waves[c]) for c in self.frame["clip_id"]]
        return self._mels

    @property
    def y(self) -> np.ndarray:
        return self.frame["label"].astype(str).to_numpy(dtype=object)

    @property
    def speakers(self) -> np.ndarray:
        """Evaluation groups: actors for English, films for Azerbaijani."""
        column = "group_id" if "group_id" in self.frame else "speaker_id"
        return self.frame[column].astype(str).to_numpy()


def describe(corpus: Corpus, idx: np.ndarray) -> dict:
    f = corpus.frame.iloc[idx]
    out = {
        "clips": int(len(f)),
        "speakers": int(f["speaker_id"].nunique()),
        "by_label": f["label"].value_counts().to_dict(),
    }
    if "group_id" in f:
        out["films"] = int(f["group_id"].nunique())
    return out


def corpus_standardise(x: np.ndarray) -> np.ndarray:
    """Unsupervised per-corpus z-normalisation (uses no labels)."""
    return (x - x.mean(0)) / (x.std(0) + 1e-6)


# ---------------------------------------------------------------------------
# generic cross-validation loops
# ---------------------------------------------------------------------------

def summarise(y, pred, speakers, labels, extra=None) -> dict:
    out = classification_metrics(y, pred, labels)
    out.update(speaker_bootstrap_ci(y, pred, speakers, labels))
    if extra:
        out.update(extra)
    return out


def classical_cv(x, y, speakers, folds, labels, model, tune=True):
    pred = np.empty(len(y), dtype=object)
    params, train_s, fold_f1 = [], [], []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        fitted, chosen, secs = fit_classical(model, x[tr], y[tr], speakers[tr], tune=tune, seed=SEED)
        pred[te] = fitted.predict(x[te])
        params.append(chosen)
        train_s.append(secs)
        fold_f1.append(classification_metrics(y[te], pred[te], labels)["macro_f1"])
    return pred, {
        "chosen_params_per_fold": params,
        "train_seconds_mean": float(np.mean(train_s)),
        "fold_macro_f1": fold_f1,
        "fold_macro_f1_std": float(np.std(fold_f1)),
    }


def inner_validation_split(speakers: np.ndarray, n_val: int, seed: int = SEED):
    """Hold out ``n_val`` training speakers for CNN early stopping."""
    unique = np.unique(speakers)
    rng = np.random.default_rng(seed)
    val = set(rng.choice(unique, size=min(n_val, len(unique) - 1), replace=False))
    is_val = np.array([s in val for s in speakers])
    return ~is_val, is_val


def cnn_fit(specs, y, speakers, labels, early_stop=True, epochs=40):
    model = CNNClassifier(labels, epochs=epochs, seed=SEED)
    if early_stop and len(np.unique(speakers)) >= 6:
        tr, va = inner_validation_split(speakers, n_val=max(2, len(np.unique(speakers)) // 6))
        model.fit([specs[i] for i in np.flatnonzero(tr)], y[tr],
                  [specs[i] for i in np.flatnonzero(va)], y[va])
    else:
        model.epochs = 30
        model.fit(specs, y)
    return model


def cnn_cv(specs, y, speakers, folds, labels, early_stop=True, keep_models=False):
    pred = np.empty(len(y), dtype=object)
    epochs, secs, fold_f1, kept = [], [], [], {}
    for k in np.unique(folds):
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        model = cnn_fit([specs[i] for i in tr], y[tr], speakers[tr], labels, early_stop)
        pred[te] = model.predict([specs[i] for i in te])
        epochs.append(model.epochs_run_)
        secs.append(model.train_seconds_)
        fold_f1.append(classification_metrics(y[te], pred[te], labels)["macro_f1"])
        if keep_models:
            kept[k] = model
        print(f"    CNN fold {k}: macro-F1 {fold_f1[-1]:.3f} ({model.epochs_run_} epochs, {model.train_seconds_:.0f}s)")
    info = {
        "epochs_run_per_fold": epochs,
        "train_seconds_mean": float(np.mean(secs)),
        "fold_macro_f1": fold_f1,
        "fold_macro_f1_std": float(np.std(fold_f1)),
        "n_parameters": kept[next(iter(kept))].n_parameters() if kept else None,
    }
    return pred, info, kept


def save(name: str, payload: dict) -> None:
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    payload["generated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    payload["platform"] = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
    (EXPERIMENTS / f"{name}.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"  -> results/experiments/{name}.json")


# ---------------------------------------------------------------------------
# experiments
# ---------------------------------------------------------------------------

def within_english(en: Corpus, pretrained_x: np.ndarray | None) -> tuple[dict, dict]:
    print("[within_english]")
    results = {"protocol": f"{N_FOLDS_EN}-fold speaker-independent CV (4 actors per fold, 2 male + 2 female); "
                           "hyperparameters chosen by 3-fold speaker-grouped CV inside each training fold; "
                           "CNN epochs chosen by early stopping on held-out training actors."}
    fold_models = {}
    for task, labels in [("4class", ENGLISH4_LABELS), ("3class", SHARED_LABELS), ("8class", RAVDESS8_LABELS)]:
        idx = en.subset(labels)
        frame = en.frame.iloc[idx]
        y, spk = en.y[idx], en.speakers[idx]
        folds = speaker_folds(frame, N_FOLDS_EN)
        block = {"data": describe(en, idx), "labels": labels, "runs": {}}
        feature_sets = FEATURE_SETS if task == "4class" else ["mfcc_prosody"]
        for fs in feature_sets:
            x = en.features(fs)[idx]
            for model in CLASSICAL_MODELS:
                if model == "majority" and fs != "mfcc_prosody":
                    continue
                pred, info = classical_cv(x, y, spk, folds, labels, model)
                block["runs"][f"{model}|{fs}"] = summarise(y, pred, spk, labels, info)
                print(f"  {task} {model:13s} {fs:12s} macro-F1 {block['runs'][f'{model}|{fs}']['macro_f1']:.3f}")
        if pretrained_x is not None:
            x = pretrained_x[idx]
            pred, info = classical_cv(x, y, spk, folds, labels, "logreg")
            block["runs"]["logreg|pretrained"] = summarise(y, pred, spk, labels, info)
        if task != "8class":
            specs = [en.mels()[i] for i in idx]
            pred, info, kept = cnn_cv(specs, y, spk, folds, labels, keep_models=(task == "4class"))
            block["runs"]["cnn|log_mel"] = summarise(y, pred, spk, labels, info)
            print(f"  {task} cnn           log_mel      macro-F1 {block['runs']['cnn|log_mel']['macro_f1']:.3f}")
            if task == "4class":
                fold_models["cnn"] = kept
                fold_models["folds"] = folds
                fold_models["idx"] = idx
        results[task] = block
    save("within_english", results)
    return results, fold_models


def within_azerbaijani(az: Corpus, pretrained_x: np.ndarray | None) -> dict:
    print("[within_azerbaijani]")
    results = {
        "protocol": "leave-one-film-out CV (every clip of the test film is held out; the ADA clips have no speaker "
                    "IDs, so a film is the smallest group that guarantees no test speaker is seen in training). "
                    "Hyperparameters chosen by 3-fold film-grouped CV inside each training fold; CNN epochs chosen "
                    "by early stopping on held-out training films. Confidence intervals resample films.",
    }
    for task, labels in [("4class", ENGLISH4_LABELS), ("3class", SHARED_LABELS)]:
        idx = az.subset(labels)
        frame = az.frame.iloc[idx]
        y, grp = az.y[idx], az.speakers[idx]
        films = sorted(np.unique(grp))
        folds = np.array([films.index(g) for g in grp])
        block = {"data": describe(az, idx), "labels": labels,
                 "clips_per_film": frame["group_id"].value_counts().to_dict(), "runs": {}}
        feature_sets = FEATURE_SETS if task == "4class" else ["mfcc_prosody"]
        for fs in feature_sets:
            x = az.features(fs)[idx]
            for model in CLASSICAL_MODELS:
                if model == "majority" and fs != "mfcc_prosody":
                    continue
                pred, info = classical_cv(x, y, grp, folds, labels, model, tune=True)
                block["runs"][f"{model}|{fs}"] = summarise(y, pred, grp, labels, info)
                print(f"  {task} {model:13s} {fs:12s} macro-F1 {block['runs'][f'{model}|{fs}']['macro_f1']:.3f}")
        if pretrained_x is not None:
            pred, info = classical_cv(pretrained_x[idx], y, grp, folds, labels, "logreg", tune=True)
            block["runs"]["logreg|pretrained"] = summarise(y, pred, grp, labels, info)
        specs = [az.mels()[i] for i in idx]
        pred, info, _ = cnn_cv(specs, y, grp, folds, labels, early_stop=True)
        block["runs"]["cnn|log_mel"] = summarise(y, pred, grp, labels, info)
        print(f"  {task} cnn           log_mel      macro-F1 {block['runs']['cnn|log_mel']['macro_f1']:.3f}")
        results[task] = block
    save("within_azerbaijani", results)
    return results


def cross_language(en: Corpus, az: Corpus) -> dict:
    print("[cross_language]")
    results = {
        "protocol": "train on every clip of the source language, test on every clip of the target language "
                    "(speakers are disjoint by construction). Hyperparameters tuned with grouped CV on the source "
                    "language only (actors for English, films for Azerbaijani). 'corpus_norm' standardises each "
                    "corpus's features with its own mean and variance (no target labels used).",
    }
    for task, labels in [("4class", ENGLISH4_LABELS), ("3class", SHARED_LABELS)]:
        ie, ia = en.subset(labels), az.subset(labels)
        block = {"labels": labels, "english": describe(en, ie), "azerbaijani": describe(az, ia), "runs": {}}
        for source, target, src_idx, tgt_idx in [(en, az, ie, ia), (az, en, ia, ie)]:
            direction = f"{source.name}_to_{target.name}"
            ys, yt = source.y[src_idx], target.y[tgt_idx]
            spk_s, spk_t = source.speakers[src_idx], target.speakers[tgt_idx]
            for norm in ["none", "corpus_norm"]:
                xs = source.features("mfcc_prosody")[src_idx]
                xt = target.features("mfcc_prosody")[tgt_idx]
                if norm == "corpus_norm":
                    xs, xt = corpus_standardise(xs), corpus_standardise(xt)
                for model in CLASSICAL_MODELS:
                    fitted, params, secs = fit_classical(model, xs, ys, spk_s, tune=True, seed=SEED)
                    pred = fitted.predict(xt)
                    key = f"{direction}|{model}|mfcc_prosody|{norm}"
                    block["runs"][key] = summarise(yt, pred, spk_t, labels, {"chosen_params": params})
                    print(f"  {task} {key:50s} macro-F1 {block['runs'][key]['macro_f1']:.3f}")
            specs_s = [source.mels()[i] for i in src_idx]
            specs_t = [target.mels()[i] for i in tgt_idx]
            model = cnn_fit(specs_s, ys, spk_s, labels, early_stop=True)
            pred = model.predict(specs_t)
            key = f"{direction}|cnn|log_mel|none"
            block["runs"][key] = summarise(yt, pred, spk_t, labels, {"epochs_run": model.epochs_run_})
            print(f"  {task} {key:50s} macro-F1 {block['runs'][key]['macro_f1']:.3f}")
        results[task] = block
    save("cross_language", results)
    return results


def combined(en: Corpus, az: Corpus) -> dict:
    print("[combined]")
    labels = ENGLISH4_LABELS
    ie, ia = en.subset(labels), az.subset(labels)
    results = {
        "protocol": "4 classes. Azerbaijani test: leave-one-film-out; training = all English clips + the other "
                    "Azerbaijani films. English test: same 6 actor folds as within_english; training = other "
                    "English folds + all Azerbaijani clips. Hyperparameters fixed (middle of grid) so the only "
                    "change versus single-language training is the added data.",
        "labels": labels,
        "runs": {},
    }
    xe_raw, xa_raw = en.features("mfcc_prosody")[ie], az.features("mfcc_prosody")[ia]
    ye, ya = en.y[ie], az.y[ia]
    se, sa = en.speakers[ie], az.speakers[ia]
    az_speakers = sorted(np.unique(sa))
    az_folds = np.array([az_speakers.index(s) for s in sa])
    en_folds = speaker_folds(en.frame.iloc[ie], N_FOLDS_EN)

    for norm in ["none", "corpus_norm"]:
        xe = corpus_standardise(xe_raw) if norm == "corpus_norm" else xe_raw
        xa = corpus_standardise(xa_raw) if norm == "corpus_norm" else xa_raw
        for model in ["logreg", "svm", "random_forest"]:
            # test on Azerbaijani speakers
            pred = np.empty(len(ya), dtype=object)
            for k in np.unique(az_folds):
                tr, te = az_folds != k, az_folds == k
                x = np.vstack([xe, xa[tr]])
                y = np.concatenate([ye, ya[tr]])
                fitted, _, _ = fit_classical(model, x, y, np.concatenate([se, sa[tr]]), tune=False, seed=SEED)
                pred[te] = fitted.predict(xa[te])
            key = f"test_az|{model}|mfcc_prosody|{norm}"
            results["runs"][key] = summarise(ya, pred, sa, labels)
            print(f"  {key:45s} macro-F1 {results['runs'][key]['macro_f1']:.3f}")
            # test on English actors
            pred = np.empty(len(ye), dtype=object)
            for k in np.unique(en_folds):
                tr, te = en_folds != k, en_folds == k
                x = np.vstack([xe[tr], xa])
                y = np.concatenate([ye[tr], ya])
                fitted, _, _ = fit_classical(model, x, y, np.concatenate([se[tr], sa]), tune=False, seed=SEED)
                pred[te] = fitted.predict(xe[te])
            key = f"test_en|{model}|mfcc_prosody|{norm}"
            results["runs"][key] = summarise(ye, pred, se, labels)
            print(f"  {key:45s} macro-F1 {results['runs'][key]['macro_f1']:.3f}")
            # single-language reference with the same fixed hyperparameters
            if norm == "none":
                for test, x_, y_, s_, f_ in [("az", xa, ya, sa, az_folds), ("en", xe, ye, se, en_folds)]:
                    pred, _ = classical_cv(x_, y_, s_, f_, labels, model, tune=False)
                    key = f"test_{test}|{model}|mfcc_prosody|single_language_fixed_params"
                    results["runs"][key] = summarise(y_, pred, s_, labels)

    # CNN trained on English + other Azerbaijani films, tested on the held-out film
    specs_e = [en.mels()[i] for i in ie]
    specs_a = [az.mels()[i] for i in ia]
    pred = np.empty(len(ya), dtype=object)
    for k in np.unique(az_folds):
        tr, te = np.flatnonzero(az_folds != k), np.flatnonzero(az_folds == k)
        model = CNNClassifier(labels, epochs=25, seed=SEED)
        model.fit(specs_e + [specs_a[i] for i in tr], np.concatenate([ye, ya[tr]]))
        pred[te] = model.predict([specs_a[i] for i in te])
    results["runs"]["test_az|cnn|log_mel|none"] = summarise(ya, pred, sa, labels)
    print(f"  test_az|cnn|log_mel|none                      macro-F1 {results['runs']['test_az|cnn|log_mel|none']['macro_f1']:.3f}")
    save("combined", results)
    return results


def background_noise(seconds: float = 180.0) -> np.ndarray:
    """Non-speech audio (music, ambience) from Mehelle (2003), a film never used for labels.

    WebRTC VAD marks speech frames; frames far from any speech are kept.
    """
    import webrtcvad

    path = PROJECT_ROOT / "data/raw/azerbaijani/source/Mehelle_2003_Film.wav"
    audio = load_audio(str(path), 600.0, 1200.0)  # 10 minutes, away from the opening credits
    vad = webrtcvad.Vad(3)
    frame = 480
    flags = []
    for i in range(0, len(audio) - frame, frame):
        pcm = np.clip(audio[i : i + frame] * 32768, -32768, 32767).astype("<i2").tobytes()
        flags.append(vad.is_speech(pcm, 16000))
    flags = np.array(flags)
    # keep frames with no speech within +-0.3 s
    pad = 10
    speech_near = np.convolve(flags.astype(float), np.ones(2 * pad + 1), mode="same") > 0
    keep = np.flatnonzero(~speech_near)
    noise = np.concatenate([audio[i * frame : (i + 1) * frame] for i in keep])
    if len(noise) < 16000 * 20:
        raise RuntimeError("Not enough non-speech audio found for the film-noise condition")
    noise = noise[: int(seconds * 16000)]
    return noise / (np.max(np.abs(noise)) + 1e-9)


def noise_robustness(en: Corpus, fold_models: dict) -> dict:
    print("[noise]")
    labels = ENGLISH4_LABELS
    idx = fold_models["idx"]
    folds = fold_models["folds"]
    y, spk = en.y[idx], en.speakers[idx]
    rng_master = np.random.default_rng(SEED)
    film = background_noise()
    noises = {"white": rng_master.standard_normal(16000 * 60).astype(np.float32), "film_background": film}
    results = {
        "protocol": "models trained on clean audio in the 6 English folds (same folds as within_english, 4 classes); "
                    "each test clip is mixed with noise at the given SNR. Film background = non-speech audio from "
                    "Mehelle (2003), which is not used anywhere else.",
        "labels": labels,
        "film_noise_seconds": round(len(film) / 16000, 1),
        "runs": {},
    }
    # train the classical models once per fold (tuned, same as within_english)
    x_clean = en.features("mfcc_prosody")[idx]
    classical = {m: {} for m in ["logreg", "svm", "random_forest"]}
    for m in classical:
        for k in np.unique(folds):
            tr = folds != k
            classical[m][k], _, _ = fit_classical(m, x_clean[tr], y[tr], spk[tr], tune=True, seed=SEED)
    conditions = [("clean", None)] + [(f"{n}_{snr}dB", (n, snr)) for n in noises for snr in SNRS]
    for cond, spec in conditions:
        if spec is None:
            waves = [en.waves[c] for c in en.frame["clip_id"].iloc[idx]]
        else:
            rng = np.random.default_rng(SEED + SNRS.index(spec[1]))
            waves = [add_noise(en.waves[c], noises[spec[0]], spec[1], rng) for c in en.frame["clip_id"].iloc[idx]]
        x = feature_matrix(waves, "mfcc_prosody")
        mels = [log_mel(w) for w in waves]
        for m, per_fold in classical.items():
            pred = np.empty(len(y), dtype=object)
            for k, fitted in per_fold.items():
                te = folds == k
                pred[te] = fitted.predict(x[te])
            results["runs"][f"{cond}|{m}"] = classification_metrics(y, pred, labels)
        pred = np.empty(len(y), dtype=object)
        for k, model in fold_models["cnn"].items():
            te = np.flatnonzero(folds == k)
            pred[te] = model.predict([mels[i] for i in te])
        results["runs"][f"{cond}|cnn"] = classification_metrics(y, pred, labels)
        print("  " + cond + ": " + ", ".join(f"{m} {results['runs'][f'{cond}|{m}']['macro_f1']:.3f}" for m in [*classical, "cnn"]))
    save("noise", results)
    return results


# ---------------------------------------------------------------------------
# final models (used by the demo) and efficiency
# ---------------------------------------------------------------------------

def train_final_models(en: Corpus, az: Corpus) -> dict:
    """Fit the demo models on all available data and save them."""
    print("[final models]")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    saved = {}
    ie4 = en.subset(ENGLISH4_LABELS)
    x4, y4, s4 = en.features("mfcc_prosody")[ie4], en.y[ie4], en.speakers[ie4]
    ia4 = az.subset(ENGLISH4_LABELS)
    xb = np.vstack([x4, az.features("mfcc_prosody")[ia4]])
    yb = np.concatenate([y4, az.y[ia4]])
    sb = np.concatenate([s4, az.speakers[ia4]])
    specs4 = [en.mels()[i] for i in ie4]
    specsb = specs4 + [az.mels()[i] for i in ia4]
    bilingual = "English (RAVDESS) + Azerbaijani (Qaynana + ADA film clips)"
    plan = [
        ("english4_logreg", "logreg", x4, y4, s4, ENGLISH4_LABELS, "English (RAVDESS)"),
        ("english4_svm", "svm", x4, y4, s4, ENGLISH4_LABELS, "English (RAVDESS)"),
        ("english4_random_forest", "random_forest", x4, y4, s4, ENGLISH4_LABELS, "English (RAVDESS)"),
        ("bilingual4_svm", "svm", xb, yb, sb, ENGLISH4_LABELS, bilingual),
    ]
    for name, model, x, y, s, labels, data in plan:
        fitted, params, secs = fit_classical(model, x, y, s, tune=True, seed=SEED)
        path = MODELS_DIR / f"{name}.joblib"
        joblib.dump({"model": fitted, "kind": "classical", "feature_set": "mfcc_prosody", "labels": labels,
                     "trained_on": data, "params": params}, path)
        saved[name] = {"path": str(path.relative_to(PROJECT_ROOT)), "train_seconds": secs, "params": params,
                       "kind": "classical", "n_train": int(len(y))}
        print(f"  {name}: {secs:.1f}s, params {params}")
    for name, specs, y, s, labels, data in [
        ("english4_cnn", specs4, y4, s4, ENGLISH4_LABELS, "English (RAVDESS)"),
        ("bilingual4_cnn", specsb, yb, sb, ENGLISH4_LABELS, bilingual),
    ]:
        model = cnn_fit(specs, y, s, labels, early_stop=True)
        path = MODELS_DIR / f"{name}.joblib"
        joblib.dump({"model": model, "kind": "cnn", "feature_set": "log_mel", "labels": labels,
                     "trained_on": data}, path)
        saved[name] = {"path": str(path.relative_to(PROJECT_ROOT)), "train_seconds": model.train_seconds_,
                       "epochs": model.epochs_run_, "kind": "cnn", "n_train": int(len(y))}
        print(f"  {name}: {model.train_seconds_:.1f}s, {model.epochs_run_} epochs")
    (MODELS_DIR / "models.json").write_text(json.dumps(saved, indent=2, default=str))
    return saved


def efficiency(en: Corpus, final: dict) -> dict:
    """CPU latency, memory, size and parameter count of each saved model."""
    import subprocess
    import sys

    print("[efficiency]")
    sample = en.frame.iloc[en.subset(ENGLISH4_LABELS)].sample(50, random_state=SEED)
    sample_path = CACHE / "efficiency_sample.npz"
    np.savez(sample_path, *[en.waves[c] for c in sample["clip_id"]])
    results = {"protocol": "single-clip CPU inference on 50 RAVDESS clips, "
                           "1 process, torch threads as configured. Clips are silence-trimmed, so the mean clip length is "
                           "reported. Memory = resident memory of a fresh process after loading the model, and the "
                           "highest value while classifying the 50 clips, both minus the same process before loading "
                           "(after librosa/PyTorch are imported and warmed up).",
               "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(), "models": {}}
    probe = Path(__file__).with_name("efficiency_probe.py")
    for name, info in final.items():
        out = subprocess.run([sys.executable, str(probe), str(PROJECT_ROOT / info["path"]), str(sample_path)],
                             capture_output=True, text=True, check=True)
        measured = json.loads(out.stdout.strip().splitlines()[-1])
        measured["train_seconds_full_data"] = info["train_seconds"]
        measured["n_train_clips"] = info["n_train"]
        results["models"][name] = measured
        print(f"  {name}: {measured}")
    save("efficiency", results)
    return results


def pretrained_features(name: str, corpora: list[Corpus]) -> dict[str, np.ndarray]:
    from pretrained import embed, load_encoder

    model = load_encoder(name)
    out = {}
    for corpus in corpora:
        path = CACHE / f"pretrained_{corpus.name}_{Path(name).name}.npy"
        if path.exists():
            out[corpus.name] = np.load(path)
        else:
            x, secs = embed(model, [corpus.waves[c] for c in corpus.frame["clip_id"]])
            np.save(path, x)
            out[corpus.name] = x
            print(f"  embedded {len(x)} {corpus.name} clips in {secs:.0f}s")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", default=None,
                        choices=["within_english", "within_azerbaijani", "cross_language", "combined", "noise",
                                 "final_models", "efficiency"])
    parser.add_argument("--pretrained", default=None,
                        help="Hugging Face id or local folder of a wav2vec 2.0 / HuBERT model (optional)")
    args = parser.parse_args()
    run = set(args.only) if args.only else {"within_english", "within_azerbaijani", "cross_language", "combined",
                                            "noise", "final_models", "efficiency"}
    start = time.time()
    en = Corpus("en", load_english())
    print(f"English: {len(en.frame)} clips, {en.frame.speaker_id.nunique()} speakers")
    az = None
    if run & {"within_azerbaijani", "cross_language", "combined", "final_models"}:
        az = Corpus("az", load_azerbaijani())  # needs the private ADA files
        print(f"Azerbaijani: {len(az.frame)} clips, {az.frame.group_id.nunique()} films")
    pre = pretrained_features(args.pretrained, [c for c in (en, az) if c]) if args.pretrained else {}

    fold_models = None
    if "within_english" in run or "noise" in run:
        _, fold_models = within_english(en, pre.get("en"))
    if "within_azerbaijani" in run:
        within_azerbaijani(az, pre.get("az"))
    if "cross_language" in run:
        cross_language(en, az)
    if "combined" in run:
        combined(en, az)
    if "noise" in run:
        noise_robustness(en, fold_models)
    final = None
    if "final_models" in run:
        final = train_final_models(en, az)
    if "efficiency" in run:
        final = final or json.loads((MODELS_DIR / "models.json").read_text())
        efficiency(en, final)
    print(f"Done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
