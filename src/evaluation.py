"""Metrics shared by every experiment."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def classification_metrics(y_true, y_pred, labels: list[str]) -> dict:
    """Accuracy, macro precision/recall/F1, per-class scores and the confusion matrix.

    Macro averages only use labels present in ``labels``; a class with no test
    examples gets recall 0 and is reported with support 0 so it is visible.
    """
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    present = [l for l in labels if (y_true == l).any()]
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average="macro", zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f),
        "per_class": {
            label: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, label in enumerate(labels)
        },
        "labels": list(labels),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def speaker_bootstrap_ci(
    y_true,
    y_pred,
    speakers,
    labels: list[str],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """95% CI for macro-F1 and accuracy, resampling speakers (not clips).

    Clips from one speaker are correlated, so resampling whole speakers gives
    a more honest interval than resampling individual clips.
    """
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    speakers = np.asarray(speakers)
    unique = np.unique(speakers)
    index = {s: np.flatnonzero(speakers == s) for s in unique}
    rng = np.random.default_rng(seed)
    f1s, accs = [], []
    for _ in range(n_boot):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[s] for s in chosen])
        present = [l for l in labels if (y_true[idx] == l).any()]
        f1s.append(f1_score(y_true[idx], y_pred[idx], labels=present, average="macro", zero_division=0))
        accs.append(accuracy_score(y_true[idx], y_pred[idx]))
    return {
        "macro_f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
        "accuracy_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "n_speakers": int(len(unique)),
        "n_boot": n_boot,
    }


def add_noise(audio: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Mix ``noise`` into ``audio`` at the requested signal-to-noise ratio (dB)."""
    if len(noise) < len(audio):
        noise = np.tile(noise, int(np.ceil(len(audio) / len(noise))))
    start = rng.integers(0, len(noise) - len(audio) + 1)
    segment = noise[start : start + len(audio)].astype(np.float64)
    p_signal = np.mean(audio.astype(np.float64) ** 2) + 1e-12
    p_noise = np.mean(segment ** 2) + 1e-12
    scale = np.sqrt(p_signal / (p_noise * 10 ** (snr_db / 10)))
    mixed = audio + scale * segment
    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32)
