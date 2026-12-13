"""Load the saved models and run them on new audio (used by the demo and timeline)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import librosa
import numpy as np

from datasets import PROJECT_ROOT, SAMPLE_RATE, trim_silence
from features import feature_vector, log_mel

MODELS_DIR = PROJECT_ROOT / "results" / "models"

MODEL_DESCRIPTIONS = {
    "english4_svm": "SVM on MFCC + prosody, 4 emotions, trained on English (RAVDESS)",
    "english4_logreg": "Logistic regression on MFCC + prosody, 4 emotions, English (RAVDESS)",
    "english4_random_forest": "Random forest on MFCC + prosody, 4 emotions, English (RAVDESS)",
    "english4_cnn": "CNN on log-Mel spectrograms, 4 emotions, English (RAVDESS)",
    "bilingual3_svm": "SVM on MFCC + prosody, 3 emotions, English + Azerbaijani training data",
    "bilingual3_cnn": "CNN on log-Mel spectrograms, 3 emotions, English + Azerbaijani training data",
}


def available_models() -> list[str]:
    index = MODELS_DIR / "models.json"
    if not index.exists():
        return []
    names = list(json.loads(index.read_text()))
    return [n for n in names if (MODELS_DIR / f"{n}.joblib").exists()]


@lru_cache(maxsize=8)
def load_model(name: str) -> dict:
    path = MODELS_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Model {name!r} not found in {MODELS_DIR}. Run `python src/run_experiments.py --only final_models`."
        )
    try:
        return joblib.load(path)
    except Exception as error:  # noqa: BLE001 - usually a scikit-learn/PyTorch version mismatch
        raise RuntimeError(
            f"Could not load {path.name} ({error}). Saved models depend on library versions; "
            "re-create them with `python src/run_experiments.py --only final_models`."
        ) from error


def read_audio(source, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read a path or file-like object (wav, flac, ogg, mp3) as 16 kHz mono."""
    try:
        audio, _ = librosa.load(source, sr=sample_rate, mono=True)
    except Exception as error:  # noqa: BLE001 - give the user a clear message
        raise ValueError(f"Could not read the audio file: {error}") from error
    if audio.size < int(0.3 * sample_rate):
        raise ValueError("The recording is shorter than 0.3 seconds.")
    return audio.astype(np.float32)


def predict_proba(bundle: dict, waves: list[np.ndarray]) -> np.ndarray:
    """Class probabilities (rows sum to 1), columns in ``bundle['labels']`` order."""
    waves = [trim_silence(w) for w in waves]
    model = bundle["model"]
    if bundle["kind"] == "cnn":
        return model.predict_proba([log_mel(w) for w in waves])
    x = np.vstack([feature_vector(w, bundle["feature_set"]) for w in waves])
    proba = model.predict_proba(x)
    order = [list(model.classes_).index(label) for label in bundle["labels"]]
    return proba[:, order]


def predict_clip(name: str, wave: np.ndarray) -> dict[str, float]:
    bundle = load_model(name)
    proba = predict_proba(bundle, [wave])[0]
    return {label: float(p) for label, p in zip(bundle["labels"], proba)}
