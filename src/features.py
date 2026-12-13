from __future__ import annotations

import numpy as np
import librosa


def extract_features(
    audio_path: str,
    sample_rate: int = 16000,
    n_mfcc: int = 40,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> np.ndarray:
    """Create a fixed-length MFCC/prosody feature vector from one clip."""
    if (start_seconds is None) != (end_seconds is None):
        raise ValueError("Both segment start and end times must be provided")
    if start_seconds is not None and (
        start_seconds < 0
        or end_seconds is None
        or end_seconds <= start_seconds
    ):
        raise ValueError("Segment end must be greater than a nonnegative start")

    load_options = {}
    if start_seconds is not None:
        load_options = {
            "offset": start_seconds,
            "duration": end_seconds - start_seconds,
        }
    audio, source_rate = librosa.load(
        audio_path,
        sr=sample_rate,
        mono=True,
        **load_options,
    )
    if audio.size < int(source_rate * 0.05):
        raise ValueError(f"Clip is too short: {audio_path}")

    audio, _ = librosa.effects.trim(audio, top_db=30)
    if audio.size < int(source_rate * 0.05):
        raise ValueError(f"Clip contains no usable audio: {audio_path}")

    mfcc = librosa.feature.mfcc(y=audio, sr=source_rate, n_mfcc=n_mfcc)
    energy = librosa.feature.rms(y=audio).ravel()
    zcr = librosa.feature.zero_crossing_rate(audio).ravel()
    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=source_rate,
    ).ravel()

    mfcc_features = np.concatenate(
        [mfcc.mean(axis=1), mfcc.std(axis=1)]
    )
    summary_features = np.array(
        [
            energy.mean(),
            energy.std(),
            zcr.mean(),
            zcr.std(),
            centroid.mean(),
            centroid.std(),
        ],
        dtype=np.float32,
    )
    return np.concatenate([mfcc_features, summary_features]).astype(np.float32)


# ---------------------------------------------------------------------------
# Feature sets used in the experiments. They work on 16 kHz mono waveforms
# that are already in memory, so each clip is read from disk only once.
# ---------------------------------------------------------------------------

FEATURE_SETS = ["mfcc", "prosody", "mfcc_prosody"]


def mfcc_stats(audio: np.ndarray, sample_rate: int = 16000, n_mfcc: int = 40) -> np.ndarray:
    """Mean and standard deviation of 40 MFCCs and their deltas (160 values)."""
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc, n_fft=512, hop_length=160)
    delta = librosa.feature.delta(mfcc, width=min(9, mfcc.shape[1] // 2 * 2 - 1)) if mfcc.shape[1] >= 3 else np.zeros_like(mfcc)
    return np.concatenate([mfcc.mean(1), mfcc.std(1), delta.mean(1), delta.std(1)]).astype(np.float32)


def prosody_stats(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Pitch, loudness, voice-quality and tempo descriptors (20 values).

    F0 comes from the YIN estimator; frames with low energy are treated as
    unvoiced. Onset rate is a rough proxy for speaking rate.
    """
    hop = 160
    f0 = librosa.yin(audio, fmin=65, fmax=500, sr=sample_rate, frame_length=1024, hop_length=hop)
    rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=hop).ravel()
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    voiced = rms > 0.1 * (np.percentile(rms, 95) + 1e-9)
    f0v = f0[voiced] if voiced.sum() >= 3 else f0
    semitones = 12 * np.log2(f0v / 100.0)
    d_semitones = np.diff(semitones) if len(semitones) > 1 else np.zeros(1)
    log_rms = np.log(rms + 1e-6)
    zcr = librosa.feature.zero_crossing_rate(audio, frame_length=1024, hop_length=hop).ravel()
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate, n_fft=1024, hop_length=hop).ravel()
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate, n_fft=1024, hop_length=hop).ravel()
    flatness = librosa.feature.spectral_flatness(y=audio, n_fft=1024, hop_length=hop).ravel()
    duration = len(audio) / sample_rate
    onsets = librosa.onset.onset_detect(y=audio, sr=sample_rate, hop_length=hop, units="time")
    values = [
        np.mean(semitones), np.std(semitones), np.percentile(semitones, 10), np.percentile(semitones, 90),
        np.mean(np.abs(d_semitones)),
        voiced.mean(),
        np.mean(log_rms), np.std(log_rms), np.percentile(log_rms, 90) - np.percentile(log_rms, 10),
        np.mean(zcr), np.std(zcr),
        np.mean(centroid) / 1000, np.std(centroid) / 1000,
        np.mean(rolloff) / 1000,
        np.mean(flatness), np.std(flatness),
        len(onsets) / max(duration, 1e-3),
        duration,
        np.mean(np.abs(np.diff(log_rms))) if n > 1 else 0.0,
        np.mean(f0v > 0),
    ]
    return np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def feature_vector(audio: np.ndarray, feature_set: str, sample_rate: int = 16000) -> np.ndarray:
    if feature_set == "mfcc":
        return mfcc_stats(audio, sample_rate)
    if feature_set == "prosody":
        return prosody_stats(audio, sample_rate)
    if feature_set == "mfcc_prosody":
        return np.concatenate([mfcc_stats(audio, sample_rate), prosody_stats(audio, sample_rate)])
    raise ValueError(f"Unknown feature set {feature_set!r}; choose from {FEATURE_SETS}")


def feature_matrix(waves: list[np.ndarray], feature_set: str, sample_rate: int = 16000) -> np.ndarray:
    matrix = np.vstack([feature_vector(w, feature_set, sample_rate) for w in waves])
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains NaN or infinity")
    return matrix


def log_mel(audio: np.ndarray, sample_rate: int = 16000, n_mels: int = 64) -> np.ndarray:
    """Log-Mel spectrogram (n_mels x frames), 25 ms window, 10 ms hop."""
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sample_rate, n_fft=400, win_length=400, hop_length=160, n_mels=n_mels, fmin=50, fmax=8000
    )
    return librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float32)
