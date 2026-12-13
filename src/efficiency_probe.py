"""Measure one saved model in a fresh process: latency, memory, size, parameters.

Called by run_experiments.py; prints one JSON line.
    python src/efficiency_probe.py results/models/english4_svm.joblib results/cache/efficiency_sample.npz
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def rss_mb() -> float:
    """Current resident memory of this process in MB."""
    import psutil

    return psutil.Process().memory_info().rss / (1024 * 1024)


def count_parameters(bundle) -> int:
    model = bundle["model"]
    if bundle["kind"] == "cnn":
        return model.n_parameters()
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(est, "calibrated_classifiers_"):  # Platt-calibrated SVM
        est = est.calibrated_classifiers_[0].estimator
    if hasattr(est, "coef_"):
        return int(est.coef_.size + est.intercept_.size)
    if hasattr(est, "support_vectors_"):
        return int(est.support_vectors_.size + est.dual_coef_.size + est.intercept_.size)
    if hasattr(est, "estimators_"):
        return int(sum(t.tree_.node_count for t in est.estimators_))  # number of tree nodes
    return 0


def main() -> None:
    import torch

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    import joblib
    from features import feature_vector, log_mel

    model_path, sample_path = Path(sys.argv[1]), Path(sys.argv[2])
    stored = np.load(sample_path)
    waves = [stored[k] for k in stored.files]
    # warm up librosa/numba so JIT compilation is not timed
    feature_vector(waves[0], "mfcc_prosody")
    log_mel(waves[0])
    base = rss_mb()
    bundle = joblib.load(model_path)
    model = bundle["model"]
    loaded = rss_mb()
    peak = loaded
    feat_ms, model_ms = [], []
    for wave in waves:
        t0 = time.perf_counter()
        x = log_mel(wave) if bundle["kind"] == "cnn" else feature_vector(wave, "mfcc_prosody")[None]
        t1 = time.perf_counter()
        model.predict_proba([x] if bundle["kind"] == "cnn" else x)
        t2 = time.perf_counter()
        feat_ms.append((t1 - t0) * 1000)
        model_ms.append((t2 - t1) * 1000)
        peak = max(peak, rss_mb())
    total = np.array(feat_ms) + np.array(model_ms)
    audio_s = np.mean([len(w) / 16000 for w in waves])
    print(json.dumps({
        "model_file_kb": round(model_path.stat().st_size / 1024, 1),
        "parameters": count_parameters(bundle),
        "feature_ms_median": round(float(np.median(feat_ms)), 2),
        "model_ms_median": round(float(np.median(model_ms)), 2),
        "total_ms_median": round(float(np.median(total)), 2),
        "total_ms_p95": round(float(np.percentile(total, 95)), 2),
        "real_time_factor": round(float(np.median(total)) / 1000 / audio_s, 4),
        "mean_clip_seconds": round(float(audio_s), 2),
        "memory_after_load_mb": round(loaded - base, 1),
        "memory_peak_during_inference_mb": round(peak - base, 1),
    }))


if __name__ == "__main__":
    main()
