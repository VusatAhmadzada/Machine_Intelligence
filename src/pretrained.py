"""Frozen self-supervised speech embeddings (wav2vec 2.0 / HuBERT) + a linear classifier.

The encoder is not fine-tuned: each clip is passed through it once and the
hidden states are averaged over time and over a range of layers. A logistic
regression is then trained on these vectors, exactly like the classical
feature sets. This keeps the experiment feasible on a laptop CPU.

The weights are downloaded from Hugging Face the first time, or loaded from a
local folder:

    python src/run_experiments.py --pretrained facebook/wav2vec2-base
    python src/run_experiments.py --pretrained facebook/hubert-base-ls960
    python src/run_experiments.py --pretrained /path/to/local/wav2vec2-base
"""
from __future__ import annotations

import time

import numpy as np
import torch


def load_encoder(name_or_path: str):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(name_or_path)
    model.eval()
    return model


@torch.no_grad()
def embed(model, waves: list[np.ndarray], layers: tuple[int, int] = (6, 12),
          max_seconds: float = 8.0, sample_rate: int = 16000) -> tuple[np.ndarray, float]:
    """Mean-pooled hidden states from ``layers`` [start, end). Returns (matrix, seconds)."""
    vectors = []
    start = time.perf_counter()
    for wave in waves:
        wave = wave[: int(max_seconds * sample_rate)]
        wave = (wave - wave.mean()) / (wave.std() + 1e-7)  # the models expect zero-mean, unit-variance input
        outputs = model(torch.from_numpy(wave[None].astype(np.float32)), output_hidden_states=True)
        hidden = torch.stack(outputs.hidden_states[layers[0] : layers[1]])  # (L, 1, T, D)
        vectors.append(hidden.mean(dim=(0, 2)).squeeze(0).numpy())
    return np.vstack(vectors).astype(np.float32), time.perf_counter() - start
