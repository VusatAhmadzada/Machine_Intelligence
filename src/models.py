"""Classical models (with speaker-grouped tuning) and a compact log-Mel CNN."""
from __future__ import annotations

import copy
import time
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import torch
from torch import nn

CLASSICAL_MODELS = ["majority", "logreg", "svm", "random_forest"]

# scikit-learn 1.10 announces that LogisticRegression's C will be renamed; C
# still works in every supported version, so the notice is silenced here.
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)


def classical_model(name: str, seed: int = 42):
    """Return (estimator, parameter grid). Grids are small on purpose."""
    if name == "majority":
        return DummyClassifier(strategy="most_frequent"), {}
    if name == "logreg":
        model = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)),
        ])
        return model, {"clf__C": [0.01, 0.1, 1.0]}
    if name == "svm":
        model = Pipeline([
            ("scale", StandardScaler()),
            # Platt-calibrated so the demo can show confidence scores
            ("clf", CalibratedClassifierCV(
                SVC(kernel="rbf", class_weight="balanced", random_state=seed), ensemble=False, cv=3)),
        ])
        return model, {"clf__estimator__C": [0.3, 1.0, 3.0, 10.0]}
    if name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", n_jobs=2, random_state=seed
        )
        return model, {"min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.3]}
    raise ValueError(f"Unknown model {name!r}")


def fit_classical(name: str, x: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  tune: bool = True, seed: int = 42):
    """Fit a model. When ``tune`` is set, pick hyperparameters with a
    speaker-grouped 3-fold search on the training data only.

    Returns (fitted model, chosen params, training seconds).
    """
    model, grid = classical_model(name, seed)
    start = time.perf_counter()
    if tune and grid and len(np.unique(groups)) >= 6:
        search = GridSearchCV(
            model, grid, scoring="f1_macro", cv=GroupKFold(n_splits=3), n_jobs=1, refit=True
        )
        search.fit(x, y, groups=groups)
        fitted, params = search.best_estimator_, search.best_params_
    else:
        # Too few speakers to tune: use the middle of the grid, fixed in advance.
        params = {k: v[len(v) // 2] for k, v in grid.items()}
        fitted = clone(model).set_params(**params).fit(x, y)
    return fitted, params, time.perf_counter() - start


# ---------------------------------------------------------------------------
# CNN on log-Mel spectrograms
# ---------------------------------------------------------------------------

CNN_FRAMES = 300  # 3 s at a 10 ms hop


class EmotionCNN(nn.Module):
    """Four conv blocks, global average + max pooling, one linear layer."""

    def __init__(self, n_classes: int, n_mels: int = 64, width: int = 16, dropout: float = 0.3):
        super().__init__()
        chans = [1, width, width * 2, width * 4, width * 4]
        blocks = []
        for i in range(4):
            blocks += [
                nn.Conv2d(chans[i], chans[i + 1], 3, padding=1, bias=False),
                nn.BatchNorm2d(chans[i + 1]),
                nn.ReLU(inplace=True),
            ]
            if i < 3:
                blocks.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(chans[-1] * 2, n_classes)

    def forward(self, x):  # x: (batch, 1, mels, frames)
        h = self.features(x)
        h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return self.head(self.dropout(h))


def _crop(spec: np.ndarray, frames: int, rng: np.random.Generator | None, pad_value: float) -> np.ndarray:
    if spec.shape[1] >= frames:
        start = rng.integers(0, spec.shape[1] - frames + 1) if rng is not None else (spec.shape[1] - frames) // 2
        return spec[:, start : start + frames]
    out = np.full((spec.shape[0], frames), pad_value, dtype=np.float32)
    out[:, : spec.shape[1]] = spec
    return out


def _windows(spec: np.ndarray, frames: int, pad_value: float) -> np.ndarray:
    """Overlapping 3 s windows (50% hop) covering a whole clip, for inference."""
    if spec.shape[1] <= frames:
        return _crop(spec, frames, None, pad_value)[None]
    starts = list(range(0, spec.shape[1] - frames + 1, frames // 2))
    if starts[-1] != spec.shape[1] - frames:
        starts.append(spec.shape[1] - frames)
    return np.stack([spec[:, s : s + frames] for s in starts])


class CNNClassifier:
    """sklearn-like wrapper: fit on log-Mel arrays, predict labels/probabilities."""

    def __init__(self, labels: list[str], epochs: int = 40, batch_size: int = 32, lr: float = 1e-3,
                 patience: int = 8, seed: int = 42, width: int = 16):
        self.labels = list(labels)
        self.epochs, self.batch_size, self.lr, self.patience = epochs, batch_size, lr, patience
        self.seed, self.width = seed, width

    # spectrogram statistics come from training data only
    def _normalise(self, spec):
        return (spec - self.mean_) / self.std_

    def _augment(self, batch: np.ndarray, rng) -> np.ndarray:
        batch = batch.copy()
        for b in batch:
            b += rng.uniform(-0.5, 0.5)  # random gain (in normalised units)
            for _ in range(2):
                f = rng.integers(0, 9)
                f0 = rng.integers(0, b.shape[0] - f + 1)
                b[f0 : f0 + f, :] = 0.0
                t = rng.integers(0, 31)
                t0 = rng.integers(0, b.shape[1] - t + 1)
                b[:, t0 : t0 + t] = 0.0
        return batch

    def fit(self, specs: list[np.ndarray], y, val_specs=None, y_val=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        start = time.perf_counter()
        stacked = np.concatenate(specs, axis=1)
        self.mean_ = stacked.mean(axis=1, keepdims=True)
        self.std_ = stacked.std(axis=1, keepdims=True) + 1e-5
        self.pad_ = float(((stacked.min() - self.mean_) / self.std_).mean())
        norm = [self._normalise(s) for s in specs]
        index = {l: i for i, l in enumerate(self.labels)}
        targets = np.array([index[v] for v in y])
        counts = np.bincount(targets, minlength=len(self.labels)).astype(np.float32)
        weights = torch.tensor(counts.sum() / (len(self.labels) * np.maximum(counts, 1)))
        self.model_ = EmotionCNN(len(self.labels), n_mels=specs[0].shape[0], width=self.width)
        optimiser = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=self.epochs)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        best, best_state, waited, self.history_ = -1.0, None, 0, []
        for epoch in range(self.epochs):
            self.model_.train()
            order = rng.permutation(len(norm))
            for i in range(0, len(order), self.batch_size):
                idx = order[i : i + self.batch_size]
                batch = np.stack([_crop(norm[j], CNN_FRAMES, rng, self.pad_) for j in idx])
                batch = self._augment(batch, rng)
                logits = self.model_(torch.from_numpy(batch[:, None]))
                loss = loss_fn(logits, torch.from_numpy(targets[idx]))
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            sched.step()
            if val_specs is not None:
                score = f1_score(y_val, self.predict(val_specs), average="macro", zero_division=0)
                self.history_.append(float(score))
                if score > best:
                    best, best_state, waited = score, copy.deepcopy(self.model_.state_dict()), 0
                else:
                    waited += 1
                    if waited >= self.patience:
                        break
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.epochs_run_ = epoch + 1
        self.train_seconds_ = time.perf_counter() - start
        return self

    @torch.no_grad()
    def predict_proba(self, specs: list[np.ndarray]) -> np.ndarray:
        self.model_.eval()
        out = []
        for spec in specs:
            windows = _windows(self._normalise(spec), CNN_FRAMES, self.pad_)
            logits = self.model_(torch.from_numpy(windows[:, None].astype(np.float32)))
            out.append(torch.softmax(logits, dim=1).mean(0).numpy())
        return np.vstack(out)

    def predict(self, specs: list[np.ndarray]) -> np.ndarray:
        return np.array(self.labels, dtype=object)[self.predict_proba(specs).argmax(1)]

    @property
    def classes_(self):
        return np.array(self.labels, dtype=object)

    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.model_.parameters()))
