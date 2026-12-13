"""Split unreviewed VAD candidates into annotation batches.

Batches mix the films and spread segments through time so each annotator
hears many scenes and speakers. Segments already reviewed in the existing
label files are skipped. Very short candidates (< 1 s) are left out because
almost none of them were usable in the first 100 reviews.

    python src/make_annotation_batches.py --batch-size 100 --batches 6
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

AZ = Path("data/processed/azerbaijani")
MANIFESTS = {
    "ogey_ana": AZ / "ogey_ana_all_annotation_manifest.csv",
    "mehelle": AZ / "mehelle_all_annotation_manifest.csv",
    "qaynana": AZ / "qaynana_all_annotation_manifest.csv",
}


def candidates(min_seconds: float = 1.0, max_seconds: float = 10.0) -> pd.DataFrame:
    frames = []
    for name, path in MANIFESTS.items():
        if not path.exists():
            print(f"skip {path} (not found)")
            continue
        frame = pd.read_csv(path)
        status = frame["review_status"].astype("string").fillna("").str.strip()
        frame = frame[status.eq("") & frame["duration_seconds"].between(min_seconds, max_seconds)].copy()
        frame["film"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def make_batches(pool: pd.DataFrame, batch_size: int, n_batches: int, seed: int = 0) -> list[pd.DataFrame]:
    """Round-robin over films, time-ordered within each film, then shuffled inside a batch."""
    rng = np.random.default_rng(seed)
    queues = {}
    for film, group in pool.groupby("film"):
        # take every 10th segment first, then the next offset, ... so early
        # batches already cover the whole runtime of each film
        group = group.sort_values("start_seconds")
        order = np.argsort(np.arange(len(group)) % 10, kind="stable")
        queues[film] = group.iloc[order]
    rows, pointers = [], {film: 0 for film in queues}
    while len(rows) < batch_size * n_batches and any(pointers[f] < len(q) for f, q in queues.items()):
        for film, queue in queues.items():
            if pointers[film] < len(queue):
                rows.append(queue.iloc[pointers[film]])
                pointers[film] += 1
    chosen = pd.DataFrame(rows).reset_index(drop=True)
    batches = []
    for b in range(n_batches):
        part = chosen.iloc[b * batch_size : (b + 1) * batch_size]
        if part.empty:
            break
        batches.append(part.sample(frac=1.0, random_state=int(rng.integers(1e9))).reset_index(drop=True))
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--output", type=Path, default=AZ / "annotation_batches")
    args = parser.parse_args()
    pool = candidates()
    print(f"{len(pool)} unreviewed candidates of 1-10 s:", pool["film"].value_counts().to_dict())
    args.output.mkdir(parents=True, exist_ok=True)
    keep = ["segment_id", "filepath", "start_seconds", "end_seconds", "duration_seconds", "source_title", "language"]
    for i, batch in enumerate(make_batches(pool, args.batch_size, args.batches), start=1):
        path = args.output / f"batch_{i:02d}.csv"
        batch[keep].to_csv(path, index=False)
        print(f"{path}: {len(batch)} segments", batch["source_title"].value_counts().to_dict())


if __name__ == "__main__":
    main()
