"""Build the clean Azerbaijani training manifest from the human annotations.

The rules are applied in code so the cleaning step is reproducible:

* keep only rows reviewed as ``keep`` with one of the four shared labels;
* drop rows whose ``speaker_id`` names more than one speaker, because a
  multi-speaker clip cannot be assigned to one side of a speaker split;
* normalise speaker IDs so spelling variants of the same person match
  (for example ``Ilqar_(friend-of-Ayaz)`` and ``Ilqar_(friend_of_Ayaz)``).

No labels are created or changed. Every output row comes from a human
annotation in one of the input files.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd


AZ_LABELS = ["neutral", "happy", "sad", "angry"]
DEFAULT_INPUTS = [
    Path("data/processed/azerbaijani/qaynana_all_annotation_manifest.csv"),
    Path("data/processed/azerbaijani/ogey_ana_all_annotation_manifest.csv"),
]
DEFAULT_OUTPUT = Path("data/processed/azerbaijani/azerbaijani_labels_clean.csv")
# rows from imported external datasets go only into this local (git-ignored) file
FULL_OUTPUT = Path("data/processed/azerbaijani/azerbaijani_labels_clean_with_ada.csv")
# agreed labels written by annotation_agreement.py are picked up automatically
ADJUDICATED = Path("data/processed/azerbaijani/annotations")
# external datasets converted by import_label_studio.py (only with permission)
IMPORTED = Path("data/processed/azerbaijani/imported")


def normalise_speaker(value: str, source_title: str) -> str:
    """Lower-case, unify separators and prefix with the film to keep IDs unique.

    Imported rows that are already grouped by film (``film_<name>``) are kept
    as they are, so all parts of one film stay in the same group.
    """
    text = str(value).strip().lower()
    if text.startswith("film_"):
        return text
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    film = re.sub(r"[^a-z0-9]+", "_", str(source_title).lower()).strip("_")
    return f"{film}__{text}"


def is_multi_speaker(value: str) -> bool:
    return "," in str(value) or ";" in str(value) or " and " in str(value).lower()


def clean_annotations(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    data = pd.concat(frames, ignore_index=True)
    # a segment reviewed in a later file replaces its unreviewed copy
    data["_reviewed"] = data["review_status"].astype("string").fillna("").str.strip().ne("")
    # segments cut from a long recording are identified by their time range;
    # pre-cut clip files (no time range) by their own segment ID
    data["_key"] = np.where(
        data["start_seconds"].isna(),
        "clip|" + data["segment_id"].astype(str),
        data["source_title"].astype(str) + "|" + data["start_seconds"].astype(str) + "|" + data["end_seconds"].astype(str),
    )
    data = (data.sort_values("_reviewed", kind="stable").drop_duplicates("_key", keep="last")
            .drop(columns=["_reviewed", "_key"]))
    if data.empty:
        raise ValueError("No annotation rows found")
    status = data["review_status"].astype("string").str.strip().str.lower()
    label = data["label"].astype("string").str.strip().str.lower()
    speaker = data["speaker_id"].astype("string").str.strip()

    reviewed = status.isin(["keep", "exclude"])
    kept = reviewed & status.eq("keep")
    labelled = kept & label.isin(AZ_LABELS)
    has_speaker = labelled & speaker.notna() & speaker.ne("")
    multi = has_speaker & speaker.map(is_multi_speaker, na_action="ignore").fillna(False).astype(bool)
    usable = has_speaker & ~multi

    clean = data.loc[usable].copy()
    clean["label"] = label[usable]
    clean["speaker_id_original"] = speaker[usable]
    clean["speaker_id"] = [
        normalise_speaker(s, t)
        for s, t in zip(clean["speaker_id_original"], clean["source_title"])
    ]
    clean = clean.sort_values(["source_title", "start_seconds"]).reset_index(drop=True)

    summary = {
        "rows_in_manifests": int(len(data)),
        "reviewed": int(reviewed.sum()),
        "kept_by_annotator": int(kept.sum()),
        "excluded_by_annotator": int((reviewed & status.eq("exclude")).sum()),
        "kept_without_valid_label": int((kept & ~label.isin(AZ_LABELS)).sum()),
        "kept_without_speaker": int((labelled & ~has_speaker).sum()),
        "dropped_multi_speaker": int(multi.sum()),
        "usable_clips": int(len(clean)),
        "usable_by_label": clean["label"].value_counts().reindex(AZ_LABELS, fill_value=0).to_dict(),
        "usable_speakers": int(clean["speaker_id"].nunique()),
        "usable_by_source": clean["source_title"].value_counts().to_dict(),
    }
    return clean, summary


def find_overlaps(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """Return pairs of labelled segments from the same file whose times overlap."""
    pairs = []
    for _, group in frame.groupby("filepath"):
        group = group.sort_values("start_seconds")
        rows = list(group.itertuples())
        for a, b in zip(rows, rows[1:]):
            if b.start_seconds < a.end_seconds:
                pairs.append((a.segment_id, b.segment_id))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", nargs="+", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    inputs = (list(args.inputs) + sorted(ADJUDICATED.glob("*__adjudicated.csv"))
              + sorted(IMPORTED.glob("*.csv")))
    frames = [pd.read_csv(path) for path in inputs if path.exists()]
    print("inputs:", ", ".join(str(p) for p in inputs if p.exists()))
    clean, summary = clean_annotations(frames)
    overlaps = find_overlaps(clean)
    if overlaps:
        raise ValueError(f"Overlapping labelled segments: {overlaps[:5]}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    external = clean["speaker_id"].astype(str).str.startswith("film_")
    clean.loc[~external].to_csv(args.output, index=False, encoding="utf-8")
    if external.any():
        clean.to_csv(FULL_OUTPUT, index=False, encoding="utf-8")
        print(f"Wrote {FULL_OUTPUT} ({int(external.sum())} imported clips; local only, not published)")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
