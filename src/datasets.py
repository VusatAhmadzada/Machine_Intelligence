"""Load the English (RAVDESS) and Azerbaijani (film) clip tables and their audio."""
from __future__ import annotations

from pathlib import Path, PureWindowsPath
import re

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from ravdess import parse_ravdess_filename

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16000

# Emotions annotated in both languages. "sad" has only 3 Azerbaijani clips from
# 2 speakers, so it cannot be evaluated there; experiments that involve
# Azerbaijani use the three classes below.
SHARED_LABELS = ["neutral", "happy", "angry"]
ENGLISH4_LABELS = ["neutral", "happy", "sad", "angry"]
RAVDESS8_LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

# Byte-identical files in the public RAVDESS release (same actor, same class).
# Only the first copy is kept so the clip is not counted twice.
RAVDESS_DUPLICATES = {"03-01-03-01-02-02-07.wav"}

# Public manifest: the project's own annotations only (in the repository).
DEFAULT_AZ_MANIFEST = PROJECT_ROOT / "data/processed/azerbaijani/azerbaijani_labels_clean.csv"
# Local manifest with the ADA film clips added. Their labels are not published,
# so this file is git-ignored and created by prepare_azerbaijani.py after
# import_ada_clips.py has been run.
FULL_AZ_MANIFEST = PROJECT_ROOT / "data/processed/azerbaijani/azerbaijani_labels_clean_with_ada.csv"
DEFAULT_RAVDESS_DIR = PROJECT_ROOT / "data/raw/ravdess"


def load_english(root: Path = DEFAULT_RAVDESS_DIR, labels: list[str] | None = None) -> pd.DataFrame:
    records = []
    for wav in sorted(Path(root).rglob("*.wav")):
        if wav.name in RAVDESS_DUPLICATES:
            continue
        record = parse_ravdess_filename(wav)
        if record:
            records.append(record)
    if not records:
        raise FileNotFoundError(
            f"No RAVDESS files under {root}. Run `git lfs pull` first."
        )
    frame = pd.DataFrame(records)
    frame["clip_id"] = frame["filepath"].map(lambda p: "en_" + Path(p).stem)
    frame["start_seconds"] = np.nan
    frame["end_seconds"] = np.nan
    frame["gender"] = frame["speaker_id"].map(lambda s: "male" if int(s[-2:]) % 2 else "female")
    if labels is not None:
        frame = frame[frame["label"].isin(labels)]
    return frame.reset_index(drop=True)


def resolve_manifest_filepath(
    value: str,
    manifest_path: Path,
    language: str,
    project_root: Path | None = None,
) -> str:
    # Paths written on Windows (C:\...\movie.wav) are reduced to the file name.
    if "\\" in value or (len(value) > 1 and value[1] == ":"):
        value = PureWindowsPath(value).name
    audio_path = Path(value)
    if audio_path.is_absolute():
        if audio_path.exists():
            return str(audio_path)
        audio_path = Path(audio_path.name)

    manifest_relative_path = manifest_path.parent / audio_path
    root = project_root or PROJECT_ROOT
    if manifest_relative_path.exists():
        return str(manifest_relative_path)
    if audio_path.name != str(audio_path):
        # a relative path with folders: try it from the project root too
        if (root / audio_path).exists():
            return str(root / audio_path)
        return str(manifest_relative_path)

    source_relative_path = (
        root / "data" / "raw" / language / "source" / audio_path.name
    )
    if source_relative_path.exists():
        return str(source_relative_path)
    return str(manifest_relative_path)


def film_group(title: str) -> str:
    text = re.sub(r"\(.*?\)", "", str(title).lower())
    return "film_" + re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def load_azerbaijani(manifest: Path | None = None, labels: list[str] | None = None,
                     include_ada: bool = True) -> pd.DataFrame:
    """Load the clean Azerbaijani manifest.

    By default this is the local manifest that includes the ADA film clips
    (``speaker_id`` starting with ``film_``). Neither their labels nor their
    audio are in the repository; see docs/ADA_DATASET.md.
    ``include_ada=False`` loads the project's own annotations only.
    """
    if manifest is None:
        if include_ada and not FULL_AZ_MANIFEST.exists():
            raise FileNotFoundError(
                f"{FULL_AZ_MANIFEST.name} not found. The ADA clips and labels are not published: run "
                "`python src/import_ada_clips.py ...` and `python src/prepare_azerbaijani.py` with the team's "
                "private files (docs/ADA_DATASET.md), or call load_azerbaijani(include_ada=False)."
            )
        manifest = FULL_AZ_MANIFEST if include_ada else DEFAULT_AZ_MANIFEST
    manifest = Path(manifest)
    if not manifest.exists():
        raise FileNotFoundError(
            f"{manifest} not found. Run `python src/prepare_azerbaijani.py` first."
        )
    frame = pd.read_csv(manifest)
    frame["filepath"] = frame["filepath"].map(
        lambda v: resolve_manifest_filepath(str(v), manifest, "azerbaijani", PROJECT_ROOT)
    )
    frame["language"] = "azerbaijani"
    frame["clip_id"] = "az_" + frame["segment_id"].astype(str)
    # Evaluation group = film. The ADA clips have no speaker IDs and actors can
    # appear in several scenes, so the whole film is held out together; the
    # Qaynana clips (which do have speaker IDs) are grouped the same way.
    frame["group_id"] = frame["source_title"].map(film_group)
    is_ada = frame["speaker_id"].astype(str).str.startswith("film_")
    if not include_ada:
        frame = frame[~is_ada]
    else:
        missing = [p for p in frame.loc[is_ada, "filepath"] if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} ADA clip files are missing (e.g. {missing[0]}). The ADA audio is not "
                "redistributed: put the clips in data/raw/azerbaijani/ada_clips/ (docs/ADA_DATASET.md) "
                "or call load_azerbaijani(include_ada=False)."
            )
    if labels is not None:
        frame = frame[frame["label"].isin(labels)]
    return frame.reset_index(drop=True)


def load_audio(filepath: str, start: float | None = None, end: float | None = None,
               sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read a whole file or a time range as 16 kHz mono float32."""
    with sf.SoundFile(filepath) as source:
        rate = source.samplerate
        if start is not None and end is not None and not (np.isnan(start) or np.isnan(end)):
            source.seek(int(round(start * rate)))
            frames = int(round((end - start) * rate))
        else:
            frames = -1
        audio = source.read(frames, dtype="float32", always_2d=True).mean(axis=1)
    if rate != sample_rate:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=sample_rate, res_type="soxr_hq")
    return audio.astype(np.float32)


def trim_silence(audio: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed if trimmed.size >= int(0.05 * SAMPLE_RATE) else audio


def load_clip(row: pd.Series) -> np.ndarray:
    return trim_silence(load_audio(row["filepath"], row.get("start_seconds"), row.get("end_seconds")))


def load_waveforms(frame: pd.DataFrame, cache: Path | None = None) -> dict[str, np.ndarray]:
    """Load every clip once; optionally cache to an .npz keyed by clip_id."""
    if cache is not None and Path(cache).exists():
        stored = np.load(cache, allow_pickle=False)
        if set(frame["clip_id"]).issubset(stored.files):
            return {cid: stored[cid] for cid in frame["clip_id"]}
    waves = {row["clip_id"]: load_clip(row) for _, row in frame.iterrows()}
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **waves)
    return waves


def speaker_folds(frame: pd.DataFrame, n_folds: int) -> np.ndarray:
    """Deterministic speaker-grouped fold index for each row.

    Speakers are sorted and dealt round-robin (separately by gender when the
    column exists), so every fold has a similar gender mix and no speaker is
    in more than one fold.
    """
    fold_of = {}
    groups = [frame] if "gender" not in frame else [g for _, g in frame.groupby("gender")]
    offset = 0
    for group in groups:
        for i, spk in enumerate(sorted(group["speaker_id"].unique())):
            fold_of[spk] = (i + offset) % n_folds
        offset += len(group["speaker_id"].unique())
    return frame["speaker_id"].map(fold_of).to_numpy()
