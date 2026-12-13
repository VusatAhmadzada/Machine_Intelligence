"""Import an external Label Studio annotation export into the project's manifest format.

Written for the Azerbaijani speech-emotion data of Mammadli, Huseynova, Majid
and Rustamov (ADA University), annotated in Label Studio and exported as CSV
files (for example ``all_data.csv`` or ``project-4-at-...csv``). Use it only
once the dataset owners have given written permission to reuse the audio and
labels; record that permission in ``data/DATASET_RIGHTS.md``.

What it does
  * reads one or more Label Studio CSV exports (columns ``audio``, ``labels``,
    and optionally ``audio_wavs`` and ``name of csv``);
  * finds each long recording in ``--audio-dir`` by file name;
  * writes one manifest row per labelled time range, keeping the original
    timestamps (no audio is cut or copied);
  * normalises label spellings (``surprisurprised`` -> ``surprised``) and keeps
    the original label text;
  * uses the source recording (film/series, with "part N" removed) as the
    grouping key, because the export has no speaker IDs. All experiments then
    keep whole films out of training, which is stricter than a speaker split.

    python src/import_label_studio.py --csv exports/all_data.csv --audio-dir data/raw/azerbaijani/acers
    python src/prepare_azerbaijani.py      # merges the imported rows
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PureWindowsPath
import re
from urllib.parse import unquote

import pandas as pd

OUTPUT = Path("data/processed/azerbaijani/imported/label_studio_import.csv")
LABEL_FIXES = {"surprisurprised": "surprised", "surprise": "surprised", "fearful": "fear", "anger": "angry"}


def clean_label(raw: str) -> str:
    label = str(raw).strip().lower()
    return LABEL_FIXES.get(label, label)


def recording_name(row: pd.Series) -> list[str]:
    """Candidate audio file names for one export row, most specific first."""
    names = []
    for column in ["audio_wavs", "audio"]:
        value = str(row.get(column, "") or "")
        if not value or value == "nan":
            continue
        base = PureWindowsPath(unquote(value)).name if "\\" in value else Path(unquote(value)).name
        names.append(base)
        # Label Studio uploads are stored as <8-hex-hash>-<original name>
        stripped = re.sub(r"^[0-9a-f]{8}-", "", base)
        if stripped != base:
            names.append(stripped)
    title = str(row.get("name of csv", "") or "")
    if title and title != "nan":
        names.append(f"{title}.wav")
    return names


def film_key(title: str) -> str:
    """Group key: the film or series, without 'part N', '(N)' or trailing numbers."""
    text = str(title).lower()
    text = re.sub(r"\.wav$", "", text)
    text = re.sub(r"\b(part|hisse)\s*\d+", "", text)
    text = re.sub(r"\(\d+\)", "", text)
    text = re.sub(r"[\s_\-]*\d+$", "", text.strip())
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "unknown"


def import_exports(csv_paths: list[Path], audio_dir: Path, project_root: Path) -> tuple[pd.DataFrame, dict]:
    available = {p.name.lower(): p for p in audio_dir.rglob("*.wav")} if audio_dir.exists() else {}
    rows, missing, skipped_multi = [], set(), 0
    for csv_path in csv_paths:
        export = pd.read_csv(csv_path)
        if "labels" not in export.columns:
            raise ValueError(f"{csv_path} has no 'labels' column; is it a Label Studio CSV export?")
        for _, task in export.iterrows():
            candidates = recording_name(task)
            audio = next((available[n.lower()] for n in candidates if n.lower() in available), None)
            title = str(task.get("name of csv") or (candidates[-1] if candidates else "unknown"))
            if audio is None:
                missing.add(candidates[0] if candidates else "?")
                continue
            try:
                regions = json.loads(task["labels"])
            except (TypeError, json.JSONDecodeError):
                continue
            for k, region in enumerate(regions):
                labels = region.get("labels", [])
                if len(labels) != 1:
                    skipped_multi += 1
                    continue
                start, end = float(region["start"]), float(region["end"])
                if end <= start:
                    continue
                rows.append({
                    "segment_id": f"ls_{film_key(title)}_{task.get('id', 'x')}_{k:04d}",
                    "filepath": _relative(audio, project_root),
                    "start_seconds": round(start, 3),
                    "end_seconds": round(end, 3),
                    "duration_seconds": round(end - start, 3),
                    "source_title": title,
                    "language": "azerbaijani",
                    # no speaker IDs in the export: group by film (stricter than speaker)
                    "speaker_id": f"film_{film_key(title)}",
                    "label_annotator_1": str(labels[0]).strip(),
                    "label_annotator_2": "",
                    "label": clean_label(labels[0]),
                    "review_status": "keep",
                    "notes": f"imported from Label Studio export {csv_path.name}, annotator {task.get('annotator', '?')}",
                })
    frame = pd.DataFrame(rows)
    summary = {
        "segments": int(len(frame)),
        "recordings_found": int(frame["filepath"].nunique()) if len(frame) else 0,
        "recordings_missing": sorted(missing),
        "regions_with_multiple_labels_skipped": skipped_multi,
        "labels": frame["label"].value_counts().to_dict() if len(frame) else {},
        "groups": frame["speaker_id"].value_counts().to_dict() if len(frame) else {},
    }
    return frame, summary


def _relative(path: Path, root: Path) -> str:
    """Path relative to the project root when possible (portable), else absolute."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", nargs="+", type=Path, required=True, help="Label Studio CSV export(s)")
    parser.add_argument("--audio-dir", type=Path, required=True, help="folder with the long source recordings")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame, summary = import_exports(args.csv, args.audio_dir, Path(__file__).resolve().parents[1])
    for key, value in summary.items():
        print(f"{key}: {value}")
    if frame.empty:
        raise SystemExit("Nothing imported: check --audio-dir and the recording names listed above.")
    frame.to_csv(args.output, index=False)
    print(f"Wrote {len(frame)} segments to {args.output}. Next: python src/prepare_azerbaijani.py")


if __name__ == "__main__":
    main()
