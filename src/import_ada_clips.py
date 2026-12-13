"""Validate the exported ADA clips and add them to the Azerbaijani manifest.

Input is the folder written by ``extract_ada_clips.py`` (``clips/`` plus
``manifest.csv``). Each clip is checked before it is used:

* the file's SHA-256 matches the export manifest and the WAV can be decoded;
* its length matches the annotated segment (within 0.25 s);
* its label equals the original annotation in ``chunks_with_labels.csv``
  (and in the Label Studio export, when given);
* it is not silent, heavily clipped or mostly non-speech;
* it is not the same audio as another clip of another clip, or of a clip
  already in the Azerbaijani manifest.

Clips that fail a check are excluded and listed with the reason. Nothing
is relabelled. The remaining clips are written as an import manifest whose
``speaker_id`` is ``film_<name>``: the dataset has no speaker IDs, so a film
is the smallest group we can keep entirely on one side of a split.

The audio itself is copied to ``data/raw/azerbaijani/ada_clips/`` (git-ignored,
not redistributed); only IDs, timestamps, labels and checks are committed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import load_audio, load_azerbaijani  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = PROJECT_ROOT / "data/raw/azerbaijani/ada_clips"
OUT_DIR = PROJECT_ROOT / "data/processed/azerbaijani/imported"
OUT_MANIFEST = OUT_DIR / "ada_film_clips.csv"
REPORT = PROJECT_ROOT / "results/ada_validation.json"
REPORT_CSV = PROJECT_ROOT / "results/tables/ada_clip_checks.csv"
LABELS = ["neutral", "happy", "sad", "angry"]
SR = 16000

# quality thresholds (fixed before looking at the results)
MAX_LENGTH_ERROR_S = 0.25
MIN_RMS_DBFS = -45.0
MAX_CLIPPED_FRACTION = 0.01
MIN_SPEECH_FRACTION = 0.30
NEAR_DUPLICATE_CORR = 0.98      # energy-envelope screen
SAME_AUDIO_CORR = 0.90          # waveform confirmation


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def speech_fraction(audio: np.ndarray) -> float:
    import webrtcvad
    vad = webrtcvad.Vad(2)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
    step = int(0.03 * SR) * 2
    frames = [pcm[i:i + step] for i in range(0, len(pcm) - step + 1, step)]
    if not frames:
        return 0.0
    return float(np.mean([vad.is_speech(fr, SR) for fr in frames]))


def quality(path: Path) -> dict:
    raw, rate = sf.read(path, dtype="float32", always_2d=True)
    peak_raw = float(np.abs(raw).max()) if raw.size else 0.0
    clipped = float(np.mean(np.abs(raw) >= 0.999)) if raw.size else 0.0
    audio = load_audio(str(path))  # 16 kHz mono, same loader as the experiments
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    return {
        "decoded_seconds": round(len(raw) / rate, 3),
        "sample_rate": int(rate),
        "channels": int(raw.shape[1]),
        "peak": round(peak_raw, 4),
        "clipped_fraction": round(clipped, 5),
        "rms_dbfs": round(20 * np.log10(rms + 1e-12), 2),
        "speech_fraction": round(speech_fraction(audio), 3),
    }, audio


def envelope(audio: np.ndarray, hop: int = 160) -> np.ndarray:
    n = len(audio) // hop
    env = np.log(np.sqrt((audio[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-5)
    return (env - env.mean()) / (env.std() + 1e-9)


def max_xcorr(a: np.ndarray, b: np.ndarray) -> float:
    """Highest Pearson correlation between the shorter envelope and any
    equally long window of the longer one (10 ms hop), i.e. whether one clip
    is contained in the other."""
    if len(a) < len(b):
        a, b = b, a
    if len(b) < 50:
        return 0.0
    windows = np.lib.stride_tricks.sliding_window_view(a, len(b))
    windows = windows - windows.mean(axis=1, keepdims=True)
    bz = b - b.mean()
    denom = np.linalg.norm(windows, axis=1) * np.linalg.norm(bz) + 1e-9
    return float(np.max(windows @ bz / denom))


def waveform_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak normalised cross-correlation of two waveforms (1.0 = same audio)."""
    from scipy.signal import correlate
    if len(a) < len(b):
        a, b = b, a
    num = np.abs(correlate(a, b, mode="valid", method="fft"))
    energy = np.convolve(a ** 2, np.ones(len(b)), mode="valid")
    return float(np.max(num / (np.sqrt(energy) * np.linalg.norm(b) + 1e-9)))


def find_duplicates(audio: dict[str, np.ndarray], others: dict[str, np.ndarray]) -> tuple[dict[str, str], int]:
    """Map clip id -> id of an earlier duplicate (within the set or vs existing).

    A pair is screened by energy-envelope correlation and confirmed only if
    the waveforms themselves match, so similar-sounding but different
    recordings are not removed. Also returns the number of screened pairs.
    """
    envs = {k: envelope(v) for k, v in audio.items()}
    other_envs = {k: envelope(v) for k, v in others.items()}
    dupes, screened = {}, 0
    ids = sorted(audio)
    for i, a in enumerate(ids):
        candidates = [(b, envs[b], audio[b]) for b in ids[:i] if b not in dupes]
        candidates += [(b, other_envs[b], others[b]) for b in others]
        for b, env, wave in candidates:
            if max_xcorr(envs[a], env) >= NEAR_DUPLICATE_CORR:
                screened += 1
                if waveform_corr(audio[a], wave) >= SAME_AUDIO_CORR:
                    dupes[a] = b
                    break
    return dupes, screened


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("export_dir", type=Path, help="folder with clips/ and manifest.csv")
    parser.add_argument("--chunks", type=Path, required=True, help="chunks_with_labels.csv")
    parser.add_argument("--label-studio", type=Path, help="all_data.csv (optional cross-check)")
    args = parser.parse_args()

    export = pd.read_csv(args.export_dir / "manifest.csv")
    chunks = pd.read_csv(args.chunks)
    truth = {(int(v), int(s)): str(e).strip().lower()
             for v, s, e in zip(chunks["Voice"], chunks["Subindex"], chunks["Emotions"])}
    ls_truth = {}
    if args.label_studio:
        ls = pd.read_csv(args.label_studio)
        for row_idx, value in enumerate(ls["labels"]):
            try:
                for seg_idx, seg in enumerate(json.loads(value)):
                    ls_truth[(row_idx, seg_idx)] = str(seg["labels"][0]).strip().lower()
            except (TypeError, ValueError, KeyError, IndexError):
                continue

    existing = load_azerbaijani(include_ada=False)
    other_audio = {}
    for row in existing.itertuples():
        other_audio[row.segment_id] = load_audio(row.filepath, row.start_seconds, row.end_seconds)

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    rows, waves = [], {}
    for r in export.itertuples():
        path = args.export_dir / "clips" / f"{r.clip_id}.wav"
        key = (int(r.all_data_row), int(r.segment_index))
        rec = {"clip_id": r.clip_id, "film": r.film, "label": r.label, "role": r.role,
               "start": r.start, "end": r.end, "annotated_seconds": r.dur, "reasons": []}
        if not path.exists():
            rec["reasons"].append("file_missing")
            rows.append(rec)
            continue
        rec["sha256_ok"] = sha256(path) == r.sha256
        if not rec["sha256_ok"]:
            rec["reasons"].append("checksum_mismatch")
        rec["label_matches_chunks"] = truth.get(key) == r.label
        if not rec["label_matches_chunks"]:
            rec["reasons"].append("label_mismatch_chunks")
        if ls_truth:
            rec["label_matches_label_studio"] = ls_truth.get(key) == r.label
            if not rec["label_matches_label_studio"]:
                rec["reasons"].append("label_mismatch_label_studio")
        try:
            q, audio = quality(path)
        except Exception as exc:  # unreadable file
            rec["reasons"].append(f"unreadable:{exc}")
            rows.append(rec)
            continue
        rec.update(q)
        if abs(q["decoded_seconds"] - r.dur) > MAX_LENGTH_ERROR_S:
            rec["reasons"].append("length_mismatch")
        if q["rms_dbfs"] < MIN_RMS_DBFS:
            rec["reasons"].append("near_silent")
        if q["clipped_fraction"] > MAX_CLIPPED_FRACTION:
            rec["reasons"].append("clipped")
        if q["speech_fraction"] < MIN_SPEECH_FRACTION:
            rec["reasons"].append("little_speech")
        waves[r.clip_id] = audio
        rows.append(rec)

    dupes, screened = find_duplicates(waves, other_audio)
    for rec in rows:
        if rec["clip_id"] in dupes:
            rec["reasons"].append(f"duplicate_of:{dupes[rec['clip_id']]}")
        rec["status"] = "excluded" if rec["reasons"] else "ok"
        rec["reasons"] = ";".join(rec["reasons"])
    checks = pd.DataFrame(rows)
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    checks.to_csv(REPORT_CSV, index=False)

    ok = checks[checks["status"] == "ok"]
    for clip_id in ok["clip_id"]:
        shutil.copy2(args.export_dir / "clips" / f"{clip_id}.wav", AUDIO_DIR / f"{clip_id}.wav")
    src = export.set_index("clip_id").loc[ok["clip_id"]].reset_index()
    out = pd.DataFrame({
        "segment_id": src["clip_id"],
        "filepath": [f"data/raw/azerbaijani/ada_clips/{c}.wav" for c in src["clip_id"]],
        "start_seconds": np.nan,
        "end_seconds": np.nan,
        "duration_seconds": src["dur"],
        "source_title": src["film"],
        "language": "azerbaijani",
        "speaker_id": "film_" + src["film_key"],
        "label_annotator_1": "",
        "label_annotator_2": "",
        "label": src["label"],
        "review_status": "keep",
        "notes": [f"ADA dataset (Mammadli et al.), Label Studio row {a}, segment {s}, "
                  f"{st:.2f}-{en:.2f} s of the source recording"
                  for a, s, st, en in zip(src["all_data_row"], src["segment_index"], src["start"], src["end"])],
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_MANIFEST, index=False)

    summary = {
        "exported_clips": int(len(export)),
        "accepted": int(len(ok)),
        "excluded": int((checks["status"] == "excluded").sum()),
        "exclusion_reasons": (checks.loc[checks["status"] == "excluded", "reasons"]
                              .str.split(";").explode().str.split(":").str[0].value_counts().to_dict()),
        "accepted_by_label": ok["label"].value_counts().reindex(LABELS, fill_value=0).to_dict(),
        "accepted_by_film": ok.groupby(["film", "label"]).size().unstack(fill_value=0).to_dict("index"),
        "films": int(ok["film"].nunique()),
        "sample_rates": checks["sample_rate"].dropna().astype(int).value_counts().to_dict(),
        "channels": checks["channels"].dropna().astype(int).value_counts().to_dict(),
        "seconds": {k: round(float(v), 3) for k, v in ok["decoded_seconds"].describe().items()},
        "rms_dbfs": {k: round(float(v), 2) for k, v in ok["rms_dbfs"].describe().items()},
        "speech_fraction": {k: round(float(v), 3) for k, v in ok["speech_fraction"].describe().items()},
        "thresholds": {"max_length_error_s": MAX_LENGTH_ERROR_S, "min_rms_dbfs": MIN_RMS_DBFS,
                       "max_clipped_fraction": MAX_CLIPPED_FRACTION, "min_speech_fraction": MIN_SPEECH_FRACTION,
                       "near_duplicate_envelope_corr": NEAR_DUPLICATE_CORR,
                       "same_audio_waveform_corr": SAME_AUDIO_CORR},
        "existing_az_clips_compared": len(other_audio),
        "duplicate_candidate_pairs_screened": screened,
    }
    REPORT.write_text(json.dumps(summary, indent=2, default=int))
    print(json.dumps(summary, indent=2, default=int))
    print(f"Wrote {OUT_MANIFEST}, {REPORT_CSV}, {REPORT}")


if __name__ == "__main__":
    main()
