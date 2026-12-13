"""Check both datasets and write results/data_report.json and results/data_report.md.

Checks: file integrity, sample rates, durations, clipping, level, exact
duplicates, label and speaker distributions, overlapping segments,
speaker-independence of every split used in the experiments, and the
annotation-quality notes recorded by the annotator.

    python src/validate_data.py
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from datasets import (
    ENGLISH4_LABELS, PROJECT_ROOT, RAVDESS_DUPLICATES, SHARED_LABELS,
    load_azerbaijani, load_english, speaker_folds,
)
from prepare_azerbaijani import AZ_LABELS, find_overlaps

RESULTS = PROJECT_ROOT / "results"
AZ_DIR = PROJECT_ROOT / "data/processed/azerbaijani"
FLAG_WORDS = ["sing", "musical", "music", "thunder", "noise", "panick"]


def level_stats(waves: list[np.ndarray]) -> dict:
    rms_db = [20 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-9) for w in waves]
    peak = [float(np.max(np.abs(w))) for w in waves]
    clipped = [float(np.mean(np.abs(w) >= 0.999)) for w in waves]
    return {
        "rms_dbfs_median": float(np.median(rms_db)),
        "rms_dbfs_p10_p90": [float(np.percentile(rms_db, 10)), float(np.percentile(rms_db, 90))],
        "peak_median": float(np.median(peak)),
        "clips_with_clipping_over_0.1pct": int(sum(c > 0.001 for c in clipped)),
    }


def english_report() -> dict:
    root = PROJECT_ROOT / "data/raw/ravdess"
    files = sorted(root.rglob("*.wav"))
    rates, channels, hashes = Counter(), Counter(), {}
    duplicates = []
    for path in files:
        info = sf.info(path)
        rates[info.samplerate] += 1
        channels[info.channels] += 1
        data, _ = sf.read(path, dtype="int16")
        digest = hashlib.md5(data.tobytes()).hexdigest()
        if digest in hashes:
            duplicates.append([hashes[digest].name, path.name])
        hashes[digest] = path
    frame = load_english()
    waves = np.load(RESULTS / "cache/waves_en.npz") if (RESULTS / "cache/waves_en.npz").exists() else None
    report = {
        "files_on_disk": len(files),
        "clips_used": int(len(frame)),
        "exact_duplicates_found": duplicates,
        "duplicates_removed": sorted(RAVDESS_DUPLICATES),
        "sample_rates": dict(rates),
        "channels": dict(channels),
        "speakers": int(frame["speaker_id"].nunique()),
        "gender": frame.groupby("gender")["speaker_id"].nunique().to_dict(),
        "labels": frame["label"].value_counts().to_dict(),
        "sentences": int(frame["statement"].nunique()),
        "duration_seconds": {k: round(float(v), 2) for k, v in
                             pd.Series([sf.info(p).duration for p in frame["filepath"]]).describe()[["min", "50%", "max"]].items()},
        "license": "CC BY-NC-SA 4.0 (Livingstone & Russo, 2018)",
    }
    if waves is not None:
        report["trimmed_audio_levels"] = level_stats([waves[c] for c in frame["clip_id"]])
    return report


def azerbaijani_report() -> dict:
    films = {}
    for path in sorted((PROJECT_ROOT / "data/raw/azerbaijani/source").glob("*.wav")):
        info = sf.info(path)
        films[path.name] = {"minutes": round(info.duration / 60, 1), "sample_rate": info.samplerate,
                            "channels": info.channels}
    manifests = {}
    for path in sorted(AZ_DIR.glob("*_all_annotation_manifest.csv")):
        m = pd.read_csv(path)
        status = m["review_status"].astype("string").fillna("").str.strip()
        manifests[path.name] = {
            "candidates": int(len(m)),
            "reviewed": int(status.ne("").sum()),
            "kept": int(status.eq("keep").sum()),
            "excluded": int(status.eq("exclude").sum()),
            "overlapping_candidates": int((m.sort_values("start_seconds")["start_seconds"].to_numpy()[1:]
                                           < m.sort_values("start_seconds")["end_seconds"].to_numpy()[:-1]).sum()),
            "candidates_1_to_10_s": int(m["duration_seconds"].between(1, 10).sum()),
        }
    clean = load_azerbaijani()
    reviewed = pd.read_csv(AZ_DIR / "qaynana_all_annotation_manifest.csv")
    reviewed = reviewed[reviewed["review_status"].astype("string").fillna("").str.strip().ne("")]
    short = reviewed["duration_seconds"] < 1.0
    keep = reviewed["review_status"].eq("keep")
    flagged = clean[clean["notes"].astype(str).str.lower().str.contains("|".join(FLAG_WORDS))]
    waves = np.load(RESULTS / "cache/waves_az.npz") if (RESULTS / "cache/waves_az.npz").exists() else None
    report = {
        "source_films_on_disk": films,
        "candidate_manifests": manifests,
        "usable_clips": int(len(clean)),
        "labels": clean["label"].value_counts().reindex(AZ_LABELS, fill_value=0).to_dict(),
        "films": clean["group_id"].nunique(),
        "label_by_film": clean.groupby(["group_id", "label"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "qaynana_speakers": clean.loc[~clean["speaker_id"].str.startswith("film_"), "speaker_id"].value_counts().to_dict(),
        "ada_clips": int(clean["speaker_id"].str.startswith("film_").sum()),
        "ada_validation": json.loads((RESULTS / "ada_validation.json").read_text())
        if (RESULTS / "ada_validation.json").exists() else None,
        "annotators": "Qaynana: 1 (project team); ADA clips: labels from the original ADA annotation (not re-annotated)",
        "segment_seconds": {k: round(float(v), 2) for k, v in clean["duration_seconds"].describe()[["min", "50%", "max"]].items()},
        "overlapping_labelled_segments": find_overlaps(clean),
        "keep_rate_of_reviewed": round(float(keep.mean()), 3),
        "keep_rate_under_1s": round(float(keep[short].mean()), 3) if short.any() else None,
        "keep_rate_1s_and_longer": round(float(keep[~short].mean()), 3),
        "notes_worth_checking": flagged[["segment_id", "speaker_id_original", "label", "notes"]].to_dict(orient="records"),
        "permission": "Qaynana: redistribution for this project confirmed by the repository maintainer. ADA clips: "
                      "reuse for this project only, with the dataset creators' permission; audio not committed "
                      "(data/DATASET_RIGHTS.md). Neither is an open licence.",
    }
    if waves is not None:
        report["trimmed_audio_levels"] = level_stats([waves[c] for c in clean["clip_id"]])
    return report


def split_checks() -> dict:
    en = load_english(labels=ENGLISH4_LABELS)
    folds = speaker_folds(en, 6)
    per_fold = pd.DataFrame({"fold": folds, "speaker": en["speaker_id"], "gender": en["gender"]})
    leaks = int((per_fold.groupby("speaker")["fold"].nunique() > 1).sum())
    az = load_azerbaijani(labels=ENGLISH4_LABELS)
    shared_speakers = set(en["speaker_id"]) & set(az["speaker_id"])
    shared_clips = set(en["clip_id"]) & set(az["clip_id"])
    ada = az[az["speaker_id"].str.startswith("film_")]
    other = az[~az["speaker_id"].str.startswith("film_")]
    return {
        "english_folds": per_fold.groupby("fold").agg(speakers=("speaker", "nunique"), clips=("speaker", "size"),
                                                      female=("gender", lambda g: int((g == "female").sum()))).to_dict(orient="index"),
        "english_speakers_in_more_than_one_fold": leaks,
        "azerbaijani_protocol": "leave-one-film-out; each film is one fold by construction, so no speaker, scene "
                                "or recording appears on both sides of a split",
        "azerbaijani_films": int(az["group_id"].nunique()),
        "films_in_both_ada_and_project_annotations": sorted(set(ada["group_id"]) & set(other["group_id"])),
        "speakers_shared_between_languages": sorted(shared_speakers),
        "clips_shared_between_languages": sorted(shared_clips),
        "shared_emotion_categories": ENGLISH4_LABELS,
        "note": "The four project emotions are available in both languages. RAVDESS-only classes are excluded "
                "from comparisons that involve Azerbaijani; 3-class runs (without sad) are kept as a reference.",
    }


def to_markdown(report: dict) -> str:
    en, az, sp = report["english"], report["azerbaijani"], report["splits"]
    lines = ["# Data validation report", "", "Generated by `python src/validate_data.py`.", "", "## English (RAVDESS)", ""]
    lines += [f"- Files on disk: {en['files_on_disk']}; clips used: {en['clips_used']} "
              f"(exact duplicate removed: {', '.join(en['duplicates_removed'])})",
              f"- Speakers: {en['speakers']} ({en['gender']}); sentences: {en['sentences']}",
              f"- Sample rates: {en['sample_rates']}; channels: {en['channels']}",
              f"- Duration (s): {en['duration_seconds']}",
              f"- Labels: {en['labels']}", f"- Licence: {en['license']}"]
    if "trimmed_audio_levels" in en:
        lines.append(f"- Levels after silence trimming: {en['trimmed_audio_levels']}")
    lines += ["", "## Azerbaijani (film audio)", ""]
    for film, info in az["source_films_on_disk"].items():
        lines.append(f"- {film}: {info['minutes']} min, {info['sample_rate']} Hz, {info['channels']} channels")
    for name, info in az["candidate_manifests"].items():
        lines.append(f"- {name}: {info}")
    lines += [f"- Usable labelled clips: {az['usable_clips']} — {az['labels']}",
              f"- Films: {az['films']}; clips per film and label: {az['label_by_film']}",
              f"- ADA film clips: {az['ada_clips']} (no speaker IDs); Qaynana speakers: {az['qaynana_speakers']}",
              f"- Annotators: {az['annotators']}",
              f"- Segment length (s): {az['segment_seconds']}",
              f"- Overlapping labelled segments: {az['overlapping_labelled_segments'] or 'none'}",
              f"- Keep rate of reviewed candidates: {az['keep_rate_of_reviewed']} "
              f"(under 1 s: {az['keep_rate_under_1s']}, 1 s or longer: {az['keep_rate_1s_and_longer']})"]
    if "trimmed_audio_levels" in az:
        lines.append(f"- Levels after silence trimming: {az['trimmed_audio_levels']}")
    if az.get("ada_validation"):
        v = az["ada_validation"]
        lines += [f"- ADA clip checks: {v['exported_clips']} exported, {v['accepted']} accepted, {v['excluded']} excluded "
                  f"({v['exclusion_reasons']}); per-clip results in results/tables/ada_clip_checks.csv (local only, not published)"]
    lines += ["", "Annotator notes worth a second listen (labels unchanged):", ""]
    for row in az["notes_worth_checking"]:
        lines.append(f"- {row['segment_id']} · {row['speaker_id_original']} · {row['label']} · {row['notes']}")
    lines += ["", "## Splits and leakage", "",
              f"- English: 6 folds, speakers in more than one fold: {sp['english_speakers_in_more_than_one_fold']}",
              f"- English fold sizes: {sp['english_folds']}",
              f"- Azerbaijani: {sp['azerbaijani_protocol']} ({sp['azerbaijani_films']} films)",
              f"- Films in both the ADA clips and the project's own annotations: "
              f"{sp['films_in_both_ada_and_project_annotations'] or 'none'}",
              f"- Speakers shared between languages: {sp['speakers_shared_between_languages'] or 'none'}",
              f"- Shared emotion categories: {sp['shared_emotion_categories']}. {sp['note']}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    report = {"english": english_report(), "azerbaijani": azerbaijani_report(), "splits": split_checks()}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_report.json").write_text(json.dumps(report, indent=2, default=str))
    (RESULTS / "data_report.md").write_text(to_markdown(report))
    print(to_markdown(report))


if __name__ == "__main__":
    main()
