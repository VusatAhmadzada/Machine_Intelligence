"""Tests for data preparation, features, evaluation, models, inference and annotation tools.

All tests use small synthetic data so they run in seconds without the
datasets. Tests that need the real audio are skipped when it is missing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_agreement import adjudicate, agreement  # noqa: E402
from datasets import RAVDESS_DUPLICATES, load_english, speaker_folds  # noqa: E402
from evaluation import add_noise, classification_metrics, speaker_bootstrap_ci  # noqa: E402
from features import feature_vector, log_mel, mfcc_stats, prosody_stats  # noqa: E402
from make_annotation_batches import make_batches  # noqa: E402
from models import CNNClassifier, _windows, fit_classical  # noqa: E402
from prepare_azerbaijani import clean_annotations, find_overlaps, normalise_speaker  # noqa: E402
from run_experiments import corpus_standardise, inner_validation_split  # noqa: E402
from datasets import resolve_manifest_filepath  # noqa: E402

SR = 16000


def tone(freq=220.0, seconds=1.5, amp=0.2, noise=0.01, seed=0):
    t = np.arange(int(SR * seconds)) / SR
    rng = np.random.default_rng(seed)
    return (amp * np.sin(2 * np.pi * freq * t) + noise * rng.standard_normal(t.size)).astype(np.float32)


# --- data preparation -------------------------------------------------------

def annotation_frame(rows):
    base = {"segment_id": "", "filepath": "film.wav", "start_seconds": 0.0, "end_seconds": 1.0,
            "duration_seconds": 1.0, "source_title": "Film (1978)", "language": "azerbaijani",
            "speaker_id": "", "label": "", "review_status": "", "notes": ""}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_clean_annotations_keeps_only_single_speaker_reviewed_labels():
    frame = annotation_frame([
        {"segment_id": "a", "speaker_id": "Ilqar_(friend-of-Ayaz)", "label": "happy", "review_status": "keep", "start_seconds": 0, "end_seconds": 1},
        {"segment_id": "b", "speaker_id": "Ilqar_(friend_of_Ayaz)", "label": "angry", "review_status": "keep", "start_seconds": 2, "end_seconds": 3},
        {"segment_id": "c", "speaker_id": "A, B", "label": "happy", "review_status": "keep", "start_seconds": 4, "end_seconds": 5},
        {"segment_id": "d", "speaker_id": "", "label": "", "review_status": "exclude", "start_seconds": 6, "end_seconds": 7},
        {"segment_id": "e", "speaker_id": "", "label": "", "review_status": "", "start_seconds": 8, "end_seconds": 9},
    ])
    clean, summary = clean_annotations([frame])
    assert list(clean["segment_id"]) == ["a", "b"]
    assert clean["speaker_id"].nunique() == 1  # spelling variants merged
    assert summary["dropped_multi_speaker"] == 1
    assert summary["reviewed"] == 4


def test_reviewed_copy_replaces_unreviewed_copy_of_same_segment():
    unreviewed = annotation_frame([{"segment_id": "x1", "start_seconds": 1, "end_seconds": 2}])
    reviewed = annotation_frame([{"segment_id": "x1", "start_seconds": 1, "end_seconds": 2, "speaker_id": "s",
                                  "label": "neutral", "review_status": "keep"}])
    clean, _ = clean_annotations([unreviewed, reviewed])
    assert len(clean) == 1 and clean.iloc[0]["label"] == "neutral"


def test_normalise_speaker_prefixes_film_and_unifies_separators():
    assert normalise_speaker("Cennet_(mother-in-law)", "Qaynana (1978)") == "qaynana_1978__cennet_(mother_in_law)"


def test_find_overlaps_detects_overlapping_segments():
    frame = annotation_frame([
        {"segment_id": "a", "start_seconds": 0.0, "end_seconds": 2.0},
        {"segment_id": "b", "start_seconds": 1.5, "end_seconds": 3.0},
        {"segment_id": "c", "start_seconds": 4.0, "end_seconds": 5.0},
    ])
    assert find_overlaps(frame) == [("a", "b")]


def test_resolve_windows_path_on_any_os(tmp_path):
    source = tmp_path / "data" / "raw" / "azerbaijani" / "source"
    source.mkdir(parents=True)
    (source / "Ogey_ana_1958.wav").touch()
    manifest = tmp_path / "data" / "processed" / "azerbaijani" / "m.csv"
    manifest.parent.mkdir(parents=True)
    resolved = resolve_manifest_filepath(
        r"C:\Users\someone\Machine_Intelligence\data\raw\azerbaijani\source\Ogey_ana_1958.wav",
        manifest, "azerbaijani", project_root=tmp_path)
    assert Path(resolved) == source / "Ogey_ana_1958.wav"


def test_load_english_skips_known_duplicate(tmp_path):
    actor = tmp_path / "Actor_07"
    actor.mkdir()
    for name in ["03-01-03-01-02-01-07.wav", *RAVDESS_DUPLICATES, "03-01-01-01-01-01-07.wav"]:
        (actor / name).touch()
    frame = load_english(tmp_path)
    assert len(frame) == 2
    assert not frame["filepath"].str.endswith(next(iter(RAVDESS_DUPLICATES))).any()


def test_speaker_folds_are_disjoint_and_gender_balanced():
    speakers = [f"actor_{i:02d}" for i in range(1, 25)]
    frame = pd.DataFrame({
        "speaker_id": np.repeat(speakers, 5),
        "gender": np.repeat(["male" if i % 2 else "female" for i in range(1, 25)], 5),
    })
    folds = speaker_folds(frame, 6)
    assert (frame.assign(f=folds).groupby("speaker_id")["f"].nunique() == 1).all()
    per_fold = frame.assign(f=folds).drop_duplicates("speaker_id").groupby("f")["gender"].value_counts().unstack()
    assert (per_fold == 2).all().all()


# --- features ---------------------------------------------------------------

def test_feature_sets_have_fixed_length_and_are_finite():
    for audio in [tone(), tone(seconds=0.3), np.zeros(SR, dtype=np.float32) + 1e-4]:
        assert mfcc_stats(audio).shape == (160,)
        assert prosody_stats(audio).shape == (20,)
        vec = feature_vector(audio, "mfcc_prosody")
        assert vec.shape == (180,) and np.isfinite(vec).all()


def test_prosody_tracks_pitch():
    low, high = prosody_stats(tone(150)), prosody_stats(tone(300))
    assert high[0] - low[0] == pytest.approx(12.0, abs=1.0)  # one octave = 12 semitones


def test_log_mel_shape():
    assert log_mel(tone(seconds=1.0)).shape == (64, 101)


def test_unknown_feature_set_raises():
    with pytest.raises(ValueError):
        feature_vector(tone(), "nope")


# --- evaluation -------------------------------------------------------------

def test_classification_metrics_values():
    y = ["a", "a", "b", "b"]
    p = ["a", "b", "b", "b"]
    m = classification_metrics(y, p, ["a", "b"])
    assert m["accuracy"] == 0.75
    assert m["per_class"]["a"]["recall"] == 0.5
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]
    assert 0 < m["macro_f1"] < 1


def test_speaker_bootstrap_ci_is_ordered_and_bounded():
    rng = np.random.default_rng(0)
    y = rng.choice(["a", "b"], 60)
    p = np.where(rng.random(60) < 0.8, y, rng.choice(["a", "b"], 60))
    ci = speaker_bootstrap_ci(y, p, np.repeat(np.arange(6), 10), ["a", "b"], n_boot=200)
    lo, hi = ci["macro_f1_ci95"]
    assert 0 <= lo <= hi <= 1


def test_add_noise_reaches_requested_snr():
    rng = np.random.default_rng(0)
    clean = tone(amp=0.1, noise=0.0)
    noise = rng.standard_normal(SR * 3).astype(np.float32)
    mixed = add_noise(clean, noise, 10.0, rng)
    snr = 10 * np.log10(np.mean(clean ** 2) / np.mean((mixed - clean) ** 2))
    assert snr == pytest.approx(10.0, abs=0.2)


# --- models -----------------------------------------------------------------

def separable(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(["neutral", "happy", "angry"], n // 3)
    x = rng.standard_normal((n, 5)) + np.array([{"neutral": 0, "happy": 3, "angry": 6}[v] for v in y])[:, None]
    groups = np.tile(np.arange(6), n // 6)
    return x, y, groups


@pytest.mark.parametrize("name", ["logreg", "svm", "random_forest"])
def test_classical_models_learn_separable_data(name):
    x, y, g = separable()
    model, params, seconds = fit_classical(name, x, y, g, tune=True)
    assert (model.predict(x) == y).mean() > 0.9
    proba = model.predict_proba(x)
    assert np.allclose(proba.sum(1), 1)


def test_fixed_params_used_when_too_few_speakers():
    x, y, _ = separable()
    _, params, _ = fit_classical("logreg", x, y, np.zeros(len(y)), tune=True)
    assert params == {"clf__C": 0.1}


def test_cnn_trains_and_outputs_probabilities():
    rng = np.random.default_rng(0)
    labels = ["neutral", "angry"]
    specs = [rng.standard_normal((64, rng.integers(80, 350))).astype(np.float32) + (2 if i % 2 else 0)
             for i in range(16)]
    y = np.array([labels[i % 2] for i in range(16)], dtype=object)
    model = CNNClassifier(labels, epochs=2, batch_size=8).fit(specs, y, specs[:4], y[:4])
    proba = model.predict_proba(specs)
    assert proba.shape == (16, 2) and np.allclose(proba.sum(1), 1)
    assert set(model.predict(specs)) <= set(labels)
    assert model.n_parameters() > 1000


def test_long_clips_are_split_into_overlapping_windows():
    spec = np.zeros((64, 700), dtype=np.float32)
    windows = _windows(spec, 300, 0.0)
    assert windows.shape[1:] == (64, 300) and len(windows) >= 3


def test_corpus_standardise_and_validation_split():
    x = np.random.default_rng(0).standard_normal((50, 3)) * 5 + 10
    z = corpus_standardise(x)
    assert np.allclose(z.mean(0), 0, atol=1e-6) and np.allclose(z.std(0), 1, atol=1e-3)
    speakers = np.repeat(np.arange(10), 3).astype(str)
    train, val = inner_validation_split(speakers, 2)
    assert not set(speakers[train]) & set(speakers[val]) and len(set(speakers[val])) == 2


# --- inference and timeline -------------------------------------------------

@pytest.fixture
def tiny_bundle():
    from features import feature_vector as fv
    from models import fit_classical as fit

    waves = [tone(f, seed=i) for i, f in enumerate([120, 130, 140, 400, 420, 440] * 3)]
    y = np.array((["neutral"] * 3 + ["angry"] * 3) * 3, dtype=object)
    x = np.vstack([fv(w, "mfcc_prosody") for w in waves])
    model, _, _ = fit("logreg", x, y, np.arange(len(y)) % 6, tune=False)
    return {"model": model, "kind": "classical", "feature_set": "mfcc_prosody", "labels": ["neutral", "angry"]}


def test_timeline_segments_and_probabilities(monkeypatch, tiny_bundle):
    import timeline

    monkeypatch.setattr(timeline, "load_model", lambda name: tiny_bundle)
    audio = np.concatenate([tone(130, 3.0), tone(420, 3.0), tone(130, 3.0)])
    frame = timeline.emotion_timeline(audio, "tiny", segmentation="fixed", max_seconds=3.0)
    assert len(frame) == 3
    assert np.allclose(frame[["neutral", "angry"]].sum(axis=1), 1)
    assert list(frame["prediction"]) == ["neutral", "angry", "neutral"]
    overall = timeline.overall_prediction(frame)
    assert sum(overall.values()) == pytest.approx(1.0)
    fig = timeline.plot_timeline(audio, frame)
    assert fig is not None


def test_vad_falls_back_to_fixed_windows_without_speech(monkeypatch, tiny_bundle):
    import timeline

    monkeypatch.setattr(timeline, "load_model", lambda name: tiny_bundle)
    silence = np.zeros(SR * 7, dtype=np.float32) + 1e-5
    frame = timeline.emotion_timeline(silence, "tiny", segmentation="vad")
    assert frame.attrs["segmentation"] == "fixed" and len(frame) >= 2


def test_read_audio_rejects_too_short(tmp_path):
    import soundfile as sf
    from inference import read_audio

    path = tmp_path / "short.wav"
    sf.write(path, np.zeros(1000, dtype=np.float32), SR)
    with pytest.raises(ValueError, match="shorter"):
        read_audio(str(path))


# --- annotation tools -------------------------------------------------------

def test_adjudication_keeps_only_agreed_labels():
    batch = pd.DataFrame({"segment_id": ["s1", "s2", "s3"], "filepath": "f.wav", "start_seconds": [0, 1, 2],
                          "end_seconds": [1, 2, 3], "duration_seconds": 1.0, "source_title": "F", "language": "azerbaijani"})
    a = pd.DataFrame({"segment_id": ["s1", "s2", "s3"], "decision": ["keep", "keep", "exclude"],
                      "label": ["angry", "happy", ""], "speaker_id": ["x", "y", ""]}).set_index("segment_id")
    b = pd.DataFrame({"segment_id": ["s1", "s2", "s3"], "decision": ["keep", "keep", "exclude"],
                      "label": ["angry", "neutral", ""], "speaker_id": ["x", "y", ""]}).set_index("segment_id")
    out = adjudicate(batch, a, b, ["a", "b"]).set_index("segment_id")
    assert out.loc["s1", "label"] == "angry" and out.loc["s1", "review_status"] == "keep"
    assert out.loc["s2", "label"] == "" and out.loc["s2", "review_status"] == "exclude"
    report = agreement(a, b)
    assert report["both_kept"] == 2 and report["label_agreement"] == 0.5


def test_annotation_batches_cover_all_films_without_duplicates():
    pool = pd.DataFrame({
        "segment_id": [f"{f}_{i}" for f in "abc" for i in range(40)],
        "film": [f for f in "abc" for _ in range(40)],
        "start_seconds": [float(i) for _ in "abc" for i in range(40)],
    })
    batches = make_batches(pool, batch_size=30, n_batches=3)
    ids = pd.concat(batches)["segment_id"]
    assert len(batches) == 3 and ids.is_unique
    assert all(b["film"].nunique() == 3 for b in batches)


# --- real data (skipped when the LFS audio is not downloaded) ---------------

def real_audio_available() -> bool:
    path = ROOT / "data/raw/azerbaijani/source/Qaynana_1978_filmi.wav"
    return path.exists() and path.stat().st_size > 10_000_000


@pytest.mark.skipif(not real_audio_available(), reason="LFS audio not downloaded")
def test_clean_azerbaijani_manifest_loads_real_segments():
    from datasets import load_azerbaijani, load_clip

    frame = load_azerbaijani(include_ada=False)
    assert len(frame) >= 45 and frame["speaker_id"].notna().all()
    audio = load_clip(frame.iloc[0])
    assert audio.dtype == np.float32 and len(audio) > SR * 0.3


# --- external Label Studio import (synthetic export, same format) ----------

def test_label_studio_import_keeps_timestamps_and_groups_by_film(tmp_path):
    import json as _json
    import soundfile as sf
    from import_label_studio import film_key, import_exports

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    for name in ["boyuk dayaq part1.wav", "boyuk dayaq part2.wav"]:
        sf.write(audio_dir / name, np.zeros(SR * 20, dtype=np.float32), SR)
    regions = [
        {"start": 1.0, "end": 3.5, "channel": 0, "labels": ["angry"]},
        {"start": 4.0, "end": 6.0, "channel": 0, "labels": ["surprisurprised "]},
        {"start": 7.0, "end": 9.0, "channel": 0, "labels": ["happy", "sad"]},
    ]
    export = pd.DataFrame([
        {"annotation_id": 1, "annotator": 1, "id": 10, "audio": "/data/upload/20/86a43715-B%C3%B6y%C3%BCk_dayaq.wav",
         "labels": _json.dumps(regions), "name of csv": "boyuk dayaq part1",
         "audio_wavs": "/content/drive/MyDrive/wav/boyuk dayaq part1.wav"},
        {"annotation_id": 2, "annotator": 1, "id": 11, "audio": "/data/upload/21/6e01e90e-x.wav",
         "labels": _json.dumps(regions[:1]), "name of csv": "boyuk dayaq part2",
         "audio_wavs": "/content/drive/MyDrive/wav/boyuk dayaq part2.wav"},
        {"annotation_id": 3, "annotator": 1, "id": 12, "audio": "/data/upload/4/aa-missing.wav",
         "labels": _json.dumps(regions[:1]), "name of csv": "missing film", "audio_wavs": "/content/missing.wav"},
    ])
    csv = tmp_path / "all_data.csv"
    export.to_csv(csv, index=False)

    frame, summary = import_exports([csv], audio_dir, tmp_path)
    assert summary["segments"] == 3 and summary["regions_with_multiple_labels_skipped"] == 1
    assert summary["recordings_missing"] == ["missing.wav"]
    assert set(frame["label"]) == {"angry", "surprised"}
    assert frame["speaker_id"].nunique() == 1  # both parts of the film form one group
    assert film_key("boyuk dayaq part2") == "boyuk_dayaq"
    assert frame.iloc[0]["start_seconds"] == 1.0 and frame.iloc[0]["end_seconds"] == 3.5

    clean, _ = clean_annotations([frame])
    assert set(clean["label"]) == {"angry"}  # 'surprised' is not one of the four project labels
    assert clean["speaker_id"].unique().tolist() == ["film_boyuk_dayaq"]


# --- ADA film clips: validation, import and film-grouped splits -------------

def test_precut_clips_without_time_range_are_not_merged():
    # pre-cut clip files have no start/end time; each must survive de-duplication
    frame = annotation_frame([
        {"segment_id": "ada_1", "filepath": "a1.wav", "start_seconds": np.nan, "end_seconds": np.nan,
         "speaker_id": "film_x", "label": "sad", "review_status": "keep"},
        {"segment_id": "ada_2", "filepath": "a2.wav", "start_seconds": np.nan, "end_seconds": np.nan,
         "speaker_id": "film_x", "label": "happy", "review_status": "keep"},
    ])
    clean, _ = clean_annotations([frame])
    assert sorted(clean["segment_id"]) == ["ada_1", "ada_2"]
    assert clean["speaker_id"].unique().tolist() == ["film_x"]


def test_duplicate_check_finds_contained_audio_but_not_similar_audio():
    from import_ada_clips import envelope, find_duplicates, max_xcorr, waveform_corr

    rng = np.random.default_rng(0)
    speechlike = (rng.standard_normal(SR * 3) * np.repeat(rng.random(30), SR // 10)).astype(np.float32)
    excerpt = speechlike[SR // 2: SR * 2].copy()
    other = (rng.standard_normal(SR * 2) * np.repeat(rng.random(20), SR // 10)).astype(np.float32)
    assert max_xcorr(envelope(speechlike), envelope(excerpt)) > 0.99
    assert waveform_corr(speechlike, excerpt) > 0.99
    assert waveform_corr(speechlike, other) < 0.5
    dupes, _ = find_duplicates({"a": speechlike, "b": excerpt, "c": other}, {})
    assert dupes == {"b": "a"}


def test_quality_flags_a_silent_clip(tmp_path):
    import soundfile as sf
    from import_ada_clips import MIN_RMS_DBFS, quality

    sf.write(tmp_path / "quiet.wav", tone(200, 2.0, amp=0.001, noise=0.0), SR)
    sf.write(tmp_path / "loud.wav", tone(200, 2.0, amp=0.3), SR)
    q_quiet, _ = quality(tmp_path / "quiet.wav")
    q_loud, _ = quality(tmp_path / "loud.wav")
    assert q_quiet["rms_dbfs"] < MIN_RMS_DBFS < q_loud["rms_dbfs"]
    assert q_loud["decoded_seconds"] == 2.0 and q_loud["clipped_fraction"] == 0.0


def test_film_group_merges_parts_and_ignores_year():
    from datasets import film_group

    assert film_group("Qaynana (1978)") == "film_qaynana"
    assert film_group("Gun kecdi (1971)") == "film_gun_kecdi"
    assert film_group("Pispisa xanim ve Sican bey (1974, animation)") == "film_pispisa_xanim_ve_sican_bey"


HAS_ADA = ((ROOT / "data/raw/azerbaijani/ada_clips").exists()
           and (ROOT / "data/processed/azerbaijani/azerbaijani_labels_clean_with_ada.csv").exists())


@pytest.mark.skipif(not HAS_ADA, reason="ADA clips and private manifest not present")
def test_azerbaijani_manifest_film_groups_do_not_leak():
    from datasets import load_azerbaijani

    frame = load_azerbaijani()
    ada = frame[frame["speaker_id"].str.startswith("film_")]
    assert len(ada) > 0 and (ada["speaker_id"] == ada["group_id"]).all()
    # every film is one leave-one-film-out fold, so no film can be on both sides
    films = sorted(frame["group_id"].unique())
    folds = frame["group_id"].map(films.index)
    assert (frame.groupby("group_id").apply(lambda g: folds[g.index].nunique(), include_groups=False) == 1).all()
    assert not set(ada["source_title"]) & set(frame.loc[~frame.index.isin(ada.index), "source_title"])
    assert set(frame["label"]) == {"neutral", "happy", "sad", "angry"}
    assert not frame["segment_id"].duplicated().any()


@pytest.mark.skipif(not HAS_ADA, reason="ADA clips and private manifest not present")
def test_ada_clip_audio_matches_manifest():
    from datasets import load_azerbaijani, load_clip

    frame = load_azerbaijani()
    ada = frame[frame["speaker_id"].str.startswith("film_")]
    assert all(Path(p).exists() for p in ada["filepath"])
    audio = load_clip(ada.iloc[0])
    assert audio.dtype == np.float32 and len(audio) > SR * 0.3


def test_missing_ada_audio_gives_clear_error(tmp_path):
    from datasets import load_azerbaijani

    manifest = tmp_path / "m.csv"
    pd.DataFrame([{"segment_id": "ada_x", "filepath": "data/raw/azerbaijani/ada_clips/none.wav",
                   "start_seconds": np.nan, "end_seconds": np.nan, "source_title": "Yuxu (2001)",
                   "speaker_id": "film_yuxu", "label": "sad"}]).to_csv(manifest, index=False)
    with pytest.raises(FileNotFoundError, match="ADA clip files are missing"):
        load_azerbaijani(manifest)
    assert len(load_azerbaijani(manifest, include_ada=False)) == 0


def test_public_manifest_contains_no_ada_labels():
    # the ADA labels are reuse-only; they must never enter the published manifest
    from datasets import DEFAULT_AZ_MANIFEST

    public = pd.read_csv(DEFAULT_AZ_MANIFEST)
    assert not public["speaker_id"].astype(str).str.startswith("film_").any()
    assert not public["segment_id"].astype(str).str.startswith("ada_").any()


def test_missing_private_manifest_gives_clear_error(tmp_path, monkeypatch):
    import datasets

    monkeypatch.setattr(datasets, "FULL_AZ_MANIFEST", tmp_path / "absent.csv")
    with pytest.raises(FileNotFoundError, match="not published"):
        datasets.load_azerbaijani()
    assert len(datasets.load_azerbaijani(include_ada=False)) >= 45


def test_resolve_manifest_filepath_accepts_filename_only(tmp_path):
    root = tmp_path / "project"
    source = root / "data" / "raw" / "azerbaijani" / "source"
    manifest = root / "data" / "processed" / "azerbaijani" / "manifest.csv"
    source.mkdir(parents=True)
    manifest.parent.mkdir(parents=True)
    audio = source / "Qaynana.wav"
    audio.touch()
    resolved = resolve_manifest_filepath("Qaynana.wav", manifest, "azerbaijani", project_root=root)
    assert Path(resolved) == audio
