# Dataset acquisition plan

## Confirmed English benchmark

The project includes RAVDESS as the initial English benchmark:

- 1440 speech clips
- 24 professional actors
- Audio-only `.wav` recordings
- 8 emotion categories
- CC BY-NC-SA 4.0 license
- Speaker-independent split

RAVDESS is acted speech. It is useful for a controlled baseline, but it does
not by itself prove performance in real Azerbaijani or English calls.

## Azerbaijani requirement

No verified public Azerbaijani speech-emotion dataset was found in the
public repositories searched for this project.

Three Azerbaijani movie audio sources are included in the project repository:

- `Qaynana_1978_filmi.wav` (about 72 minutes; 1,085 VAD candidates)
- `Ogey_ana_1958.wav` (about 81 minutes; 1,178 VAD candidates)
- `Mehelle_2003_Film.wav` (about 130 minutes; 2,009 VAD candidates in
  `mehelle_all_annotation_manifest.csv`)

The Qaynana annotations currently cover 100 reviewed candidates: 48 kept and
52 excluded, from one annotator. Ogey Ana has a 50-candidate pilot sample
available, but no saved labels yet. VAD candidates are only speech-like
regions; they may include music or noise and need manual review. The third
movie has not yet been segmented or labeled.

In addition, 396 validated clips from 13 other Azerbaijani films, labelled
by ADA University annotators (Mammadli et al.), are used with the creators'
permission. They have no speaker IDs, so experiments hold out whole films.
The audio is kept out of the repository; see
`docs/EXTERNAL_DATASET_ADA_2023.md` and `data/DATASET_RIGHTS.md`.

Six annotation batches of 100 unreviewed 1-10 s candidates, mixed from all
three films, are in `data/processed/azerbaijani/annotation_batches/`. The
target is about 80 agreed clips per emotion from at least 12 speakers; see
`docs/REPORT.md`, section 8.

These are acted movie performances, so results do not establish performance
on natural customer-service conversations or escalation. See
`data/DATASET_RIGHTS.md` for dataset attribution and reuse terms.

## Required dataset metadata

The team should provide:

- Dataset name and source link
- License or explicit research permission
- Clip and speaker counts
- Emotion labels and label definitions
- Recording language and regional accent
- Sampling rate
- Speaker identifier
- Conversation identifier, if available
- Existing train/test split or a way to recreate one

## Emotion labels and cross-language comparison

RAVDESS provides eight English emotion categories:

```text
neutral
calm
happy
sad
angry
fearful
disgust
surprised
```

The current Azerbaijani annotation interface uses a four-class subset:

```text
neutral, happy, sad, angry
```

`unclear` is an annotation decision that excludes a segment; it is not an
emotion class. Direct cross-language comparisons must use only categories
present in both labeled datasets. Do not invent Azerbaijani examples for the
other RAVDESS classes or merge labels silently. Record any future label mapping
in the manifest or data-preparation code and preserve the original label.

## Annotation workflow

Use the movie-specific notebooks in `notebooks/` and keep speaker IDs distinct
within each movie. Unreviewed and excluded segments are not used to train the
supervised classifier. Results should report counts by source, review status,
emotion, and speaker.

