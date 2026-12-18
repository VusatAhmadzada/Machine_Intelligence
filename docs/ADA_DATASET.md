# ADA University film clips

396 of the 441 Azerbaijani clips come from the speech-emotion annotations made
at ADA University by Mammadli, Huseynova, Majid and Rustamov (2023), described in
their CSCI 2024 paper (Springer, 2025, https://doi.org/10.1007/978-3-031-95130-5_24).
The creators allowed us to reuse the data for this course project. Because the
permission covers reuse and not publication, **the audio and the per-clip labels
are not in this repository**. They are shared privately within the team. The
repository contains the selection rules, the code and aggregate results only.

## Source

The original data consists of 7,377 Label Studio segments from Azerbaijani films
and series, each labelled by one annotator as neutral, angry, happy, sad,
surprised or fear. The team received two Label Studio exports
(`all_data.csv`, `chunks_with_labels.csv`, which agree row by row) and a copy of
the pre-cut segment files (`ALL_VOICES/newSong<row>_<segment>.wav`). No speaker
IDs exist in the exports.

## Selection

1. **Recordings dropped:**
   - *Qaynana*, which is the same film as our own annotations, so it could leak
     speakers between the two sources;
   - recordings whose source could not be identified;
   - the annotators' own acted recordings (personal data);
   - one task that duplicated another.
2. **Segments kept:** those labelled neutral, happy, sad or angry, 1-8 s long,
   that do not overlap another labelled segment.
3. **Available files only:** only segments whose pre-cut file was in the team's
   copy of `ALL_VOICES` (3,689 of 7,377 files) could be used.
4. **Balance:** 100 clips per emotion, spread as evenly as possible over 13
   films and through each film's recordings (seed 2026), plus 25 reserves per
   emotion.

## Validation

`src/import_ada_clips.py` checks each exported clip before use. The summary is
in `results/ada_validation.json`. Thresholds were fixed before the data was
inspected.

- **Integrity:** all 400 clips match their export checksums, carry the same
  label as both original exports, and decode correctly.
- **File-to-label mapping:** every clip's length matches its annotated time
  range to within 1 ms. A random pairing would match about 0.6% of the time, so
  each file belongs to its label.
- **Quality:** 4 clips (all from *Boyuk dayaq*) were excluded as near-silent
  (RMS below -45 dBFS). None is clipped or mostly non-speech.
- **Duplicates:** no clip repeats the audio of another clip or of a *Qaynana*
  clip. Pairs are screened by energy-envelope correlation and confirmed by
  waveform cross-correlation.
- **Result:** 396 clips: neutral 99, happy 99, sad 98, angry 100. Together with
  45 *Qaynana* clips this gives 441 Azerbaijani clips from 14 films.

## Reproducing with the private files

```bash
python src/extract_ada_clips.py --source ~/Downloads/ALL_VOICES \
    --selection data/processed/azerbaijani/ada_selection/ada_selection.csv
python src/import_ada_clips.py ~/Downloads/ADA_selected_clips \
    --chunks chunks_with_labels.csv --label-studio all_data.csv
python src/prepare_azerbaijani.py
```

The first command copies the selected clips out of a local `ALL_VOICES` folder
(standard-library Python only). The second validates them, copies them to
`data/raw/azerbaijani/ada_clips/` and writes the import manifest. The third
writes the local manifest `azerbaijani_labels_clean_with_ada.csv`. All of these
outputs are git-ignored.

## Limitations

- **No speaker IDs.** Experiments therefore hold out whole films.
- **Labels not re-checked.** Each label comes from one annotator, and we did not
  re-check them.
- **Not a random sample.** Selection depended on which files were available.
  *Basabas* has no happy clips and *Kazbek qutusu* has no sad clips.
