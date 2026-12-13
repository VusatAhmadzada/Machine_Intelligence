# Earlier ADA University Azerbaijani speech-emotion dataset

Status: **subset obtained and used.** The team later recovered the original
Label Studio exports (`all_data.csv`, `chunks_with_labels.csv`) and a copy of
the pre-cut `ALL_VOICES` clips, and confirmed reuse permission with the
creators for reuse, not publication. The per-clip labels and audio
therefore stay out of the public repository and are shared within the team.
400 clips were selected (100 per emotion). After validation, 396
are used in the experiments. The audio is not in the repository. See
"How the subset was obtained" at the end. The sections before it describe
what the five notebooks alone contained.

## What the five notebooks show

The team was given five Colab notebooks from an earlier project
(`model_acers_`, `audioexportacers`, `Data_Preacers_1`, `Copy_of_Data_Preacers`,
`testingdatapre`). They contain code and printed outputs only. The data lived
in the authors' Google Drive (`/content/drive/MyDrive/...`) and a local Label
Studio server (`/data/upload/...`). None of it is reachable from the notebooks.

| Item | What the notebooks show |
|---|---|
| Creators | Recordings are named after Ulkar, Aliya and Laman, the first authors of Mammadli, Huseynova, Majid & Rustamov, *Cross-Linguistic Speech Emotion Detection Using CNNs* (CSCI 2024, Springer 2025), ADA University |
| Annotation tool | Label Studio; one annotator per task; exports from Sep–Dec 2023 |
| Sources | Long recordings described in the code as a "YouTube dataset": Azerbaijani films and series, named in the notebooks as `basabas`, `boyuk dayaq`, `sehirli xalat`, `tiktikxanim`, `yuxu`, `tesaduf_kazbekqutusu`, `gun kecdi`, `goz hekimi`, `GELINLER`, `SOYUQ GUNESH`, `BAYIN OGURLANMASI`, `_Baba_Payı_`, `qaynana 3`, and recordings `0924*`, plus acted recordings by team members (`*.Ulkar`, `*-aliya`, `*-Laman`) |
| Labels | Time ranges (start, end) with one of: neutral, angry, happy, sad, surprised, fear |
| Size (printed) | 7,377 labelled segments from 62 annotation tasks: neutral 2,576, angry 1,641, happy 901, sad 853, surprised 794, fear 612 |
| Speaker IDs | None in the exports |
| Derived files | `all_data.csv`, `chunks_with_labels.csv`, `ALL_VOICES/*.wav` (cut segments), `az_features.csv` (21,117 feature rows after augmentation), Keras models |
| Licence / permission | Not stated anywhere |

## What could be recovered

- **Download links or shared Drive IDs:** none. Every path is a private
  `MyDrive` path; the long strings that look like file IDs are base64 image
  data.
- **Label tables:** the notebooks print only truncated previews. Two complete
  label lists for single recordings survive in Colab output metadata
  (19 and 93 segments). The matching audio is not available.
- **Embedded audio:** 25 distinct clips are embedded as audio previews. Of
  these, 16 are original labelled segments (about one per emotion per
  notebook); the rest are augmented copies. They have no speaker or source
  IDs, and there is no permission to reuse them. **They are not used.**
- **Reconstruction from YouTube:** not attempted. The exact uploads and edits
  are unknown, the film rights are not cleared for this project, and the
  build environment cannot reach YouTube.
- **Public release:** none found by web search. The KuralHub catalogue of
  speech-emotion datasets for 70 languages lists no Azerbaijani dataset
  (https://aaivu.github.io/KuralHub/datasets.html).

## What to request from the authors

Ask Ulkar Mammadli, Aliya Huseynova, Laman Majid or Dr. Samir Rustamov (ADA
University) for:

1. **Permission in writing** to use the audio and labels for this course
   project, with any conditions (non-commercial use, no redistribution,
   citation).
2. **The Label Studio CSV exports**, complete and not truncated: `all_data.csv`
   or the per-project files (`project-3-at-2023-10-13-...csv`,
   `project-4-at-2023-10-13-...csv`, `GELINLER *.csv`, `SOYUQ GUNESH *.csv`,
   `BAYIN OGURLANMASI 1.csv`, ...).
3. **The long source recordings** (the `wav/` folder and the `0924*.wav`
   files) that those exports point to. The cut `ALL_VOICES` segments are a
   fallback, but their file names cannot be matched to labels reliably.
4. If they exist: **speaker or character names** per segment, and how the
   acted team recordings were made (consent, one speaker per file?).

The pre-computed feature file `az_features.csv` and the trained `.h5` models
are **not** useful here. The features include augmented copies, and our
experiments need the audio to compute their own features with speaker- or
film-independent splits.

## How the subset was obtained

1. **Exports checked.** `chunks_with_labels.csv` (7,377 rows) matches the
   segment order of `all_data.csv` exactly. `Voice` is the task row and
   `Subindex` the segment index, so every pre-cut file
   `newSong<row>_<segment>.wav` has a known film, time range and label.
2. **Segments selected.** The rules are in
   `data/processed/azerbaijani/ada_selection/README.md`.
   - Recordings left out: *Qaynana* (the same film as our own annotations),
     `0924*` (unknown source), the annotators' own acted recordings and a
     duplicated task.
   - Segments kept: 1–8 s long, not overlapping another labelled segment,
     and present in the team's copy of `ALL_VOICES` (3,689 of 7,377 files).
   - Balance: 100 per emotion, spread over 13 films.
3. **Clips extracted.** `src/extract_ada_clips.py` copied the clips on the
   team's computer: 400 found, 0 missing, all 44.1 kHz.
4. **Clips validated.** `src/import_ada_clips.py` checked each clip (results
   in `results/ada_validation.json`; per-clip details are in the team's private files).
   - All 400 passed: checksum, label against both exports, and length
     against the annotated time range.
   - 4 clips were excluded as near-silent (RMS below −45 dBFS), all from
     *Boyuk dayaq*.
   - No clip repeats the audio of another clip or of a *Qaynana* clip. One
     candidate pair was flagged by the energy screen and rejected by the
     waveform check.
5. **Clips imported.** Each film is one group (`film_<name>`) and the
   *Qaynana* clips form a 14th group. Every Azerbaijani test fold holds out
   a whole film.

```bash
python src/extract_ada_clips.py --source ~/Downloads/ALL_VOICES          # on the computer with the clips
python src/import_ada_clips.py ADA_selected_clips --chunks chunks_with_labels.csv --label-studio all_data.csv
python src/prepare_azerbaijani.py && python src/validate_data.py
python src/run_experiments.py && python src/learning_curve.py && python src/make_figures.py
```

Limitations of this subset:

- **No speaker IDs.** Film-level splitting guarantees speaker independence
  but cannot balance speakers within a film.
- **Single annotator.** One person labelled each segment, and the labels
  were not re-checked by the project team.
- **Uneven balance across films.** *Basabas* has no happy clips,
  *Kazbek qutusu* has no sad clips, and *Goz hekimi* contributes 4 clips.
- **Not a random sample.** The clips available on the team's computer were
  about half of the original segments, selected by file availability.

Cite the creators wherever the data is used:

> Mammadli, U., Huseynova, A., Majid, L., & Rustamov, S. (2025).
> Cross-Linguistic Speech Emotion Detection Using Convolutional Neural
> Networks. In *Proc. CSCI 2024*, Springer, pp. 299–310.
> https://doi.org/10.1007/978-3-031-95130-5_24
