# Earlier ADA University Azerbaijani speech-emotion dataset

Status: **identified, not obtained.** No audio or labels from this dataset are
in this repository or used in any result.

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

## How to add the data once permission is given

```bash
# 1. put the long recordings in data/raw/azerbaijani/ada2023/ (keep them out of git if not redistributable)
# 2. import the Label Studio exports
python src/import_label_studio.py --csv path/to/all_data.csv --audio-dir data/raw/azerbaijani/ada2023
# 3. rebuild the clean manifest, rerun everything
python src/prepare_azerbaijani.py
python src/validate_data.py
python src/run_experiments.py
python src/make_figures.py
```

The importer keeps the original timestamps and label text and fixes label
spellings (`surprisurprised` → `surprised`). Because the exports have no
speaker IDs, it groups segments **by film**, so every Azerbaijani test fold
holds out whole films. This is stricter than a speaker split and avoids the
leakage that random clip-level splits would cause. Only the four project
emotions are used; fear and surprised are kept in the imported file but not
in the experiments. Record the permission in `data/DATASET_RIGHTS.md` and
cite the creators wherever the data is used:

> Mammadli, U., Huseynova, A., Majid, L., & Rustamov, S. (2025).
> Cross-Linguistic Speech Emotion Detection Using Convolutional Neural
> Networks. In *Proc. CSCI 2024*, Springer, pp. 299–310.
> https://doi.org/10.1007/978-3-031-95130-5_24
