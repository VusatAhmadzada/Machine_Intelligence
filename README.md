# AI-Based Emotion Recognition in Azerbaijani and English Speech

ECE6210 Machine Intelligence, Fall 2026, Group 3:
Dilara Imamverdiyeva, Habib Hasanov and Vusat Ahmadzada.

- Final report: [`report/final_report.pdf`](report/final_report.pdf)
- Slides: [`presentation/slides.pdf`](presentation/slides.pdf)
- Recorded presentation: **link will be added here after upload**

## Overview

**Research question:** how well do classical and deep-learning models
recognise four emotions (neutral, happy, sad, angry) in English and Azerbaijani
speech, and how well do they transfer between the two languages?

Speech emotion recognition is well studied for English, but Azerbaijani has no
public emotion dataset. We compare:
- three classical models on hand-crafted acoustic features;
- a small CNN on log-Mel spectrograms.

Each model is tested within each language, across languages in both directions,
and with both languages combined. Test speakers are always unseen: English
folds hold out actors, Azerbaijani folds hold out whole films. Every result
reports a 95% bootstrap interval. We also measure noise robustness and CPU
cost. A Streamlit application applies the trained models to new recordings and
draws an emotion timeline.

## Data

| | English | Azerbaijani |
|---|---|---|
| Source | RAVDESS (24 actors) | Dialogue from 14 Azerbaijani films |
| Clips (4 emotions) | 671: neutral 96, happy 191, sad 192, angry 192 | 441: neutral 110, happy 115, sad 101, angry 115 |
| Labels | Acted categories | One annotator per clip |
| Evaluation groups | 24 actors (6 folds) | 14 films (leave-one-film-out) |
| In this repository | Yes (Git LFS) | 45 *Qaynana* clips: yes. 396 ADA clips: no (private) |

- **Azerbaijani sources.** 45 clips come from *Qaynana* (1978), annotated by
  the team. 396 clips come from 13 other films, annotated at ADA University by
  Mammadli, Huseynova, Majid and Rustamov.
- **ADA clips stay private.** The ADA clips have no speaker IDs, so every
  Azerbaijani test fold holds out a whole film. We have permission to reuse
  them, but not to publish them, so their audio and labels are not in this
  repository. See [`docs/ADA_DATASET.md`](docs/ADA_DATASET.md) and
  [`data/DATASET_RIGHTS.md`](data/DATASET_RIGHTS.md).
- **Data checks.** `results/data_report.md` lists them, including one
  duplicate RAVDESS file removed and the validation of the ADA clips.

## Methods

- **Preprocessing:** 16 kHz mono, silence trimmed.
- **Features:**
  - MFCC statistics: 40 coefficients and their deltas (160 values).
  - Prosody: pitch, energy, spectral shape and rate (20 values).
  - Both combined (180 values).
  - 64-band log-Mel spectrograms for the CNN.
- **Models:**
  - majority baseline;
  - logistic regression, RBF SVM and random forest (scikit-learn);
  - a 61k-parameter CNN (PyTorch, 4 convolutional blocks, SpecAugment,
    early stopping).
- **Protocol:**
  - English: 6 speaker-independent folds.
  - Azerbaijani: leave-one-film-out.
  - Cross-language: train on all of one language, test on all of the other,
    with and without per-corpus feature standardisation.
  - Hyperparameters are chosen only inside training folds.
- **Metrics:**
  - macro-F1 (main), accuracy, precision, recall, per-class F1 and confusion
    matrices;
  - 95% bootstrap intervals over actors or films;
  - training time, CPU latency, memory and model size.

## Main results

Macro-F1 for 4 emotions. Uniform guessing gives about 0.25.

| Test | Best model | Macro-F1 [95% CI] |
|---|---|---|
| English, unseen actors | Random forest, MFCC + prosody | 0.636 [0.59, 0.67] |
| English, unseen actors | CNN | 0.573 [0.54, 0.61] |
| Azerbaijani, unseen film | Random forest, MFCC | 0.315 [0.26, 0.36] |
| English to Azerbaijani | Random forest | 0.252 |
| English to Azerbaijani, per-corpus normalisation | Logistic regression | 0.320 [0.27, 0.35] |
| Azerbaijani to English, per-corpus normalisation | Random forest | 0.439 [0.41, 0.46] |
| English + Azerbaijani to Azerbaijani, normalised | Logistic regression | 0.344 [0.31, 0.38] |

- **English vs Azerbaijani.** On English, all models clearly beat the
  majority baseline (0.111). On unseen Azerbaijani films, every model is only
  slightly above guessing. In the film clips the four classes differ much less
  in pitch and spectral shape than in RAVDESS.
- **Cross-language transfer.** Direct transfer fails in both directions.
  Normalising each corpus separately recovers part of the gap: Azerbaijani to
  English rises from at most 0.26 to 0.439. This points to differences between
  the corpora (recording, mixing, speaking style) rather than language alone.
- **Noise.** The CNN is the most robust to added noise: at 20 dB white noise
  it scores 0.499, against 0.11-0.31 for the classical models.
- **Speed.** All models run at least 32 times faster than real time on a
  CPU. The CNN takes 4.1 ms per clip, and logistic regression takes 15.9 ms,
  most of it spent on feature extraction.

All tables and figures are in [`results/RESULTS.md`](results/RESULTS.md). The
raw outputs (metrics, confusion matrices, intervals) are in
`results/experiments/*.json`.

## Repository structure

```
app/                 Streamlit demo (streamlit_app.py), annotation app, example audio
src/                 data loading, features, models, experiments, figures, tools
  run_experiments.py   all experiments and final models
  learning_curve.py    English learning curves
  make_figures.py      tables, figures and results/RESULTS.md
  supporting_stats.py  supporting statistics and leakage checks
  report_numbers.py    numbers used by the report and slides
  verify_deliverables.py  checks every number in report, slides, script, README
  timeline.py          emotion timeline for a long recording
  import_ada_clips.py  validation and import of the private ADA clips
tests/               pytest suite
notebooks/           annotation notebooks used to label Qaynana
data/raw/            RAVDESS and three films (Git LFS)
data/processed/      segment manifests and the clean Azerbaijani manifest
results/             experiments (JSON), trained models, figures, tables, data report
report/              final report (PDF, LaTeX source, generated numbers.tex)
presentation/        slides (PPTX, PDF, build script) and speaking script
update_deliverables.sh  regenerate figures, numbers, report and slides, then verify
docs/                ADA dataset notes, annotation guide, local setup guide, earlier milestones
```

## Installation

Requirements:
- Python 3.11-3.13;
- Git, and Git LFS for the audio data;
- about 4.5 GB of free disk space for the audio. The demo needs much less.

```bash
git clone https://github.com/VusatAhmadzada/Machine_Intelligence.git
cd Machine_Intelligence
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To download the audio data (needed to rerun experiments, not for the demo):

```bash
git lfs install
git lfs pull
```

A step-by-step guide for macOS, with expected output and common errors, is in
[`docs/LOCAL_SETUP.md`](docs/LOCAL_SETUP.md).

## Running the project

### What runs from a fresh clone

| Task | Needs Git LFS audio | Needs private ADA files |
|---|---|---|
| Streamlit demo with saved models and example clips | No | No |
| Automated tests | No (1 test skips) | No (2 tests skip) |
| English experiments, noise, learning curves, efficiency | Yes | No |
| Azerbaijani, cross-language and combined experiments; retraining the bilingual models | Yes | Yes |

### Demo

```bash
streamlit run app/streamlit_app.py
```

The app opens in the browser at http://localhost:8501.
1. Choose an example clip or upload a WAV/MP3/FLAC file.
2. Choose a model. Use `bilingual4_svm` for Azerbaijani and `english4_*` for
   English.
3. Read the predicted emotion and class probabilities, and, for longer audio,
   the emotion timeline.

Emotion timeline from the command line:

```bash
python src/timeline.py app/examples/azerbaijani_mehelle_2003_excerpt_16m30s.wav \
    --model bilingual4_svm --output timeline.png
```

### Tests

```bash
pytest
```

All 52 tests pass with the full data. Without Git LFS audio or the private
ADA files, 1-3 tests are skipped and the rest pass.

### Reproducing the experiments

After `git lfs pull`, run the English experiments:

```bash
cd src
python run_experiments.py --only within_english noise efficiency
python learning_curve.py
python make_figures.py
```

The full run adds the Azerbaijani, cross-language and combined experiments
and retrains the final models. It needs the private ADA files; see
[`docs/ADA_DATASET.md`](docs/ADA_DATASET.md):

```bash
python src/prepare_azerbaijani.py
python src/validate_data.py
cd src && python run_experiments.py && python learning_curve.py && cd ..
bash update_deliverables.sh
```

The full run takes one to two hours on a laptop, depending on the machine.
Seeds are fixed. `update_deliverables.sh` regenerates the figures, tables,
supporting statistics and the numbers in the report and slides. It then runs
`src/verify_deliverables.py`, which checks that every number in the report,
slides, speaking script and this README matches the experiment outputs.

## Limitations

- **Acted speech only.** RAVDESS uses two fixed sentences, and the film
  clips are acted dialogue mixed with music and effects. We did not test
  spontaneous or call-centre speech.
- **Weak Azerbaijani labels.** Each Azerbaijani label comes from one
  annotator, and the ADA clips have no speaker IDs. Label noise and
  differences between films probably limit the Azerbaijani scores.
- **Language is confounded.** Cross-language results mix language with
  recording conditions, era and acting style.
- **Narrow tuning.** The CNN is small and was not tuned beyond early
  stopping.
- **Not run:** the pretrained wav2vec 2.0 / HuBERT comparison
  (`src/pretrained.py`) is implemented but was not run.
- **Not implemented:** escalation detection, because no conversation-level
  escalation labels exist.

## Recorded presentation

Video link: _to be added after upload_.

## AI use disclosure

We used Claude (Anthropic) throughout the project as a coding and writing
assistant. It helped write and debug the data-processing, experiment and app
code and the automated tests, and it helped draft the report and slides. The
research question, the choice of datasets, the annotation of the *Qaynana*
clips and the permission for the ADA data were handled by the team. We ran
the experiments, checked the reported numbers against the outputs and
reviewed all text before submission.

## Data credits

- **RAVDESS:** Livingstone and Russo (2018), CC BY-NC-SA 4.0.
- **ADA University annotations:** Mammadli, Huseynova, Majid and Rustamov,
  *Cross-Linguistic Speech Emotion Detection Using Convolutional Neural
  Networks*, CSCI 2024, Springer, 2025. Used with permission and not
  redistributed.
- **Film audio:** rights remain with the owners. See
  [`data/DATASET_RIGHTS.md`](data/DATASET_RIGHTS.md).
