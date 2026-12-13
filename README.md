# AI-Based Emotion Recognition in Azerbaijani and English Speech

ECE6210 Machine Intelligence · Group 3 · Dilara Imamverdiyeva, Vusat Ahmadzada, Habib Hasanov

We classify the emotion in short speech clips (neutral, happy, sad, angry) and
compare Azerbaijani and English: how well each language works on its own, how
well a model trained on one language transfers to the other, and whether
training on both helps. We compare classical models on hand-crafted features
with a CNN on log-Mel spectrograms, test robustness to background noise, and
measure CPU latency, memory and model size. A Streamlit demo classifies
uploaded recordings and draws an emotion timeline for long audio.

**Main results, final technical report and presentation outline:**
[`results/RESULTS.md`](results/RESULTS.md) · [`docs/REPORT.md`](docs/REPORT.md) ·
[`docs/PRESENTATION_OUTLINE.md`](docs/PRESENTATION_OUTLINE.md) ·
[`docs/REQUIREMENTS_CHECKLIST.md`](docs/REQUIREMENTS_CHECKLIST.md)

## Data

| | English | Azerbaijani |
|---|---|---|
| Source | RAVDESS speech, 24 professional actors | Dialogue from 14 Azerbaijani films |
| Labels | 8 acted emotions (we use 4) | Human annotation, one annotator per clip |
| Size used | 1,439 clips (one exact duplicate removed) | 441 clips: 45 from *Qaynana* (1978, project annotations) + 396 from 13 films (ADA University annotations, Mammadli et al.) |
| Per emotion | 96–192 per class | neutral 110, happy 115, sad 101, angry 115 |
| Licence | CC BY-NC-SA 4.0 | Project-only permission, see [data/DATASET_RIGHTS.md](data/DATASET_RIGHTS.md); ADA audio not redistributed |

The Azerbaijani set is acted film dialogue, not call-centre speech. The ADA
clips have no speaker IDs, so every Azerbaijani experiment holds out **whole
films** (leave-one-film-out, 14 folds): no speaker, scene or recording is on
both sides of a split. English experiments hold out whole actors. Every
result has a 95% bootstrap interval over actors or films. See
[`results/data_report.md`](results/data_report.md) for the data checks and
[`docs/EXTERNAL_DATASET_ADA_2023.md`](docs/EXTERNAL_DATASET_ADA_2023.md) for how the ADA clips were selected
and validated.

**The ADA audio and per-clip labels are not in this public repository**
(reuse permission only). They are shared privately within the team: the
selection list `ada_selection.csv` and the exported clips. To rerun the
Azerbaijani experiments, run
`python src/import_ada_clips.py <export folder> --chunks chunks_with_labels.csv --label-studio all_data.csv`
and then `python src/prepare_azerbaijani.py`. Together they copy the clips to
`data/raw/azerbaijani/ada_clips/`, rerun the checks and write the local manifest
`azerbaijani_labels_clean_with_ada.csv`. All of these are git-ignored. Without them, everything else (English
experiments, the demo with the saved models, the tests) still runs.

## Installation

Requires Python 3.10 or newer, Git LFS and about 5 GB of disk space.
Commands are for macOS/Linux; on Windows use `py` and `.venv\Scripts\activate`.

```bash
git lfs install
git clone https://github.com/VusatAhmadzada/Machine_Intelligence.git
cd Machine_Intelligence
git checkout project-completion
git lfs pull                       # about 3.8 GB of audio
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Apple Silicon `pip install -r requirements.txt` installs the CPU/MPS build
of PyTorch; no GPU is needed.

## Running the project

Run everything from the project root. Each step can be run on its own; trained
models and results are already in the repository, so you can jump straight to
the demo.

```bash
python src/prepare_azerbaijani.py      # clean Azerbaijani manifest from the annotations
python src/validate_data.py            # data checks -> results/data_report.md
python src/run_experiments.py          # all experiments + final models (~90 min on 2 CPU cores)
python src/learning_curve.py           # how much data is needed (~1 min)
python src/make_figures.py             # tables and figures -> results/RESULTS.md
pytest                                 # automated tests (~30 s)
```

Run a subset of experiments with `--only`, for example
`python src/run_experiments.py --only within_english noise`.

### Optional: pretrained speech model (wav2vec 2.0 / HuBERT)

The experiment runner can use frozen embeddings from a self-supervised speech
model with a logistic-regression classifier. It downloads the model from
Hugging Face the first time (about 360 MB):

```bash
pip install transformers
python src/run_experiments.py --only within_english within_azerbaijani --pretrained facebook/wav2vec2-base
python src/run_experiments.py --only within_english within_azerbaijani --pretrained facebook/hubert-base-ls960
```

This was **not run** for the results in this repository: the build environment
could not reach Hugging Face. The code path is tested with a randomly
initialised model only.

## Interactive demo

```bash
streamlit run app/streamlit_app.py
```

A browser tab opens. Then:

1. Choose **Upload a file** (WAV, FLAC, OGG or MP3) or **Use an example**.
2. Pick the **main model** in the sidebar. Use a `bilingual4` model for
   Azerbaijani audio and an `english4` model for English.
3. Listen to the audio, read the overall prediction and confidence bars,
   and look at the **emotion timeline** for longer recordings.
4. Open **Play a segment** to hear any segment and its prediction.
5. Add models under **Compare with** to see where models agree.

Example files are in `app/examples/`: four RAVDESS clips, a constructed English
sequence (neutral → happy → angry clips from one actor, which the final models
have seen in training), and a 60-second excerpt of *Məhəllə* (2003), a film not
used for any label. The excerpt was chosen automatically by speech-detector
coverage and was not reviewed by a person.

The timeline can also be produced from the command line:

```bash
python src/timeline.py data/raw/azerbaijani/source/Mehelle_2003_Film.wav \
    --start 990 --end 1050 --model bilingual4_svm --output timeline.png --csv timeline.csv
```

## Annotating more Azerbaijani data

Six batches of 100 unreviewed speech segments (1–10 s, mixed from all three
films) are in `data/processed/azerbaijani/annotation_batches/`.

```bash
streamlit run app/annotate_app.py
```

1. Pick a batch and type your annotator ID (`dilara`, `vusat`, `habib`).
2. Listen, type the speaker's name once, then click the emotion — or an
   exclusion reason. Every click is saved; you can stop at any time.
3. A second team member labels the **same batch** without looking at the first
   person's labels.
4. Compare and merge:
   ```bash
   python src/annotation_agreement.py batch_01 dilara habib
   python src/prepare_azerbaijani.py
   python src/run_experiments.py
   python src/make_figures.py
   ```

Only segments where both annotators chose the same emotion are used. The
report explains how many batches are needed and why; see the
*Data requirements* section of [`docs/REPORT.md`](docs/REPORT.md).
The original notebooks (`notebooks/Annotate_*.ipynb`) still work.

## ADA University film clips

The 396 film clips come from the Azerbaijani speech-emotion annotations of
Mammadli, Huseynova, Majid & Rustamov (ADA University, 2023; CSCI 2024,
Springer 2025, https://doi.org/10.1007/978-3-031-95130-5_24). They are used
for this project with the creators' permission. Only IDs, timestamps, labels
and validation results are committed.

```bash
python src/extract_ada_clips.py --source ~/Downloads/ALL_VOICES     # copy the 400 selected clips (stdlib only)
python src/import_ada_clips.py ADA_selected_clips \
    --chunks chunks_with_labels.csv --label-studio all_data.csv        # validate and import
```

The importer checks checksums, labels against both original exports, length,
loudness, clipping, speech content and duplicate audio. It excludes any clip
that fails a check: 4 near-silent clips were excluded. Results are in
`results/ada_validation.json` (per-clip details stay in the team's private files).

## Project layout

```text
app/
  streamlit_app.py           demo: upload, predict, timeline, compare models
  annotate_app.py            annotation tool for Azerbaijani segments
  examples/                  demo audio
data/
  raw/                       RAVDESS and the three films (Git LFS); ada_clips/ is local only
  processed/azerbaijani/     VAD manifests, annotations, clean manifest, batches,
                             ADA selection rules (ada_selection/README.md)
docs/                        report, presentation outline, requirements checklist
notebooks/                   original annotation and RAVDESS notebooks
results/
  experiments/*.json         raw results of every experiment
  tables/, figures/          generated tables and plots
  models/                    final trained models used by the demo
  RESULTS.md, data_report.md
src/
  datasets.py                loading, duplicate removal, speaker folds, film groups
  features.py                MFCC, prosody and log-Mel features
  models.py                  classical models with grouped tuning; log-Mel CNN
  evaluation.py              metrics, speaker bootstrap CIs, noise mixing
  run_experiments.py         all experiments and final models
  learning_curve.py          data-requirement curves
  efficiency_probe.py        latency / memory / size measurement
  inference.py, timeline.py  prediction on new audio, emotion timeline
  prepare_azerbaijani.py     clean manifest from human annotations
  import_label_studio.py     import an external Label Studio export (with permission)
  extract_ada_clips.py       copy the selected ADA clips from a local ALL_VOICES folder
  import_ada_clips.py        validate the ADA clips and add them to the manifest
  make_annotation_batches.py, annotation_agreement.py
  validate_data.py, make_figures.py, pretrained.py
  train.py, cross_language.py, segment_audio.py, ...   original pipeline (kept)
tests/                       pytest suite
```

The original `train.py`, `cross_language.py` and `results_batch2*/` are kept
for reference. `results_batch2/` used multi-speaker IDs as separate speakers
(speaker leakage) and both folders evaluate on 9–11 clips, so their numbers
are superseded by `results/`.

## Limitations

- On an unseen Azerbaijani film, all models are only slightly above guessing
  (best macro-F1 about 0.31–0.34 for 4 emotions; guessing gives 0.25), against
  0.63 on English. The ADA clips have no speaker IDs (so we hold out whole
  films) and single-annotator labels that we have not re-checked.
- Both corpora are acted. Nothing here is validated on real call-centre audio.
- Escalation detection is future work: there are no conversation-level
  escalation labels, so no escalation rule can be evaluated. The timeline shows
  predicted emotion over time only.
- The pretrained wav2vec 2.0 / HuBERT comparison is implemented but was not run.

## Citation and licence

RAVDESS: Livingstone, S. R., and Russo, F. A. (2018). The Ryerson Audio-Visual
Database of Emotional Speech and Song (RAVDESS). *PLOS ONE*, 13(5), e0196391.
https://doi.org/10.1371/journal.pone.0196391 — CC BY-NC-SA 4.0.

Azerbaijani film audio and annotations: see
[data/DATASET_RIGHTS.md](data/DATASET_RIGHTS.md).
