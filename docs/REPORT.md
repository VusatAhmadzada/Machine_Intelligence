# Emotion Recognition in Azerbaijani and English Speech

**ECE6210 Machine Intelligence · Group 3 · Final technical report**
Dilara Imamverdiyeva, Vusat Ahmadzada, Habib Hasanov

All numbers in this report come from `results/experiments/*.json`, produced by
`src/run_experiments.py` and `src/learning_curve.py`. Clip-validation figures
come from `results/ada_validation.json`. Tables in
[`results/RESULTS.md`](../results/RESULTS.md) give every run; this report
gives the main findings.

## 1. Engineering question

Can a machine-learning model recognise emotion from *how* something is said,
not what is said, in Azerbaijani and in English? How much worse does it get
when the training and test languages differ? And which model gives the best
trade-off between accuracy, robustness and cost on a CPU?

The motivation is emotion analysis of Azerbaijani customer-service calls.
We have no call-centre recordings, so this project works with acted English
speech and Azerbaijani film dialogue. Nothing here has been validated on real
calls.

Task: classify a speech segment of 0.5–11 s into one of four emotions:
neutral, happy, sad or angry. All four are used in both languages. Three-class
runs (without sad) are kept as a reference, because the first Azerbaijani
pilot had almost no sad clips.

## 2. Related work and how this project differs

Mammadli, Huseynova, Majid and Rustamov, *Cross-Linguistic Speech Emotion
Detection Using Convolutional Neural Networks*, CSCI 2024 (Springer, 2025,
pp. 299–310), is the closest study. According to its abstract, it trains a
CNN and evaluates it on Azerbaijani and English datasets, and finds that the
language of the dataset strongly affects performance. We could not open the
full text from the build environment. Check its dataset sizes, split protocol
and numbers against the paper before quoting them.

Our project does not reproduce that study. It differs in six ways:

| | Mammadli et al. (from the abstract) | This project |
|---|---|---|
| Question | Does the dataset's language affect CNN performance? | Within-, cross- and combined-language performance under one protocol |
| Models | CNN | Classical (LogReg, SVM, RF) on three feature sets vs. a log-Mel CNN |
| Evaluation | — | Speaker-independent folds, inner-fold tuning only, speaker-level bootstrap CIs |
| Robustness | — | White noise and real film background noise at 20–0 dB SNR |
| Cost | — | CPU latency, memory, model size and parameter count |
| Long audio | Single clips | Emotion timeline over long recordings (demo) |
| Data | Their Azerbaijani film annotations and English corpora | RAVDESS, our own *Qaynana* annotations and 396 validated clips from their annotations (with permission), split by film |

The team also obtained notebooks and, later, the original Label Studio
exports and pre-cut clips from the data pipeline behind that paper: about
7,400 segments from Azerbaijani films and series in six emotions. With the
creators' permission, we use **400 selected clips** (396 after validation).
We use their data and labels only, not their code or results. Their reported
numbers are not compared with ours, because the evaluation protocols differ:
we hold out whole films. [`EXTERNAL_DATASET_ADA_2023.md`](EXTERNAL_DATASET_ADA_2023.md)
describes the selection and validation.

## 3. Data

| | English | Azerbaijani |
|---|---|---|
| Source | RAVDESS speech (Livingstone & Russo, 2018) | *Qaynana* (1978), annotated by the team; 13 further films annotated at ADA University (Mammadli et al.) |
| Clips used | 1,439 (1,440 files; one exact duplicate removed); 671 in the 4 project classes | 441: 45 from *Qaynana* and 396 from the ADA annotations |
| Per class (4 emotions) | neutral 96, happy 191, sad 192, angry 192 | neutral 110, happy 115, sad 101, angry 115 |
| Speakers | 24 actors, 12 female / 12 male | *Qaynana*: 7 characters. ADA clips: **no speaker IDs**, so evaluation groups are 14 films |
| Labels | Acted categories (8; we use 4) | One annotator per clip, not re-checked by us; 3 multi-speaker *Qaynana* clips dropped |
| Rights | CC BY-NC-SA 4.0 | *Qaynana*: project-only permission. ADA: reuse permission from the creators, audio not redistributed (`data/DATASET_RIGHTS.md`) |

**How the ADA clips were chosen** (`data/processed/azerbaijani/ada_selection/README.md`):

- **Starting point:** all 7,377 annotated segments.
- **Recordings dropped:**
  - *Qaynana*, which is the same film as our own annotations, so the same
    voices could appear in training and test;
  - recordings whose source could not be identified;
  - the annotators' own acted recordings (personal data);
  - one task that duplicated another.
- **Segments kept:** one of the four labels, 1–8 s long, and not
  overlapping another labelled segment. Only segments whose pre-cut file
  was in the team's copy of the clips could be used (3,689 of 7,377 files).
- **Balance:** 100 per emotion, spread over 13 films. No film gives more
  than 19 clips of one emotion.

Validation (`src/validate_data.py`, `src/import_ada_clips.py`; full output in
[`results/data_report.md`](../results/data_report.md) and
`results/ada_validation.json`; per-clip details are in the team's private files):

- **English:**
  - All 1,443 Git LFS audio files match their checksums.
  - RAVDESS is 48 kHz; 5 files are stereo with identical channels, so they
    are mixed to mono. None is clipped.
  - **Duplicate:** `03-01-03-01-02-02-07.wav` is byte-identical to its first
    repetition. Both belong to the same actor, so this was not leakage, but
    the clip was counted twice. It is removed.
- **ADA clips, all 400 passed these checks:**
  - **Checksums:** every file matches the checksum written when it was
    exported.
  - **Labels:** every label equals the original label in both
    `chunks_with_labels.csv` and the Label Studio export.
  - **File-to-label mapping:** every clip's length matches its annotated
    time range to within 1 ms. A random pairing would match only 0.6% of the
    time, so each file belongs to its label.
  - **Format:** all clips are 44.1 kHz (348 stereo, 52 mono). They are mixed
    to mono and resampled to 16 kHz like every other clip.
- **ADA quality checks** (thresholds fixed before looking at the data):
  - 4 clips are excluded as near-silent (RMS below −45 dBFS), all from
    *Boyuk dayaq*.
  - No clip is clipped (more than 1% of samples at full scale) or mostly
    non-speech (WebRTC VAD below 30%). The median speech fraction is 0.90.
- **Duplicates:** no ADA clip repeats the audio of another clip or of a
  *Qaynana* clip. Each pair is screened by energy-envelope correlation and
  confirmed by waveform cross-correlation. One pair passed the screen; its
  waveforms do not match (correlation 0.55), so it was kept.
- **Speaker leakage in the old results:** `results_batch2/` treated speaker
  strings such as "Eli, Cennet" as separate speakers, so Cennet appeared in
  training and test. `src/prepare_azerbaijani.py` now drops multi-speaker
  clips and merges spelling variants of the same name.
- **Too few test clips in the old results:** they used one 75/25 split with
  9–11 test clips, so their scores (0.27–0.45 macro-F1) cannot support any
  conclusion.
- **No overlaps:** no labelled Azerbaijani segments overlap in time, and no
  film is in both the ADA clips and our own annotations.
- **No speaker or film on both sides of a split:** no speaker appears in
  more than one English fold or in both languages, and no Azerbaijani film
  appears in more than one fold.
- **Notes worth a second listen:** in *Qaynana*, three "happy" clips are
  singing in musical scenes, one "angry" clip starts with thunder, and one
  "sad" clip is noted as "panicking". The labels were left unchanged.
- **Windows paths fixed:** the manifests stored paths such as
  `C:\Users\...`, which failed on macOS. The loader now resolves them by
  file name.

## 4. Methods

**Preprocessing.** Audio is mixed to mono, resampled to 16 kHz and trimmed of
leading and trailing silence (30 dB below peak). Film segments are read
directly from the source WAV using their time stamps.

**Feature sets** (`src/features.py`):

- **MFCC (160 values):** mean and standard deviation of 40 MFCCs and their
  deltas.
- **Prosody (20 values):** pitch from YIN in semitones (mean, SD, 10th and
  90th percentile, slope), voiced fraction, log-energy statistics, ZCR,
  spectral centroid, roll-off and flatness, onset rate as a speaking-rate
  proxy, and duration.
- **MFCC + prosody (180 values).**
- **Log-Mel spectrogram:** 64 bands, 25 ms window, 10 ms hop. Used by the
  CNN.

**Models** (`src/models.py`):

- **Baseline:** majority class.
- **Classical models:** logistic regression, RBF SVM (Platt-calibrated so it
  outputs probabilities) and random forest (300 trees). All use class
  weighting, because neutral has half as many English clips as the other
  classes.
- **CNN:** a compact network on log-Mel input with four conv blocks
  (16-32-64-64 channels), global average + max pooling and one linear layer,
  61k parameters in total. It trains on random 3 s crops with SpecAugment-style
  masking and random gain, using AdamW, a cosine schedule and class-weighted
  cross-entropy. Longer clips are classified by averaging overlapping 3 s
  windows.
- **Pretrained embeddings:** frozen wav2vec 2.0 / HuBERT embeddings with
  logistic regression are implemented in `src/pretrained.py`, but were **not
  run** (section 9).

**Protocol.** No speaker is ever in both training and test.

- **English:** 6-fold CV with 4 actors per fold (2 female, 2 male).
  Hyperparameters are chosen by a 3-fold speaker-grouped search *inside* each
  training fold. CNN epochs are chosen by early stopping on held-out
  *training* actors.
- **Azerbaijani:** leave-one-film-out, 14 folds. The ADA clips have no
  speaker IDs, and an actor can appear in many scenes of a film. Holding out
  the whole film is therefore the smallest split that guarantees no test
  speaker is seen in training. It also keeps one film's recording and mixing
  chain on one side. Hyperparameters are chosen by a 3-fold film-grouped
  search inside each training fold. CNN epochs are chosen by early stopping
  on two held-out training films.
- **Cross-language:** train on every clip of one language, test on every clip
  of the other. Hyperparameters are tuned on the training language only.
- **Combined:** English plus the other Azerbaijani films, tested on the
  held-out film. English test folds are built the same way. Hyperparameters
  are fixed at the middle of the grid, so the added data is the only change.

**Metrics.** Accuracy, macro precision/recall/F1 (macro-F1 is the primary
metric because classes are imbalanced), per-class scores and confusion
matrices. 95% confidence intervals come from a bootstrap that resamples
*speakers* (English) or *films* (Azerbaijani), not clips, because clips from
one speaker or film are correlated. With 4 balanced classes, uniform
guessing gives a macro-F1 of about 0.25.

## 5. Experiments and what each one tests

| # | Experiment | Question |
|---|---|---|
| E1 | English within-language, 3 feature sets × 3 models + CNN | Which representation and model work best when data is adequate? |
| E2 | Azerbaijani within-language (leave-one-film-out) | How well does a model trained on some films recognise emotion in an unseen film? |
| E3 | English → Azerbaijani and Azerbaijani → English, with and without per-corpus normalisation | How much does performance drop across language and corpus, and can unsupervised normalisation recover it? |
| E4 | Combined training | Does adding English data help Azerbaijani, and does adding Azerbaijani hurt English? |
| E5 | Noise: white noise and film background at 20/10/5/0 dB | How robust is each model to conditions not seen in training? |
| E6 | CPU efficiency of the final models | Latency, memory, size: which model meets deployment constraints? |
| E7 | Learning curves (clips per class, number of speakers) | How much Azerbaijani data should be annotated? |

## 6. Results

### E1 — English (4 emotions, 671 clips, 24 speakers)

| Model | MFCC | Prosody | MFCC + prosody |
|---|---|---|---|
| Logistic regression | 0.597 | 0.592 | 0.634 [0.60, 0.67] |
| SVM (RBF) | 0.599 | 0.589 | 0.635 [0.60, 0.67] |
| Random forest | 0.632 | 0.578 | 0.636 [0.59, 0.67] |
| CNN (log-Mel) | | | 0.573 [0.54, 0.61] |
| Majority | | | 0.111 |

Macro-F1. All three classical models reach about 0.63–0.64 on the combined
features, and their intervals overlap almost completely. Combining MFCC and
prosody helps the linear models by about 0.04 over either set alone. The CNN
is about 0.06 lower.

As a reference, the 8-class RAVDESS task gives 0.52 (logistic regression) and
the 3-class task gives 0.74.

![](../results/figures/english_feature_model.png)

**Confusions.** For the classical models, angry is easiest (F1 0.80–0.82)
and neutral hardest (0.41–0.48). Neutral is mostly confused with sad: both
are low-arousal, with low pitch and low energy. The CNN makes a different
error: 33% of happy clips become angry, a confusion between two high-arousal
classes. This matches the usual finding that acoustic features capture
arousal much better than valence.

![](../results/figures/confusion_matrices.png)

### E2 — Azerbaijani (4 emotions, 441 clips, 14 films, leave-one-film-out)

| Model | MFCC | Prosody | MFCC + prosody |
|---|---|---|---|
| Logistic regression | 0.282 | 0.311 [0.27, 0.35] | 0.307 [0.27, 0.35] |
| SVM (RBF) | 0.273 | 0.232 | 0.264 [0.22, 0.32] |
| Random forest | **0.315** [0.26, 0.36] | 0.297 | 0.302 [0.25, 0.35] |
| CNN (log-Mel) | | | 0.289 [0.24, 0.33] |
| Majority | | | 0.124 |

Macro-F1 with 95% film-bootstrap intervals. 3-class reference (neutral,
happy, angry): logistic regression 0.444 [0.36, 0.51], SVM 0.426, random
forest 0.418, CNN 0.389, majority 0.196 (uniform guessing about 0.33).

![](../results/figures/azerbaijani_feature_model.png)

- **On an unseen film, every model is only slightly better than guessing.**
  - The best scores are 0.31–0.32 (random forest on MFCC, logistic
    regression on prosody). Uniform guessing gives 0.25.
  - Three models have intervals that only just exclude 0.25 (lower bounds
    0.26–0.27).
  - The five best models cannot be told apart.
  - Scores vary a lot between films: the standard deviation of per-fold
    macro-F1 is 0.08–0.12.
- **Sad is the hardest class** (per-class F1 0.15–0.29). The confusion
  matrices are close to uniform: the random forest recalls only 20–42% of
  each class, and its errors spread over all other classes.
- **Why the scores are low: the classes barely differ acoustically in the
  film clips.**
  - Pitch: the class means of the ADA clips span only 11.5–13.4 semitones
    (re 100 Hz). In RAVDESS they span 8.2–14.3.
  - Spectral centroid: 1.94–2.04 kHz in the ADA clips, against 1.59–2.05 kHz
    in RAVDESS.
  - Log-energy: −3.73 to −3.47 in the ADA clips, against −5.52 to −3.81 in
    RAVDESS.
  - Likely reasons:
    - Film dialogue is mixed with music and effects, and is normalised by
      the film's sound mix.
    - Labels were given by one annotator watching the scene, so context may
      have shaped them.
    - The 13 films span 1958–2001 and include an animation.
  - **The low scores are not a data-handling error.** The file-to-label
    mapping is confirmed (section 3), and the same code reaches 0.63 on
    English.
- **Comparison with the first pilot.** The earlier 3-class result of 0.57
  came from leave-one-speaker-out *within one film* (*Qaynana*). There, test
  speakers shared the training film's recording chain and scenes. The
  film-level split here is stricter and closer to deployment on new audio.
  Its 3-class result of 0.44 is lower but more trustworthy.

The confusion-matrix figure under E1 includes the Azerbaijani random forest
and the best English → Azerbaijani model.


### E3/E4 — Cross-language and combined training (4 emotions)

| Model | EN→EN | AZ→AZ | EN→AZ | EN→AZ, corpus norm | AZ→EN | AZ→EN, corpus norm | EN+AZ→AZ | EN+AZ→AZ, corpus norm | EN+AZ→EN |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.634 | 0.307 | 0.185 | **0.320** | 0.262 | 0.392 | 0.315 | **0.344** | 0.553 |
| SVM | 0.635 | 0.264 | 0.166 | 0.284 | 0.121 | 0.280 | 0.247 | 0.278 | 0.536 |
| Random forest | 0.636 | 0.302 | **0.252** | 0.250 | 0.226 | **0.439** | 0.304 | 0.307 | **0.635** |
| CNN | 0.573 | 0.289 | 0.217 | — | 0.261 | — | 0.309 | — | — |

Macro-F1. Arrows read training language → test language. Within-language
columns use the protocols of E1 and E2. Intervals and the 3-class
reference table are in `results/RESULTS.md`.

![](../results/figures/cross_language_matrix.png)

- **English → Azerbaijani falls to guessing level without normalisation**
  (0.17–0.25). Logistic regression and the SVM predict "sad" for 79% of the
  Azerbaijani clips. Relative to RAVDESS, every film clip looks low-arousal
  and dark: the film audio lacks the quiet-to-loud and low-to-high pitch
  contrasts that separate RAVDESS classes.
- **Per-corpus normalisation recovers part of the gap.** Standardising each
  corpus's features with its own mean and variance uses no labels.
  - English → Azerbaijani: logistic regression reaches 0.320 [0.27, 0.35].
    That equals training on Azerbaijani itself (0.31).
  - Azerbaijani → English: 0.39 (logistic regression) and 0.44
    [0.41, 0.46] (random forest), up from 0.12–0.26.
  - This supports the explanation that a corpus-level shift (recording,
    mixing, voices, style) dominates. Language cannot be separated from
    these differences.
  - In deployment it would need a batch of unlabelled audio from the target
    corpus.
- **Combined training helps Azerbaijani a little, and only with
  normalisation.** Logistic regression on English + other films with corpus
  normalisation gives **0.344 [0.31, 0.38]**, the best Azerbaijani result in
  the project. The same model trained on Azerbaijani only, with the same
  fixed hyperparameters, gives 0.295. The intervals overlap.
- **Adding Azerbaijani data hurts English for the linear models.** Logistic
  regression falls from 0.625 to 0.553 and the SVM from 0.623 to 0.536
  (same fixed hyperparameters). The random forest is unaffected (0.633 →
  0.635). The film clips pull the class boundaries of the linear models
  toward a distribution where the classes overlap.
- **The CNN transfers worst** (0.22 and 0.26). It learns spectral detail
  specific to each corpus's recordings.
- **3-class reference:** English → Azerbaijani 0.26–0.38, or 0.36–0.40 with
  normalisation; Azerbaijani → English 0.19–0.36, or 0.47–0.51 with
  normalisation.

### E5 — Noise robustness (English, 4 emotions, trained on clean audio)

| Condition | LogReg | SVM | RF | CNN |
|---|---|---|---|---|
| Clean | 0.634 | 0.635 | 0.636 | 0.573 |
| White noise, 20 dB | 0.219 | 0.110 | 0.312 | **0.499** |
| White noise, 5 dB | 0.171 | 0.111 | 0.238 | **0.278** |
| Film background, 20 dB | 0.475 | 0.421 | 0.496 | **0.525** |
| Film background, 5 dB | 0.337 | 0.317 | 0.356 | **0.426** |

![](../results/figures/noise_robustness.png)

The ranking flips under noise.

- **White noise at only 20 dB SNR breaks the classical models.** The SVM
  falls to the majority-class level (0.11), because it predicts one class for
  everything. Broadband noise fills the quiet, high-frequency regions that
  MFCC statistics, ZCR, flatness and the voicing estimate depend on, so every
  clip moves outside the training distribution. The CNN keeps 0.50.
- **Film background is less damaging.** It is 67 s of real music and
  ambience taken from non-speech parts of *Məhəllə*. The CNN still degrades
  most gracefully.

For noisy deployments such as phone calls, this matters more than the 0.06
clean-speech gap. A practical next step is noise-augmented training.

### E6 — CPU cost of the final models

| Model | File | Parameters | Training (incl. tuning) | Latency per clip (median) | Real-time factor | Memory after load / peak |
|---|---|---|---|---|---|---|
| LogReg (MFCC + prosody) | 9 KB | 724 | 0.2 s | 15.9 ms | 0.008 | 14 / 22 MB |
| SVM | 886 KB | 110k support-vector values | 0.8 s | 17.2 ms | 0.009 | 16 / 24 MB |
| Random forest | 7.5 MB | 55k tree nodes | 12.3 s | 60.7 ms | 0.031 | 37 / 45 MB |
| CNN | 252 KB | 60,916 | 45 s | **4.1 ms** | **0.002** | 22 / 47 MB |
| Bilingual SVM (EN + AZ, 1,112 clips) | 1.6 MB | 194k support-vector values | 2.1 s | 15.8 ms | 0.008 | 17 / 25 MB |
| Bilingual CNN (EN + AZ, 1,112 clips) | 252 KB | 60,916 | 125 s | 4.0 ms | 0.002 | 22 / 47 MB |

Measured with 2 CPU cores on Linux x86-64, single-clip inference, 50 clips
with a mean length of 1.9 s after trimming. Memory is measured in a fresh
process, relative to the process before loading the model.

Every model runs more than 30 times faster than real time. Cost depends on
the stage, not on model complexity:

- **Classical models are dominated by feature extraction.** About 15 ms of
  each clip goes to pitch tracking with YIN; the classifier itself takes
  0.3–1 ms.
- **The CNN is the fastest end to end.** Its input is just a Mel
  spectrogram, and the network is small. The bilingual SVM's size grows with
  its training set (more support vectors); the CNN's does not.
- **The random forest is the largest and slowest,** with no accuracy gain.

For an embedded or phone-side system, the CNN or the logistic regression
(9 KB) would be the choices.

### E7 — How much data is needed

On English, with fixed hyperparameters and speaker-independent test folds:

| Training clips per class | 5 | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|---|
| Macro-F1 | 0.51 | 0.58 | 0.64 | 0.69 | 0.73 | 0.74 |

| Training speakers | 2 | 4 | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|
| Macro-F1 | 0.55 | 0.60 | 0.68 | 0.71 | 0.73 | 0.74 |

![](../results/figures/learning_curve.png)

Performance levels off at about **80 clips per class**, and 40 per class
already reaches 94% of the plateau. **Speaker variety** matters as much as
clip count: at least **12–16 speakers** are needed.

The Azerbaijani set now has 101–115 clips per class, beyond the English
plateau of about 80. It still scores only about 0.31 (E2). For film audio, the
limiting factor is therefore not the number of clips. It is the variability
between films and, probably, label noise (section 9).

## 7. Emotion timeline for long recordings

`src/timeline.py` and the demo do four things:
1. Split a recording into speech segments with WebRTC VAD (0.8–4 s), falling
   back to fixed windows when no speech is detected.
2. Classify each segment.
3. Plot each class's probability against time, with a band showing the top
   label.
4. Average the segment probabilities, weighted by duration, for an overall
   label.

![](../results/figures/timeline_mehelle_excerpt.png)

The example is a 60 s excerpt of *Məhəllə*, a film never used for labels,
classified with the 4-class bilingual SVM. These predictions are **not
verified**: the excerpt has no labels. Given E2, Azerbaijani timeline
predictions should be read as rough indications only.

**Escalation detection is future work.** Detecting escalation would need
conversation-level labels marking where escalation starts, and a definition
the annotators agree on. Without them, any threshold on the "angry" curve
would be unvalidated, so the timeline shows predictions only.

## 8. Data requirements and annotation plan

This plan was written for the project's own films, before the ADA clips were
added. Those clips met the clip-count targets below (101–115 per class)
without lifting film-level scores (E2). The main lesson is that **label
quality and speaker information** now matter more than volume. The
two-annotator workflow below addresses label quality, and the speaker names
it records address speaker information. The first priority is to double-label
a sample of ADA clips to measure agreement.

The learning curves suggest targets of **≥ 80 clips per emotion from ≥ 12
speakers**, with no speaker above about 25% of a class. These figures assume
the rates seen in the first 100 *Qaynana* reviews:
- 65% of candidates of 1 s or longer are usable;
- of the usable clips, 24% are neutral, 36% happy, 33% angry and 7% sad;
- an assumed 75% agreement between two annotators (to be measured).

| Goal | Extra usable clips | Candidates to review | Batches of 100 | Team time (2 annotators, about 20 s per segment) |
|---|---|---|---|---|
| Minimum: 40 per class (neutral, happy, angry) | about 120 | about 250 | 3 | about 3 h |
| **Recommended: 80 per class (neutral, happy, angry)** | about 280 | about 580 | **6** | **about 6–7 h** |
| 80 sad clips | 77 | about 2,350 by random sampling | — | Not practical; search for sad scenes in *Ögey Ana* (a drama) instead |

Neutral is the limiting class: it is the rarest of the three. The six batches
in `data/processed/azerbaijani/annotation_batches/` are ready. Each mixes all
three films, which gives many more speakers than *Qaynana* alone.

How the team should run it:
1. Run `streamlit run app/annotate_app.py`.
2. Two people label the same batch independently.
3. Run `python src/annotation_agreement.py batch_01 <name1> <name2>`, which
   reports Cohen's kappa and keeps only clips where both chose the same
   emotion.
4. Rerun `src/prepare_azerbaijani.py`, `src/run_experiments.py` and
   `src/make_figures.py`.

## 9. Limitations and threats to validity

- **No speaker IDs for the ADA clips.** Holding out whole films guarantees
  speaker independence. However, it cannot balance speakers within a film,
  and some films contribute far more clips than others (4–52).
- **Single-annotator labels.** Each Azerbaijani clip was labelled by one
  person, and we did not re-check the ADA labels. Label noise probably
  limits the Azerbaijani scores, and we cannot measure it without a second
  annotation.
- **The selection is not a random sample.** Only clips present in the team's
  copy of the pre-cut files could be used (about half). *Basabas* has no
  happy clips and *Kazbek qutusu* no sad clips.
- **Language is confounded with other differences.** The corpora differ in
  language, but also in recording conditions, sound mixing, era, acting
  style and speakers. "Cross-language" drops include all of these.
- **Acted speech only.** Both datasets are acted, so results do not show
  performance on spontaneous or call-centre speech. RAVDESS uses only two
  sentences, which makes it lexically trivial.
- **The CNN is untuned.** It was trained once per fold with early stopping;
  architecture and learning rate were not searched.
- **Pretrained encoders were not evaluated.** wav2vec 2.0 / HuBERT embeddings
  are implemented and tested with a randomly initialised model only. Hugging
  Face was not reachable from the build environment. To run them:
  `pip install transformers` and
  `python src/run_experiments.py --only within_english within_azerbaijani --pretrained facebook/wav2vec2-base`.
- **The ADA audio is not in the repository.** Rerunning the Azerbaijani
  experiments needs the 396 clips in `data/raw/azerbaijani/ada_clips/`. The
  saved results and models do not.
- **Library versions.** Saved models depend on scikit-learn and PyTorch
  versions. If loading fails, run
  `python src/run_experiments.py --only final_models`.

## 10. Future work

1. Double-label a sample of the ADA clips (for example 100) with two team
   members, using the annotation app, to measure agreement and label noise.
   If agreement is low, keep only agreed clips and rerun. Ask the ADA
   authors whether speaker or character names exist.
2. Run the pretrained-encoder experiment, which is expected to help most on
   the small Azerbaijani set.
3. Noise-augmented training and per-speaker feature normalisation.
4. Escalation: define it with the team, label conversation-level onsets in
   film scenes, then evaluate an onset detector on the timeline (missed
   detections, false alarms, delay).
5. Permission-cleared call-centre recordings, to test the original
   motivation.

## 11. Reproducibility

Every result is regenerated by:

```bash
python src/import_ada_clips.py <ADA export folder> --chunks chunks_with_labels.csv --label-studio all_data.csv
python src/prepare_azerbaijani.py
python src/validate_data.py
python src/run_experiments.py
python src/learning_curve.py
python src/make_figures.py
```

Seeds are fixed (42). The full run takes about 90 minutes on 2 CPU cores,
most of it the 14-fold Azerbaijani CNN runs. English results are identical
to the earlier run, which confirms determinism. `pytest` runs 56 tests.
Without the private ADA files, 2 of them are skipped; without the Git LFS
audio, 1 more is skipped.

The first command needs the team's private ADA files (the exported clips,
`ada_selection.csv` and the original exports). They are not published,
because the creators gave permission to reuse the data, not to publish it.

## 12. AI-use disclosure

The team used Claude (Anthropic) to:
- analyse the repository;
- write most of the new code (experiments, models, demo, annotation tools,
  tests);
- run the experiments;
- draft this report.

All annotations are the team's own. The team reviewed the code and results
and is responsible for the submission. Adjust this statement to match the
course AI-use policy and your own contributions.
