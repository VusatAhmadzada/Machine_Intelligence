# Emotion Recognition in Azerbaijani and English Speech

**ECE6210 Machine Intelligence · Group 3 · Final technical report**
Dilara Imamverdiyeva, Vusat Ahmadzada, Habib Hasanov

All numbers in this report come from `results/experiments/*.json`, produced by
`src/run_experiments.py` and `src/learning_curve.py`. Tables in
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
neutral, happy, sad or angry. Comparisons that involve Azerbaijani use three
of them: neutral, happy and angry (section 3).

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
| Data | Existing corpora | New annotation pipeline for Azerbaijani film audio, with agreement checks |

The team also obtained five notebooks from what appears to be the data
pipeline behind that paper. They describe about 7,400 Label Studio segments
from Azerbaijani films and series, plus acted recordings, in six emotions.
The audio and full labels were stored privately and are not available.
[`EXTERNAL_DATASET_ADA_2023.md`](EXTERNAL_DATASET_ADA_2023.md) records what
was found, what to request and how to import the data. Nothing from those
notebooks is used in this report.

## 3. Data

| | English | Azerbaijani |
|---|---|---|
| Source | RAVDESS speech (Livingstone & Russo, 2018) | *Qaynana* (1978); *Ögey Ana* (1958) and *Məhəllə* (2003) are not yet labelled |
| Clips used | 1,439 (1,440 files; one exact duplicate removed) | 45 labelled clips (42 in the three shared classes) |
| Speakers | 24 actors, 12 female / 12 male | 7 characters; Cennet alone has 26 clips |
| Labels | Acted categories (8; we use 4) | One annotator, four labels; 3 multi-speaker clips dropped |
| Rights | CC BY-NC-SA 4.0 | Project-only permission (`data/DATASET_RIGHTS.md`) |

Validation (`src/validate_data.py`, full output in
[`results/data_report.md`](../results/data_report.md)):

- All 1,443 audio files match their Git LFS checksums. RAVDESS is 48 kHz;
  5 files are stereo with identical channels, so they are mixed to mono.
  None is clipped.
- **Duplicate:** `03-01-03-01-02-02-07.wav` is byte-identical to its first
  repetition. Both belong to the same actor, so this was not leakage, but
  the clip was counted twice. It is removed.
- **Speaker leakage in the old results:** `results_batch2/` treated speaker
  strings such as "Eli, Cennet" as separate speakers, so Cennet appeared in
  training and test. `src/prepare_azerbaijani.py` now drops multi-speaker
  clips and merges spelling variants such as `Ilqar_(friend-of-Ayaz)` and
  `Ilqar_(friend_of_Ayaz)`.
- **Too few test clips:** the old Azerbaijani results used one 75/25 split
  with 9–11 test clips, so their scores (0.27–0.45 macro-F1) cannot support
  any conclusion.
- No labelled Azerbaijani segments overlap in time. No speaker appears in
  more than one English fold or in both languages.
- **Sad is not usable for Azerbaijani:** only 3 sad clips exist, from 2
  speakers, so its recall cannot be estimated.
- **Notes worth a second listen:** three "happy" clips are singing in musical
  scenes, one "angry" clip starts with thunder, and one "sad" clip is noted as
  "panicking". The labels were left unchanged.
- Only 19% of reviewed candidates shorter than 1 s were usable, against 65%
  of those 1 s or longer. The new annotation batches therefore use 1–10 s
  candidates.
- **Fixed:** the manifests stored Windows paths (`C:\Users\...`), which
  failed on macOS. The loader now resolves them by file name.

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
- **Azerbaijani:** leave-one-speaker-out. Hyperparameters are fixed in
  advance, because 4–6 training speakers are too few to tune on.
- **Cross-language:** train on every clip of one language, test on every clip
  of the other.
- **Combined:** English plus the other Azerbaijani speakers, tested on the
  held-out Azerbaijani speaker. Likewise for English test folds.

**Metrics.** Accuracy, macro precision/recall/F1 (macro-F1 is the primary
metric because classes are imbalanced), per-class scores and confusion
matrices. 95% confidence intervals come from a bootstrap that resamples
*speakers*, not clips, because clips from one speaker are correlated.

## 5. Experiments and what each one tests

| # | Experiment | Question |
|---|---|---|
| E1 | English within-language, 3 feature sets × 3 models + CNN | Which representation and model work best when data is adequate? |
| E2 | Azerbaijani within-language (LOSO) | What can 42 clips from 5 speakers support? |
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

### E2 — Azerbaijani (3 emotions, 42 clips, 5 speakers)

The best result is logistic regression on prosody: 0.569, interval
[0.45, 0.78]. Logistic regression on MFCC + prosody gives 0.446, the CNN
0.463 and the majority baseline 0.136. Every model beats the majority
baseline, but the intervals of all non-trivial models overlap. **The data
cannot rank the models.**

The 20-value prosody set does best, which is expected with this little data.
The SVM is the weakest (0.24–0.30). Angry recall is low (20% for LogReg
MFCC + prosody) because 11 of the 15 angry clips belong to Cennet; when she
is the held-out speaker, only 4 angry clips remain for training.

### E3/E4 — Cross-language and combined training (3 emotions)

| Model | EN→EN | AZ→AZ | EN→AZ | EN→AZ, corpus norm | AZ→EN | AZ→EN, corpus norm | EN+AZ→AZ | EN+AZ→EN |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.739 | 0.446 | **0.494** | 0.446 | 0.425 | 0.510 | 0.492 | 0.742 |
| SVM | 0.737 | 0.285 | 0.322 | 0.458 | 0.416 | 0.500 | 0.475 | 0.740 |
| Random forest | 0.738 | 0.422 | 0.230 | **0.493** | 0.432 | **0.520** | **0.506** | 0.737 |
| CNN | 0.674 | 0.463 | 0.271 | — | 0.394 | — | 0.296 | — |

Macro-F1. Arrows read training language → test language. Within-language
columns use the protocols of E1 and E2; intervals are in `results/RESULTS.md`.

![](../results/figures/cross_language_matrix.png)

- **English → Azerbaijani is a large drop:** from 0.74 to 0.23–0.49. The
  flexible models fail badly. The SVM predicts "happy" for 37 of 42
  Azerbaijani clips, and the random forest for 40. Logistic regression, which
  its inner search set to strong regularisation (C = 0.01), transfers best
  (0.494). That is as good as training on Azerbaijani itself, but the
  interval [0.43, 0.65] is wide.
- **Why the drop happens:** feature means show that Azerbaijani *neutral*
  speech has a mean pitch of 13.6 semitones (re 100 Hz) and a spectral
  centroid of 1.89 kHz. That is close to English *happy* (13.7 st, 1.84 kHz),
  not English neutral (8.2 st, 1.59 kHz). The order neutral < happy < angry
  holds within each language, but the whole Azerbaijani distribution is
  shifted. The likely causes are different voices (Cennet is a
  high-pitched, expressive character), film recording and mixing, and
  theatrical acting style. Language alone cannot be separated from these.
- **Per-corpus normalisation helps the flexible models.** Standardising each
  corpus's features with its own mean and variance uses no labels.
  English → Azerbaijani rises to 0.46–0.49 for SVM and RF, and
  Azerbaijani → English to 0.50–0.52 for all three models. This supports
  the shift explanation. It does not help logistic regression on
  English → Azerbaijani, and it would need care in deployment (it needs a
  batch of unlabelled target audio).
- **Azerbaijani → English is 0.39–0.43** from just 42 training clips, rising
  to 0.50–0.52 with normalisation.
- **Combined training** raises Azerbaijani results for SVM (0.29 → 0.48) and
  RF (0.42 → 0.51) and leaves English unchanged (0.74). With 5 Azerbaijani
  speakers the intervals still overlap.
- **The CNN transfers worst** (0.27, 0.39, 0.30). It learns spectral detail
  specific to RAVDESS's studio recordings.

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
| LogReg (MFCC + prosody) | 9 KB | 724 | 0.2 s | 15.5 ms | 0.008 | 15 / 23 MB |
| SVM | 886 KB | 110k support-vector values | 0.9 s | 16.2 ms | 0.008 | 16 / 24 MB |
| Random forest | 7.5 MB | 55k tree nodes | 12.4 s | 62.8 ms | 0.032 | 37 / 45 MB |
| CNN | 252 KB | 60,916 | 46 s | **4.1 ms** | **0.002** | 22 / 46 MB |

Measured with 2 CPU cores on Linux x86-64, single-clip inference, 50 clips
with a mean length of 1.9 s after trimming. Memory is measured in a fresh
process, relative to the process before loading the model.

Every model runs more than 30 times faster than real time. Cost depends on
the stage, not on model complexity:

- **Classical models are dominated by feature extraction.** About 15 ms of
  each clip goes to pitch tracking with YIN; the classifier itself takes
  0.4–1 ms.
- **The CNN is the fastest end to end.** Its input is just a Mel
  spectrogram, and the network is small.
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

The Azerbaijani set has 11–16 clips per class and, in effect, 1–2 dominant
speakers. Those are the conditions where these curves are steepest.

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
classified with the bilingual SVM. These predictions are **not verified**:
the excerpt has no labels.

**Escalation detection is future work.** Detecting escalation would need
conversation-level labels marking where escalation starts, and a definition
the annotators agree on. Without them, any threshold on the "angry" curve
would be unvalidated, so the timeline shows predictions only.

## 8. Data requirements and annotation plan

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

- **Small Azerbaijani set.** 42 clips, 5 speakers, one film, one annotator.
  All Azerbaijani conclusions are tentative; the confidence intervals are the
  honest summary.
- **Language is confounded with other differences.** The two datasets differ
  in language, but also in recording conditions, acting style and speakers.
  "Cross-language" drops include all of these.
- **Acted speech only.** Both datasets are acted, so results do not show
  performance on spontaneous or call-centre speech. RAVDESS uses only two
  sentences, which makes it lexically trivial.
- **Hyperparameters for Azerbaijani were fixed, not tuned.** A tuned model
  might do better, but tuning on 4–6 speakers would overfit.
- **The CNN is untuned.** It was trained once per fold with early stopping;
  architecture and learning rate were not searched. A tuned CNN might close
  the clean-speech gap.
- **Pretrained encoders were not evaluated.** wav2vec 2.0 / HuBERT embeddings
  are implemented and tested with a randomly initialised model only. Hugging
  Face was not reachable from the build environment. To run them:
  `pip install transformers` and
  `python src/run_experiments.py --only within_english within_azerbaijani --pretrained facebook/wav2vec2-base`.
- **Library versions.** Saved models depend on scikit-learn and PyTorch
  versions. If loading fails, run
  `python src/run_experiments.py --only final_models`.

## 10. Future work

1. Ask the ADA authors for permission and their Label Studio exports and
   audio (`docs/EXTERNAL_DATASET_ADA_2023.md`). Also annotate the six
   batches with two annotators, then rerun everything. More Azerbaijani data
   is the single most valuable step.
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
python src/prepare_azerbaijani.py
python src/validate_data.py
python src/run_experiments.py
python src/learning_curve.py
python src/make_figures.py
```

Seeds are fixed (42). The full run takes about 35 minutes on 2 CPU cores.
`pytest` runs 47 tests.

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
