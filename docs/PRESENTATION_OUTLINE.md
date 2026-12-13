# Final presentation outline

The repository has no separate final-presentation brief. This outline covers
the project elements required by the syllabus (engineering question, dataset,
baseline, validation procedure, quantitative results, computation/memory/
latency) and reuses the mid-semester format: about 8 minutes of talk, 5–10
slides plus a title slide, numbered slides, one idea per slide, labelled axes,
and an AI-use note on the last slide. Change the timing if the instructor
announces a different format.

Suggested split: Dilara, slides 1–4 · Vusat, slides 5–7 · Habib, slides 8–10
(about 2:40 each).

| # | Slide | Content | Visual |
|---|---|---|---|
| 1 | Title | AI-Based Emotion Recognition in Azerbaijani and English Speech. One sentence: we compare how well ML recognises emotion from the voice in two languages, and what it costs on a CPU. Names. | Waveform from the mid-semester deck |
| 2 | Engineering question | Same sentence, different emotion. Three questions: (1) how well does each language work, (2) what happens across languages, (3) which model fits CPU constraints? Motivation: Azerbaijani call centres; not validated on calls. | Two-waveform illustration |
| 3 | Data | RAVDESS: 1,439 clips, 24 actors (one duplicate removed). Azerbaijani: 45 labelled film clips, 7 speakers, one annotator. Validation findings: leakage in old results fixed, Windows paths fixed, sad unusable. | Table of the two datasets; `results/data_report.md` |
| 4 | Method and protocol | Features (MFCC, prosody, log-Mel). Models (majority, LogReg, SVM, RF, CNN). Speaker-independent folds, tuning only inside training folds, speaker-bootstrap CIs, macro-F1. | Pipeline diagram (reuse the mid-semester workflow) |
| 5 | English results | MFCC + prosody classical models ≈ 0.63–0.64 macro-F1 (4 classes); CNN 0.57; majority baseline 0.11. Neutral↔sad (classical) and happy↔angry (CNN) confusions = arousal vs valence. | `results/figures/english_feature_model.png`, confusion matrices |
| 6 | Azerbaijani and cross-language | AZ→AZ best 0.57 (prosody LogReg) but wide CIs. EN→AZ drops; the SVM and RF predict "happy" for almost everything. Reason: AZ neutral pitch ≈ EN happy pitch. Per-corpus normalisation recovers 0.46–0.52. Combined training helps AZ without hurting EN. | `results/figures/cross_language_matrix.png` |
| 7 | Noise robustness | White noise at 20 dB collapses the classical models (SVM 0.11); the CNN keeps 0.50. Film background is milder. Ranking flips under noise. | `results/figures/noise_robustness.png` |
| 8 | Computation, memory, latency | All models run >30× faster than real time on 2 CPU cores. CNN: 4 ms, 61k parameters, 252 KB. LogReg: 9 KB, 15 ms (feature extraction dominates). RF: 7.5 MB, 63 ms. Model choice depends on constraints. | Efficiency table |
| 9 | Data needs and demo | Learning curves: about 80 clips per class and ≥12 speakers. Annotation plan: 6 batches, about 6–7 team hours. Live demo: upload audio → prediction, confidences, timeline. Escalation = future work (no labels). | `results/figures/learning_curve.png`, demo screenshot or live demo |
| 10 | Conclusion and AI use | Three takeaways: (1) features + linear models are strong and cheap on clean speech; (2) cross-corpus shift, not just language, drives the Azerbaijani drop; (3) the CNN is the most noise-robust and fastest. Limitations. AI-use disclosure naming Claude and what it did. | — |

## Questions to prepare for

- **Why macro-F1 and not accuracy?** The classes are imbalanced (English
  neutral has half the clips), and a majority-class model gets 29% accuracy
  but only 0.11 macro-F1.
- **How do you know there is no leakage?** No speaker is in both training and
  test in any experiment. Hyperparameters and CNN epochs are chosen only on
  training speakers. The old `results_batch2` leakage was found and fixed.
- **Is the Azerbaijani result reliable?** Only as a pilot. Five test speakers
  give 95% intervals about 0.3–0.4 wide, and the models cannot be ranked.
  That is why the learning curves and the annotation plan exist.
- **Is the drop caused by language?** It is not separable from recording,
  voice and acting differences. The pitch shift and the effect of per-corpus
  normalisation point to corpus shift as a large part of it.
- **Why not wav2vec 2.0?** It is implemented, but the build environment could
  not download the weights. It can be run with one command (see the README).
- **What about escalation?** There are no conversation-level labels, so it
  cannot be validated. The timeline shows predicted emotion over time only.
