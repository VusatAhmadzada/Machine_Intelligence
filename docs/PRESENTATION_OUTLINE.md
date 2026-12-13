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
| 3 | Data | RAVDESS: 1,439 clips, 24 actors (one duplicate removed). Azerbaijani: 441 film clips from 14 films (45 *Qaynana* + 396 ADA University clips, with permission and attribution), all 4 emotions. Clip checks: checksums, labels against both exports, lengths match to 1 ms; 4 near-silent clips excluded. No speaker IDs, so whole films are held out. | Table of the two datasets; `results/data_report.md` |
| 4 | Method and protocol | Features (MFCC, prosody, log-Mel). Models (majority, LogReg, SVM, RF, CNN). English: actor-independent folds. Azerbaijani: leave-one-film-out. Tuning only inside training folds, bootstrap CIs over actors/films, macro-F1. | Pipeline diagram (reuse the mid-semester workflow) |
| 5 | English results | MFCC + prosody classical models ≈ 0.63–0.64 macro-F1 (4 classes); CNN 0.57; majority baseline 0.11. Neutral↔sad (classical) and happy↔angry (CNN) confusions = arousal vs valence. | `results/figures/english_feature_model.png`, confusion matrices |
| 6 | Azerbaijani and cross-language | Unseen film, 4 emotions: best 0.31–0.32 (guessing 0.25, majority 0.12); classes barely differ acoustically in film audio. EN→AZ falls to guessing (linear models predict "sad" for 79% of clips); per-corpus normalisation gives 0.32. Best AZ result: EN + AZ training with normalisation, 0.34. Adding AZ hurts English for the linear models (0.63 → 0.55). | `results/figures/cross_language_matrix.png`, `results/figures/azerbaijani_feature_model.png` |
| 7 | Noise robustness | White noise at 20 dB collapses the classical models (SVM 0.11); the CNN keeps 0.50. Film background is milder. Ranking flips under noise. | `results/figures/noise_robustness.png` |
| 8 | Computation, memory, latency | All models run >30× faster than real time on 2 CPU cores. CNN: 4 ms, 61k parameters, 252 KB. LogReg: 9 KB, 16 ms (feature extraction dominates). RF: 7.5 MB, 61 ms. Model choice depends on constraints. | Efficiency table |
| 9 | Data needs and demo | English learning curves plateau at about 80 clips per class; Azerbaijani now has 101–115 per class but still scores low, so label quality and film variety matter more than volume. Live demo: upload audio → prediction, confidences, timeline (4-class bilingual models). Escalation = future work (no labels). | `results/figures/learning_curve.png`, demo screenshot or live demo |
| 10 | Conclusion and AI use | Three takeaways: (1) features + linear models are strong and cheap on clean acted speech; (2) on unseen Azerbaijani films every model is barely above guessing, and corpus shift, not just language, drives the cross-language drop; (3) the CNN is the most noise-robust and fastest. Limitations (no speaker IDs, single annotator). Credit the ADA dataset creators. AI-use disclosure naming Claude and what it did. | — |

## Questions to prepare for

- **Why macro-F1 and not accuracy?** The classes are imbalanced (English
  neutral has half the clips), and a majority-class model gets 29% accuracy
  but only 0.11 macro-F1.
- **How do you know there is no leakage?** No speaker is in both training and
  test in any experiment, and no Azerbaijani film is on both sides of a
  split. Hyperparameters and CNN epochs are chosen only on training data.
  The old `results_batch2` leakage was found and fixed. *Qaynana* was
  dropped from the ADA selection because it is also in our own data.
- **Is the Azerbaijani result reliable?** It is a fair estimate for an
  unseen film. 14 held-out films give intervals about 0.1 wide, and the best
  models cannot be ranked. Because the ADA clips have no speaker IDs, whole
  films are held out, which is stricter than a speaker split.
- **Why is it so much lower than the first pilot (0.57)?** That pilot held
  out speakers *within one film*, so training and test shared the recording
  and scenes. Holding out whole films removes that advantage.
- **Could the labels be wrong?** The file-to-label mapping is verified
  (lengths match to 1 ms). The labels themselves come from one annotator
  each and were not re-checked. A second annotation of a sample is the next
  step.
- **Is the drop caused by language?** It is not separable from recording,
  voice and acting differences. The pitch shift and the effect of per-corpus
  normalisation point to corpus shift as a large part of it.
- **Why not wav2vec 2.0?** It is implemented, but the build environment could
  not download the weights. It can be run with one command (see the README).
- **What about escalation?** There are no conversation-level labels, so it
  cannot be validated. The timeline shows predicted emotion over time only.
