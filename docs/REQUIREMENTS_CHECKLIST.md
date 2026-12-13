# Requirements checklist

Sources: `syllabus.md` (Group project and Learning outcomes) and
`mid-semester-presentation.md`. No other instructor requirements are assumed.
"Evidence" points to files you can open or commands you can run.

## Syllabus: group project

| Requirement | Status | What was missing before | Done in this branch | Evidence |
|---|---|---|---|---|
| A clear engineering question | Met | The question was spread across the proposal and README | Stated as three questions (per language, across languages, cost) | `docs/REPORT.md` §1 |
| A suitable dataset or simulation | Met; Azerbaijani set is small | No validation; leakage and path bugs; old results on 9–11 clips | Data validation, duplicate removal, clean manifest, rights recorded, annotation plan | `results/data_report.md`, `src/prepare_azerbaijani.py`, `docs/REPORT.md` §3, §8 |
| A baseline method | Met | Majority, LogReg and SVM existed for one split | Majority baseline in every experiment; classical models tuned without test data | `results/RESULTS.md` §1–3 |
| A validation procedure | Met | Single 75/25 group split; no inner tuning; no intervals | 6-fold speaker-independent CV with inner grouped tuning; LOSO for Azerbaijani; speaker-bootstrap 95% CIs | `src/run_experiments.py`, `results/data_report.md` (split checks) |
| Quantitative results | Met | Only English 8-class and Azerbaijani pilot numbers | Accuracy, macro P/R/F1, per-class scores, confusion matrices for within-, cross- and combined-language, noise and learning curves | `results/experiments/*.json`, `results/tables/*.csv`, `results/figures/*.png` |
| A short analysis of computation, memory or latency | Met | `train.py` timed 100 predictions in-process | Fresh-process latency (feature vs model time), real-time factor, memory, file size, parameters, training time | `results/experiments/efficiency.json`, `docs/REPORT.md` §6 (E6) |
| Hardware implementation | Optional; not done | — | — | — |

## Syllabus: learning outcomes addressed by the project

| Outcome | Where |
|---|---|
| Formulate the problem as supervised learning | REPORT §1, §4 |
| Model, objective and optimiser | REPORT §4 (class-weighted losses, AdamW, cosine schedule) |
| Logistic regression, neural networks, tree-based models | E1–E6 |
| Generalisation with suitable validation and metrics | Speaker-independent CV, macro-F1, bootstrap CIs |
| Data leakage, overfitting, distribution shift | Leakage found and fixed (REPORT §3); cross-corpus shift analysed (E3); early stopping |
| Noise, regularisation, limited data | E5 noise; regularisation chosen in inner CV; E7 learning curves |
| Computation and memory estimates | E6 |
| Model selection by accuracy, interpretability, latency, memory | REPORT §6 (E5, E6 discussion) |

## Mid-semester presentation

Delivered on October 14 with the earlier deck; listed here for completeness.

| Item | Status |
|---|---|
| Title, problem, data, success measures, computation | Covered in the mid-semester deck |
| AI-use note on the last slide | In the mid-semester deck; **repeat it in the final report and slides** (REPORT §12, outline slide 10) |

## Items needing the team

| Item | Why it matters | Action |
|---|---|---|
| Earlier ADA dataset | About 7,400 labelled Azerbaijani segments may exist, but are private | Request permission, exports and audio (`docs/EXTERNAL_DATASET_ADA_2023.md`), then run `src/import_label_studio.py` |
| More Azerbaijani labels from two annotators | Azerbaijani conclusions rest on 42 clips, 5 speakers, one annotator | Annotate `annotation_batches/batch_01–06` (REPORT §8) |
| AI-use disclosure | Claude wrote most of the new code and the report draft | Keep REPORT §12 and the final slide; edit it to match the syllabus AI policy |
| Pretrained-encoder run (optional) | Needs Hugging Face access | `pip install transformers` and `python src/run_experiments.py --only within_english within_azerbaijani --pretrained facebook/wav2vec2-base` |
| Related-paper details | The full text was not accessible here | Check Mammadli et al. (2025) before quoting its numbers |
| Group size | The syllabus says two students per group; Group 3 has three | Confirm with the instructor if it has not been settled |
