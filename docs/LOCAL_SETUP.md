# Running the project on macOS

Type every command in **Terminal** (Applications > Utilities > Terminal). Lines
starting with `#` are comments. After each step, compare your output with the
"Expect" line.

## 1. Install the tools (once)

```bash
xcode-select --install          # Apple command-line tools, including git (skip if already installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"   # Homebrew, if missing
brew install python@3.13 git-lfs
python3.13 --version
```

Expect: `Python 3.13.x`.

## 2. Get or update the project

**Already cloned:**

```bash
cd ~/Documents/Machine_Intelligence      # your project folder
git checkout main
git pull
```

Expect: `Fast-forward ...` or `Already up to date.`

**First time:**

```bash
cd ~/Documents
git clone https://github.com/VusatAhmadzada/Machine_Intelligence.git
cd Machine_Intelligence
```

## 3. Python environment (once)

```bash
python3.13 -m venv .venv
source .venv/bin/activate        # the prompt now starts with (.venv)
pip install --upgrade pip
pip install -r requirements.txt
```

This takes 3-10 minutes. Expect: `Successfully installed ...`.

Each time you open a new Terminal window, run `cd` to the project folder and
then `source .venv/bin/activate`.

## 4. Datasets

**RAVDESS and the film audio** are in the repository via Git LFS (about 3.9 GB):

```bash
git lfs install
git lfs pull
```

Expect: the command finishes with no error. To check, run
`ls -lh data/raw/ravdess/Actor_01 | head -3`; the files should be about 300-400 KB
each, not about 130 bytes.

**Private ADA clips (team only, never commit them):**

1. Unzip `ADA_private_team_files.zip`.
2. Copy its `data/` and `results/` folders into the project folder. Choose
   **Merge**, not **Replace**.
3. Put the exported clips folder (`ADA_selected_clips`) and the two original
   CSV files in `~/Downloads`, then run:

```bash
python src/import_ada_clips.py ~/Downloads/ADA_selected_clips \
    --chunks ~/Downloads/chunks_with_labels.csv --label-studio ~/Downloads/all_data.csv
python src/prepare_azerbaijani.py
```

Expect `"accepted": 396`, and then
`Wrote data/processed/azerbaijani/azerbaijani_labels_clean_with_ada.csv (396 imported clips; ...)`.
Git ignores all of these files.

## 5. Automated tests

```bash
pytest
```

Expect: `52 passed`.

These tests check that the code works: data loading, features, that no
speaker is in both training and test data, and that the app starts. They do
**not** measure model accuracy; that comes from step 6.

## 6. Run all experiments

```bash
python src/validate_data.py                  # data checks -> results/data_report.md
cd src
python run_experiments.py                    # all experiments + final models; 1-2 hours
python learning_curve.py                     # a few minutes
cd ..
```

Expect: `run_experiments.py` prints each model's macro-F1 and ends with
`Done in ... min`. The results are written to `results/experiments/*.json` and
the trained models to `results/models/`.

Leave the laptop plugged in, and stop it from sleeping during the run (System
Settings > Lock Screen, or run `caffeinate -i python run_experiments.py`).

## 7. Record your hardware

Open `report/environment.json` and replace `to be confirmed` with your machine,
for example:

```json
{"hardware": "MacBook Air, Apple M2, 8 cores, 16 GB RAM, macOS 15"}
```

To find these details, click the Apple menu > About This Mac.

## 8. Update the report and slides, and verify every number

One-time extras for rebuilding the PDF report and the slides:

```bash
brew install --cask basictex                       # LaTeX; then open a new Terminal window
sudo tlmgr update --self && sudo tlmgr install titlesec booktabs microtype caption
brew install node
(cd presentation && npm install pptxgenjs)
```

Then, after every experiment run:

```bash
bash update_deliverables.sh
```

This regenerates:
- the tables and figures;
- the supporting statistics and leakage checks;
- the numbers used in the report and slides;
- `report/final_report.pdf` and `presentation/slides.pptx`.

Expect, at the end: `all numbers match the experiment outputs`.

If the verifier lists numbers, they are in the speaking script or the README.
These two files are written by hand, so update the listed sentences to the
new values and run `python src/verify_deliverables.py` again.

Finally, open `presentation/slides.pptx` in PowerPoint or Keynote and export it
as `presentation/slides.pdf` (File > Export > PDF).

**If you skip the LaTeX setup:** upload the `report/` folder and
`results/figures/` to Overleaf and compile `final_report.tex` there. Keep the
same folder layout.

## 9. Launch the application

```bash
streamlit run app/streamlit_app.py
```

The browser opens http://localhost:8501. Stop the app with Ctrl+C in Terminal.

**Azerbaijani, with the emotion timeline:**
1. In the sidebar, set **Main model** to `bilingual4_svm` (the default).
2. In the main area, choose **Use an example**, then
   *azerbaijani mehelle 2003 excerpt 16m30s* (60 s of film audio, not used in
   training).
3. Expect an overall prediction with probability bars, an **Emotion
   timeline** chart, and a **Segments** table.
4. Open **Play a segment** to listen to any row.

**English:**
1. Set **Main model** to `english4_svm`.
2. Choose *english ravdess actor03 angry*.
3. Expect `angry` with the highest probability. This actor was in the
   training data, so the result shows that the pipeline works, not how
   accurate it is.

**Your own recordings:** choose **Upload a file** and pick a WAV, FLAC, OGG or
MP3 file, for example a clip from `~/Downloads/ADA_selected_clips/clips/`.
Those clips were used in training too.

**Command-line timeline:**

```bash
python src/timeline.py app/examples/azerbaijani_mehelle_2003_excerpt_16m30s.wav \
    --model bilingual4_svm --output timeline.png
open timeline.png
```

## Common problems

| Message | Fix |
|---|---|
| `command not found: python3.13` | Run `brew install python@3.13`, then open a new Terminal window |
| `No module named ...` | The environment is not active: run `source .venv/bin/activate` |
| `Format not recognised` or `Error opening ...wav` | The audio is not downloaded: run `git lfs install && git lfs pull` |
| Warning about a scikit-learn version when a model loads | Run `pip install scikit-learn==1.10.0`, the version the saved models were trained with |
| `azerbaijani_labels_clean_with_ada.csv not found` | The private ADA files are missing; do step 4, or run only `python run_experiments.py --only within_english noise efficiency` |
| `Port 8501 is already in use` | Run `streamlit run app/streamlit_app.py --server.port 8502` |
| `pdflatex: command not found` | Do the LaTeX part of step 8, or use Overleaf |
| `Cannot find module 'pptxgenjs'` | Run `(cd presentation && npm install pptxgenjs)` |
| Git LFS quota or bandwidth error | Get RAVDESS from its official release: `rm -f data/raw/ravdess.zip && python src/download_ravdess.py` |
