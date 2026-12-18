# Running the project on macOS

Type every command in **Terminal** (Applications > Utilities > Terminal). Lines
starting with `#` are comments.

## 1. Install the tools (once)

```bash
xcode-select --install          # Apple's command-line tools (includes git); skip if already installed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"   # Homebrew, if missing
brew install python@3.13 git-lfs
python3.13 --version            # expect: Python 3.13.x
```

## 2. Get or update the project

**First time:**

```bash
cd ~/Documents
git clone https://github.com/VusatAhmadzada/Machine_Intelligence.git
cd Machine_Intelligence
```

**Already cloned:**

```bash
cd ~/Documents/Machine_Intelligence      # your project folder
git checkout main
git pull                                 # expect: "Fast-forward ..." or "Already up to date."
```

## 3. Create the Python environment (once)

```bash
python3.13 -m venv .venv
source .venv/bin/activate        # the prompt now starts with (.venv)
pip install --upgrade pip
pip install -r requirements.txt  # 3-10 minutes; ends with "Successfully installed ..."
```

Every time you open a new Terminal window, go to the project folder and run
`source .venv/bin/activate` again.

## 4. Data

**Audio in the repository (RAVDESS and three films, about 3.9 GB).** This is
needed to rerun experiments, but not for the demo or the tests.

```bash
git lfs install
git lfs pull                     # downloads the audio; takes a while
```

**Private ADA clips (team only).** These are needed only to rerun the
Azerbaijani and cross-language experiments.

1. Unzip `ADA_private_team_files.zip` and copy its `data/` and `results/`
   folders into the project folder. Merge them with the existing folders; do
   not replace them.
2. Run the import and the manifest step. Put the two original CSV files in
   `~/Downloads` first.

```bash
python src/import_ada_clips.py ~/Downloads/ADA_selected_clips \
    --chunks ~/Downloads/chunks_with_labels.csv --label-studio ~/Downloads/all_data.csv
# expect: "accepted": 396, "excluded": 4
python src/prepare_azerbaijani.py
# expect: "Wrote data/processed/azerbaijani/azerbaijani_labels_clean_with_ada.csv (396 imported clips; ...)"
```

Never commit these files. Git already ignores them.

## 5. Run the tests

```bash
pytest
```

Expect `52 passed`. Without the LFS audio or the private files, some tests show
as `skipped`. That is normal.

## 6. Launch the demo

```bash
streamlit run app/streamlit_app.py
```

The browser opens http://localhost:8501. Stop the app with `Ctrl+C` in
Terminal.

**English:**
1. Choose **Use an example**, then *english ravdess actor03 angry*.
2. Select the main model `english4_svm` in the sidebar.
3. Expect a bar chart of the four emotions, with angry highest.

**Azerbaijani:**
1. Choose **Use an example**, then *azerbaijani mehelle 2003 excerpt 16m30s*
   (60 s of film audio).
2. Select the main model `bilingual4_svm` (the default).
3. Expect an overall prediction, an emotion timeline and a table of segments.
   This excerpt has no labels, so the predictions cannot be checked.

**Your own audio:** choose **Upload a file** and pick a WAV, FLAC, OGG or MP3
file, for example a clip from `~/Downloads/ADA_selected_clips/clips/`.

Command-line timeline:

```bash
python src/timeline.py app/examples/azerbaijani_mehelle_2003_excerpt_16m30s.wav \
    --model bilingual4_svm --output timeline.png
open timeline.png
```

## 7. Reproduce the results

English experiments only. These need the LFS audio. They take about 40 minutes
and finish with `Done in ... min`.

```bash
cd src
python run_experiments.py --only within_english noise efficiency
python learning_curve.py
python make_figures.py       # rewrites results/RESULTS.md and results/figures/
cd ..
```

Everything, including the Azerbaijani experiments. This needs the LFS audio and
the private files, and takes about 90 minutes.

```bash
python src/validate_data.py
cd src && python run_experiments.py && python learning_curve.py && python make_figures.py && cd ..
git status                   # result files should be unchanged or differ only in timings
```

## Common problems

| Message | Fix |
|---|---|
| `command not found: python3.13` | Run `brew install python@3.13`, then open a new Terminal window |
| `No module named ...` | The environment is not active: run `source .venv/bin/activate` |
| `Format not recognised` or `Error opening ...wav` | The audio is not downloaded: run `git lfs install && git lfs pull` |
| Model fails to load, or a scikit-learn version warning | Run `pip install scikit-learn==1.10.0`, the version the saved models were trained with |
| `azerbaijani_labels_clean_with_ada.csv not found` | Expected without the private ADA files; follow step 4 or run the English-only commands |
| `Port 8501 is already in use` | Run `streamlit run app/streamlit_app.py --server.port 8502` |
| Git LFS bandwidth or quota error | Get RAVDESS from its official release: `rm -f data/raw/ravdess.zip && python src/download_ravdess.py` |
