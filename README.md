# Predicting Consumer Intentions to Purchase More Refurbished Products (MLDA CW1)

Individual coursework for **Machine Learning and Data Analytics (6COSC017C-n)**, Westminster International University in Tashkent. Student ID **00017610**.

**Live app:** https://hywnuhgymwdyn2oacdzzfr.streamlit.app/

## Research question

To what extent can psychological motivations, economic barriers, social influences and existing consumer behaviours classify consumers' willingness to purchase more refurbished products, and how reliably do these predictions generalise across countries?

**Target:** `27.4future_refurb`, the answer to *"How much do you consider to engage in the future with … I purchase refurbished products"*:
- 1 = would consider doing it more (74.5%);
- 0 = would not consider doing it (25.5%).

## Data

CircoMod consumer circular-economy survey (NTNU): Germany, Italy, India and South Africa, N = 4,216, collected March–April 2024. All three raw files match the MD5 checksums published on Zenodo.

- **Download:** https://zenodo.org/records/18163306 (DOI 10.5281/zenodo.18163306)
- **Licence:** CC BY 4.0
- **Full citation and file list:** [DATA_SOURCES.md](DATA_SOURCES.md)

## Main results (independent test set, 844 respondents)

| Model | Macro-F1 | Balanced accuracy | ROC-AUC |
|---|---|---|---|
| Majority-class baseline | 0.427 | 0.500 | 0.500 |
| Logistic regression (L1) | 0.726 | 0.727 | 0.819 |
| **Random forest (selected)** | **0.723** | **0.730** | **0.827** |
| XGBoost | 0.712 | 0.702 | 0.808 |

- The random forest was selected on development cross-validation, with a selection rule fixed in advance: the one-standard-error rule.
- 95% bootstrap confidence interval for its macro-F1: 0.688–0.756.
- Leave-one-country-out ROC-AUC: 0.74–0.86, with a mean loss of at most 0.018 compared with models that saw the country.

## Project structure

```
mlda-cw1-refurbishment-intention/
├── MLDA_CW1_refurbishment.ipynb   main notebook, Phases 00-10 (Run All, about 5-10 min)
├── app.py                         Streamlit app, 6 pages (uses the frozen models; never retrains)
├── src/
│   ├── config.py                  paths and constants (target, random_state = 42, split sizes)
│   ├── data.py                    loading with the correct encoding (cp1252), MD5 checksum, codebook
│   ├── features.py                deterministic cleaning and feature engineering, feature groups
│   └── modeling.py                preprocessing pipelines, models, metrics, thresholds, bootstrap
├── tests/test_pipeline.py         13 tests: data integrity, features, saved models, app
├── data/
│   ├── raw/                       original Zenodo files (never edited)
│   └── processed/                 split ids and the engineered development/test tables
├── outputs/
│   ├── figures/                   all figures (p01_... to p10_...)
│   ├── tables/                    all result tables and the pre-specified validation protocol
│   └── models/                    frozen pipelines (joblib) and model_metadata.json
├── .streamlit/config.toml         app theme
├── pyproject.toml                 dependencies
├── uv.lock                        exact locked versions (native lock file)
├── requirements.txt               the same locked versions in pip format
├── DATA_SOURCES.md                dataset citation and licence
└── LICENSE                        MIT licence for the code
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12. If Python 3.12 is missing, uv downloads it. On Windows, use `python` instead of `python3`.

```
python3 -m pip install uv
python3 -m uv sync
```

`uv sync` creates `.venv` with the exact versions in `uv.lock`.

Without uv, create a Python 3.12 virtual environment and run `pip install -r requirements.txt ipykernel pytest`.

## Run the notebook

1. Open the project folder in VS Code.
2. Open `MLDA_CW1_refurbishment.ipynb`.
3. Select the `.venv` kernel.
4. Click **Run All**.

The notebook regenerates every figure, table and model under `outputs/`. With `random_state = 42` everywhere, results repeat exactly, apart from possible last-decimal differences between operating systems.

## Run the app

```
python3 -m uv run streamlit run app.py
```

The app opens at http://localhost:8501. It has six pages: Overview, Data Exploration, Preprocessing, Model Training, Model Evaluation and Consumer Intention Prediction.

It loads the frozen models and result tables from `outputs/` and reuses the code in `src/`, so it shows exactly the notebook's results. Run the notebook first if `outputs/` is empty.

**Deployed version:** https://hywnuhgymwdyn2oacdzzfr.streamlit.app/. It runs on Streamlit Community Cloud from this repository, with main file `app.py` and Python 3.12.

## Run the tests

```
python3 -m uv run pytest -q
```

The 13 tests check four things:
- the raw files are identical to Zenodo;
- feature engineering gives 67 features, with only the 7 documented missing values;
- every saved model loads and predicts, and the selected model reproduces its test result;
- the app's six pages exist.

## Licence

- **Code:** MIT License. Copyright (c) 2026 Student 00017610. See [LICENSE](LICENSE). You may use, copy, modify and distribute the code, provided the licence notice is kept.
- **Data:** the files in `data/raw/` are **not** covered by the MIT licence. They belong to their authors and are redistributed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**:

  > Klöckner, C.A. (2025) *Survey data on consumer circular economy behaviours: Focus on repair, reuse, recycling, refurbishment, and sharing in electronics and furniture across Germany, Italy, India and South Africa* (Version v3). Zenodo. https://doi.org/10.5281/zenodo.18163306

  Data article: Bashir, A., Senft, L. and Klöckner, C.A. (2026) *Data in Brief*, 66, 112885. https://doi.org/10.1016/j.dib.2026.112885. Full attribution is in [DATA_SOURCES.md](DATA_SOURCES.md).
- **Derived files** in `data/processed/` and `outputs/` are produced by this project's code from the CC BY 4.0 data, and keep that attribution.
