# Project Report Data: Fake News Style-Risk Detector

> **Scope & Provenance Note:** Every fact, metric, file path, line range, and configuration value in this document comes directly from files in the repository (`d:\Projects\Fake-News-Detector`), its git history, or read-only / scratch-output executions of its code during inspection. Items absent from the repository are marked **NOT FOUND** and listed in Section 14.

---

## 1. Project Overview

- **Project Title:** **Fake News Style-Risk Detector** (from `README.md` line 3 and `docs/model_card.md` line 1; package name `fake-news-detector` v`0.3.0` in `pyproject.toml` lines 2–3).
- **Author:** Amir Honardoust (`README.md` line 593; `pyproject.toml` line 8; `LICENSE` line 3: `Copyright (c) 2025 Amir`).
- **Problem Statement & Motivation** (from `README.md` lines 15–19, 51–62):
  - Fake-news detection is frequently framed as if a text classifier alone can verify factual truth, even though a classifier cannot verify claims against external evidence.
  - A model score is only useful if it supports a defensible action: labeling text as stylistically resembling real or fake examples, abstaining on borderline cases instead of forcing brittle decisions, exposing how much performance comes from dataset shortcuts (source/style leakage), and communicating uncertainty and limitations clearly.
- **Objectives** (from `README.md` lines 55–81):
  1. Turn news text into a **style-risk signal** (`REAL`, `FAKE`, or `UNCERTAIN` with probability) using a TF-IDF + Logistic Regression pipeline.
  2. Eliminate train/serve preprocessing skew via a pipeline-embedded `TextCleaner` transformer.
  3. Quantify dataset leakage and source confounding (`outputs/leakage_report.json`, `outputs/source_confounding_report.json`), provide leakage-controlled training (`--strip-source-artifacts`), and run out-of-source evaluation (`--eval-out-of-source`) when the data permits.
  4. Support integrity-checked model serialization (SHA-256 sidecar verification via `src/model_compat.py`), CLI JSON inference (`src/detect_fake_news.py`), interactive Streamlit triage (`src/streamlit_app.py`), and automated pytest/Ruff CI checks (`.github/workflows/ci.yml`).
- **Task Type:** Supervised **Binary Text Classification** (Natural Language Processing) with **3-way decision abstention** at inference time (`REAL`, `FAKE`, `UNCERTAIN` via probability threshold + uncertainty margin).
- **Real-World Application / Domain:** **Educational ML/NLP demonstration and portfolio project** in media/news style-risk triage and responsible-ML evaluation (`README.md` lines 17–19, 538–557; `docs/model_card.md` lines 13–27). Explicitly **not** intended for real-world automated fact-checking, content moderation, credibility scoring without human review, or high-stakes decisions.

---

## 2. Repository Structure

### Directory Tree (up to 3 levels deep)

```text
Fake-News-Detector/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI: compile, pytest, ruff, leaked & de-leaked smoke training, CLI schema check
├── data/
│   ├── Fake.csv                         # Bundled fake-news subset (999 rows; 2,511,315 bytes)
│   └── True.csv                         # Bundled real-news subset (999 rows; 2,510,814 bytes)
├── docs/
│   ├── data_statement.md                # Dataset profile, leakage/bias disclosure, and recommended data improvements
│   ├── model_card.md                    # Model card covering task, intended use, validation protocol, metrics, and ethics
│   └── security.md                      # Pickle/joblib code-execution threat model and SHA-256 sidecar integrity documentation
├── outputs/
│   ├── charts/
│   │   ├── class_distribution.png       # Bar chart of deduplicated REAL (992) vs FAKE (999) sample counts
│   │   ├── confidence_distribution.png  # Histogram of holdout prediction confidence proxy max(p, 1-p)
│   │   ├── confusion_matrix.png         # Holdout confusion matrix heatmap (199 REAL, 200 FAKE, 0 errors)
│   │   ├── pr_curve.png                 # Holdout Precision-Recall curve (AP = 1.000)
│   │   └── roc_curve.png                # Holdout ROC curve (AUC = 1.000)
│   ├── artifact_environment.json        # Python and library versions used to generate bundled artifacts
│   ├── data_profile.json                # Row counts, duplicates removed, class balance, and column metadata
│   ├── holdout_predictions.csv          # 399 holdout test texts with true_label, prob_fake, and predicted_label
│   ├── leakage_report.json              # Subject distribution, Reuters-presence rates, and 1-rule heuristic accuracy
│   ├── metrics.json                     # Full train, 3-fold CV, and holdout test metrics + confounding report
│   ├── model.joblib                     # Legacy standalone LogisticRegression artifact (80,879 bytes)
│   ├── pipeline.joblib                  # Preferred full Pipeline artifact: TextCleaner -> TfidfVectorizer -> LogisticRegression (433,540 bytes)
│   ├── pipeline.joblib.sha256           # SHA-256 integrity sidecar for pipeline.joblib
│   ├── source_confounding_report.json   # Crosstab, confounding score (1.0), and out-of-source feasibility flag (false)
│   └── vectorizer.joblib                # Legacy standalone TfidfVectorizer artifact (352,742 bytes)
├── src/
│   ├── detect_fake_news.py              # CLI inference script returning REAL / FAKE / UNCERTAIN (plain text or JSON)
│   ├── evaluation.py                    # Source-confounding diagnostic and GroupShuffleSplit out-of-source evaluation
│   ├── model_compat.py                  # SHA-256 sidecar read/write/verify and cross-version sklearn compatibility patch
│   ├── streamlit_app.py                 # Interactive Streamlit dashboard with adjustable threshold and UNCERTAIN band
│   ├── text_clean.py                    # Text normalization (clean_text), Reuters stripping (strip_source_artifacts), and TextCleaner
│   └── train_model.py                   # End-to-end training, CV, evaluation, leakage diagnostics, plotting, and artifact export
├── tests/
│   ├── test_cli_predict.py              # Unit tests for classify_probability and predict_one
│   ├── test_evaluation.py               # Unit tests for source_confounding_report and out_of_source_evaluation
│   ├── test_model_compat.py             # Unit tests for SHA-256 checksums, load_pipeline verification, and multi_class compat patch
│   ├── test_pipeline.py                 # Smoke test verifying build_pipeline fit and predict_proba
│   ├── test_text_clean.py               # Unit tests for clean_text, strip_source_artifacts, TextCleaner, and legacy pickle compat
│   └── test_training_smoke_artifacts.py # Schema/checksum validation tests for generated outputs (env-gated for CI)
├── LICENSE                              # MIT License (Copyright 2025 Amir)
├── Makefile                             # Shortcut targets: install, install-dev, train, test, lint, app, predict
├── pyproject.toml                       # Project metadata (v0.3.0), dependencies, Ruff config, and pytest config
├── README.md                            # Main project documentation, workflow, metrics, charts, and usage guide
├── requirements-dev.txt                 # Development dependencies (-r requirements.txt, pytest, ruff)
├── requirements-lock.txt                # Exact package versions used to generate bundled artifacts
└── requirements.txt                     # Runtime dependencies (pandas, numpy, scikit-learn, matplotlib, joblib, streamlit)
```

*(Note: No Jupyter `.ipynb` notebooks exist in the repository.)*

### Entry Points & Execution Order

1. **Training & Evaluation (default / leaked):**
   `python src/train_model.py --real data/True.csv --fake data/Fake.csv --outdir outputs` (`Makefile` line 10; `README.md` lines 270–273)
2. **Training & Evaluation (leakage-controlled / de-leaked):**
   `python src/train_model.py --outdir outputs_deleaked --strip-source-artifacts` (`docs/model_card.md` line 65; `README.md` line 309)
3. **Training with Out-of-Source Holdout Attempt:**
   `python src/train_model.py --eval-out-of-source --group-col subject` (`README.md` line 317)
4. **CLI Inference (requires trained `outputs/pipeline.joblib`):**
   `python src/detect_fake_news.py --text "..." [--json]` (`README.md` line 260; `Makefile` line 22)
5. **Interactive Web Dashboard (requires trained `outputs/pipeline.joblib`):**
   `streamlit run src/streamlit_app.py` (`README.md` line 254; `Makefile` line 19)
6. **Automated Verification:**
   `pytest -q`, `ruff check src tests`, `python -m compileall src tests` (`.github/workflows/ci.yml` lines 30–36)

---

## 3. Dataset

### Name, Source, License, and Loading

- **Dataset Name / Source / URL:** **NOT FOUND** explicitly by name or URL in the repository. `docs/model_card.md` (line 30) and `README.md` (line 293) describe the bundled files (`data/True.csv`, `data/Fake.csv`) only as *"a downsampled educational snapshot with real and fake news examples"* (999 rows per CSV; dates spanning June–December 2017; `politicsNews` Reuters wire copy vs `News` articles).
- **Dataset License:** **NOT FOUND** (the repository's code is MIT-licensed in `LICENSE`, while the CSV dataset's upstream license is not specified in `docs/data_statement.md` or `README.md`).
- **Collection / Labeling Provenance:** Publicly bundled pre-labeled snapshot (`data/True.csv` for `REAL`, `data/Fake.csv` for `FAKE`); **NOT FOUND** whether the author sampled it from an existing public corpus or collected it directly. No custom manual labeling script exists in the repo.
- **Loading Code:** `src/train_model.py` lines 61–90 (`read_csv_any` tries `encoding="utf-8"` and falls back to `encoding="latin-1"`; `build_labeled_frame` reads `data/True.csv` and `data/Fake.csv`, resolves the text column via `pick_text_column`, and assigns `label = "REAL"` and `label = "FAKE"` before `pd.concat`).

### Sample Counts, Features, and Data Types

| File | Raw Rows | Columns | Column Data Types (observed via `pandas.read_csv`) | Target Variable |
|---|---:|---|---|---|
| `data/True.csv` | 999 | `text`, `subject`, `date` (3 columns) | `text`: `object` (string), `subject`: `object` (string), `date`: `object` (string) | Derived on load: `label = "REAL"` (`0`) |
| `data/Fake.csv` | 999 | `text`, `subject`, `date` (3 columns) | `text`: `object` (string), `subject`: `object` (string), `date`: `object` (string) | Derived on load: `label = "FAKE"` (`1`) |
| **Combined Raw** | **1,998** | `text`, `subject`, `date`, `label` | `text_for_model` uses `text` only (`title_column_used: false` in `outputs/data_profile.json`) | `label` ∈ `{REAL: 0, FAKE: 1}` |

- **Note on `title` column:** `src/train_model.py` lines 93–95 prepends `title` to `text` when `include_title=True` and `"title"` is in columns; however, neither `data/True.csv` nor `data/Fake.csv` has a `title` column, so `outputs/data_profile.json` line 10 records `"title_column_used": false`.

### Class Distribution & Text Length Statistics

From `outputs/data_profile.json` lines 1–11 and direct inspection of `data/True.csv` / `data/Fake.csv`:

| Metric | Value | Source |
|---|---:|---|
| Total raw rows | 1,998 (999 True + 999 Fake) | `outputs/data_profile.json` line 2 |
| Duplicate rows removed | 7 (all in `True.csv`) | `outputs/data_profile.json` line 4; `data/True.csv` check |
| Rows after deduplication | 1,991 | `outputs/data_profile.json` line 3 |
| `REAL` (`0`) after deduplication | 992 (49.82%) | `outputs/data_profile.json` line 6 |
| `FAKE` (`1`) after deduplication | 999 (50.18%) | `outputs/data_profile.json` line 7 |

Computed text length statistics on the 1,991 deduplicated articles (`text_for_model`):

| Class | Metric | Min | 25th Pct | Median | Mean | Std Dev | 75th Pct | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `REAL` (n=992) | Characters | 168 | 754.8 | 2,351.5 | 2,438.15 | 1,715.73 | 3,425.0 | 8,504 |
| `REAL` (n=992) | Words | 28 | 121.8 | 374.0 | 389.96 | 275.44 | 548.0 | 1,376 |
| `FAKE` (n=999) | Characters | 359 | 2,008.5 | 2,338.0 | 2,494.36 | 722.04 | 2,881.0 | 6,942 |
| `FAKE` (n=999) | Words | 57 | 339.0 | 391.0 | 417.84 | 117.77 | 482.5 | 1,209 |

Metadata distributions observed on raw CSVs:
- `subject`: `True.csv` is 100% `'politicsNews'` (999 rows; 992 after dedupe). `Fake.csv` is 100% `'News'` (999 rows).
- `date`: All 1,998 rows parse cleanly with `%d-%b-%y`. `True.csv` spans `2017-10-19` to `2017-12-31`; `Fake.csv` spans `2017-06-27` to `2017-12-31`.

### Missing Values, Duplicates, and Outliers

- **Missing / Null / Empty Values:** `0` nulls and `0` empty/whitespace-only strings across all columns (`text`, `subject`, `date`) in both `data/True.csv` and `data/Fake.csv`. Code defensively handles missing/empty inputs via `fillna("").astype(str)` (`src/train_model.py` line 92) and filters out rows where `clean_text_for_dedupe` has length `0` (`src/train_model.py` line 101).
- **Duplicates:**
  - `data/True.csv`: **7 duplicate texts removed** (`6` exact full-row duplicates at 0-based CSV row indices `[165, 166, 416, 445, 762, 778, 850, 874, 892, 896, 949, 974]` plus `1` text-only duplicate across different dates `[247, 250]` on `8-Dec-17` vs `7-Dec-17`).
  - `data/Fake.csv`: **0 duplicates**.
  - Cross-label overlap on `clean_text`: **0** rows.
  - Handled in `src/train_model.py` lines 100–102 by normalizing with `clean_text` and running `drop_duplicates(subset=["clean_text_for_dedupe", "label"])`.
- **Outliers:** No explicit outlier removal is performed; `TfidfVectorizer` naturally constrains document-frequency extremes (`min_df=2`, `max_df=0.9`, `sublinear_tf=True`, L2 normalization).

### Train / Validation / Test Split

From `src/train_model.py` lines 382–407 and `outputs/metrics.json` lines 21–25, 47–56, 95–104:
- **Holdout Split Ratio:** 80% train / 20% holdout test (`--test-size 0.2`).
- **Split Method:** Stratified split (`train_test_split(..., test_size=0.2, stratify=y, random_state=42)`).
- **Resulting Split Sizes:**
  - **Training set:** 1,592 samples (`793` REAL, `799` FAKE) — verified in `outputs/metrics.json` lines 47–55, 75.
  - **Holdout test set:** 399 samples (`199` REAL, `200` FAKE) — verified in `outputs/metrics.json` lines 95–103, 123.
- **Validation (CV) Split:** 3-fold `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` applied on the **training split only** (`X_train, y_train`).
- **Random Seed:** `42` (`--random-state 42`).

### Sample Rows (5 from `data/True.csv` and 5 from `data/Fake.csv`)

| Source File | Row | `subject` | `date` | Char Len | Text Preview (first 140 chars) |
|---|---:|---|---|---:|---|
| `data/True.csv` | 0 | `politicsNews` | `31-Dec-17` | 4,659 | `WASHINGTON (Reuters) - The head of a conservative Republican faction in the U.S. Congress, who voted this month for a huge expansion of the ` |
| `data/True.csv` | 1 | `politicsNews` | `29-Dec-17` | 4,077 | `WASHINGTON (Reuters) - Transgender people will be allowed for the first time to enlist in the U.S. military starting on Monday as ordered by` |
| `data/True.csv` | 2 | `politicsNews` | `31-Dec-17` | 2,789 | `WASHINGTON (Reuters) - The special counsel investigation of links between Russia and President Trump’s 2016 election campaign should continu` |
| `data/True.csv` | 3 | `politicsNews` | `30-Dec-17` | 2,461 | `WASHINGTON (Reuters) - Trump campaign adviser George Papadopoulos told an Australian diplomat in May 2016 that Russia had political dirt on ` |
| `data/True.csv` | 4 | `politicsNews` | `29-Dec-17` | 5,204 | `SEATTLE/WASHINGTON (Reuters) - President Donald Trump called on the U.S. Postal Service on Friday to charge “much more” to ship packages for` |
| `data/Fake.csv` | 0 | `News` | `31-Dec-17` | 2,893 | `Donald Trump just couldn t wish all Americans a Happy New Year and leave it at that. Instead, he had to give a shout out to his enemies, hat` |
| `data/Fake.csv` | 1 | `News` | `31-Dec-17` | 1,898 | `House Intelligence Committee Chairman Devin Nunes is going to have a bad day. He s been under the assumption, like many of us, that the Chri` |
| `data/Fake.csv` | 2 | `News` | `30-Dec-17` | 3,597 | `On Friday, it was revealed that former Milwaukee Sheriff David Clarke, who was being considered for Homeland Security Secretary in Donald Tr` |
| `data/Fake.csv` | 3 | `News` | `29-Dec-17` | 2,774 | `On Christmas day, Donald Trump announced that he would  be back to work  the following day, but he is golfing for the fourth day in a row. T` |
| `data/Fake.csv` | 4 | `News` | `25-Dec-17` | 2,346 | `Pope Francis used his annual Christmas Day message to rebuke Donald Trump without even mentioning his name. The Pope delivered his message j` |

---

## 4. Preprocessing and Feature Engineering

### Preprocessing Steps (in exact execution order)

1. **Missing-value coercion & optional title concatenation** (`src/train_model.py` lines 92–97):
   - `fillna("").astype(str)` on `text` (and `title` if present and `--no-title` is not set).
   - For the bundled CSVs, `title` is absent, so `text_for_model` equals `text`.
2. **Dataset deduplication & empty-text filtering** (`src/train_model.py` lines 99–103):
   - Compute `clean_text_for_dedupe` using `clean_text(...)`, drop rows with empty cleaned text, and drop duplicate `(clean_text_for_dedupe, label)` pairs (removes 7 duplicate `REAL` rows).
3. **Pipeline-embedded `TextCleaner` (`src/text_clean.py` lines 60–85)** — applied identically during CV, training, and inference:
   - Non-string inputs coerced to `""`.
   - **Optional source-artifact stripping (`strip_source=True` via `--strip-source-artifacts`):**
     - Removes leading Reuters dateline (`^.{0,80}?\(reuters\)\s*-\s*`, case-insensitive).
     - Replaces remaining standalone `\breuters\b` mentions with `" "` and collapses whitespace.
   - **Conservative normalization (`clean_text`, lines 41–57):**
     - Lowercases text (`text.lower()`).
     - Replaces URLs (`https?://\S+|www\.\S+`) with `" "`.
     - Replaces email addresses (`\S+@\S+`) with `" "`.
     - Strips non-ASCII characters (`[^\x00-\x7F]+`) with `" "`.
     - Collapses repeated whitespace (`\s+`) to a single space and strips leading/trailing whitespace.
     - Intentionally preserves punctuation before vectorization so tokenization respects punctuation boundaries (`src/text_clean.py` lines 45–47).
4. **TF-IDF Feature Extraction (`TfidfVectorizer`, `src/train_model.py` lines 122–130):**
   - Tokenization regex: sklearn default `(?u)\b\w\w+\b` (words ≥ 2 alphanumeric chars).
   - Accent stripping: `strip_accents="unicode"`.
   - Stop words: `stop_words="english"` (318 built-in English stop words).
   - N-grams: `ngram_range=(1, 2)` (unigrams + bigrams; configurable via `--ngram-max`).
   - Document frequency pruning: `min_df=2`, `max_df=0.9`.
   - Sublinear term-frequency scaling: `sublinear_tf=True` ($1 + \log(\text{tf})$).
   - Vocabulary cap: `max_features=10000` (all 10,000 slots filled in both default and de-leaked bundled/reproduced pipelines).
   - Row normalization: sklearn default `norm="l2"`, `smooth_idf=True`, `use_idf=True`.

### Features Created, Dropped, or Selected

- **Used:** Only `text` (via `text_for_model` → `TextCleaner` → 10,000-dim TF-IDF sparse vector).
- **Dropped / Excluded from Model Input:** `subject` and `date` are **not** passed into `X` (they are retained only in `data` for `leakage_report` and `source_confounding_report`).
- **Class Balancing:** No oversampling/SMOTE is used; class imbalance is handled analytically via `class_weight="balanced"` on `LogisticRegression` (though the deduplicated dataset is already nearly 50/50: 992 REAL vs 999 FAKE).
- **Dimensionality Reduction:** None beyond TF-IDF vocabulary pruning (`min_df=2`, `max_df=0.9`, `max_features=10000`).

---

## 5. Exploratory Data Analysis

### EDA Plots in the Repository

- `outputs/charts/class_distribution.png` (copied to `report_assets/class_distribution.png`): Bar chart generated by `plot_class_distribution` (`src/train_model.py` lines 218–230) showing deduplicated counts: **REAL = 992**, **FAKE = 999**.
- *(No other standalone EDA plots exist in the repo; the remaining 4 PNGs in `outputs/charts/` are post-modeling evaluation charts.)*

### Key EDA, Leakage, and Confounding Findings

From `outputs/leakage_report.json`, `outputs/source_confounding_report.json`, `docs/data_statement.md`, and `docs/model_card.md`:

1. **Near-Balanced Classes:** 992 `REAL` (49.82%) vs 999 `FAKE` (50.18%) after deduplication (`outputs/data_profile.json`).
2. **Perfect Label–Subject Confounding (`confounding_score = 1.0`):**
   - `politicsNews`: **992 REAL**, **0 FAKE**
   - `News`: **0 REAL**, **999 FAKE**
   - `out_of_source_split_feasible`: **`false`** (`groups_with_real: 1`, `groups_with_fake: 1`). Holding out either subject leaves a single-class test set, making an out-of-source evaluation impossible on this dataset (`outputs/source_confounding_report.json`).
3. **Wire-Source Marker Leakage (`contains_reuters`):**
   - `REAL` articles containing `\breuters\b`: **990 / 992** (**99.798%**).
   - `FAKE` articles containing `\breuters\b`: **8 / 999** (**0.801%**).
   - A trivial one-rule heuristic (`contains "reuters" -> REAL, else FAKE`) achieves **99.498% accuracy** (`0.9949773982923155`) across all 1,991 rows without any machine learning (`outputs/leakage_report.json` line 22).
4. **Deeper Stylistic Artifacts Beyond "Reuters":**
   - Inspecting the learned Logistic Regression coefficients confirms that `FAKE` articles frequently end with image-credit footers (`"Getty Images"`, `"Featured image via ..."` — top positive coefficients `image`: +3.67, `featured`: +3.45, `featured image`: +3.42, `getty`: +3.38, `getty images`: +3.35) and conversational/social tokens (`just`, `like`, `twitter com`), whereas `REAL` articles exhibit wire-service house style (`said`, `president donald`, `thursday`, `wednesday`, `house representatives`). Also visible in raw `Fake.csv` rows: apostrophes stripped into spaces (`couldn t`, `Trump s`), which does not occur in `True.csv`.
5. **Date Range Overlap:** Both classes are concentrated in late 2017 (`True.csv`: Oct 19 – Dec 31, 2017; `Fake.csv`: Jun 27 – Dec 31, 2017; `leakage_report.json` shows examples from Dec 25–31, 2017).

---

## 6. Models and Methodology

### Models Implemented and Evaluated

The repository implements a single model architecture (**TF-IDF + Logistic Regression** scikit-learn `Pipeline`), evaluated in two data/preprocessing configurations plus a non-ML heuristic baseline:

| Variant | Algorithm / Rule | Library & Class | Key Configuration |
|---|---|---|---|
| **Baseline Heuristic** | Keyword rule: `\breuters\b` ⇒ `REAL`, else `FAKE` | `numpy` / regex (`src/train_model.py` lines 277–288) | Evaluated on full deduplicated dataset (1,991 rows) in `outputs/leakage_report.json` |
| **Primary Model (Leaked / Default, Bundled)** | `TextCleaner` → `TfidfVectorizer` → `LogisticRegression` | `sklearn.pipeline.Pipeline` (`src/train_model.py` lines 116–144) | `strip_source=False` (default); bundled in `outputs/pipeline.joblib` |
| **De-leaked Model (`--strip-source-artifacts`)** | `TextCleaner(strip_source=True)` → `TfidfVectorizer` → `LogisticRegression` | `sklearn.pipeline.Pipeline` (`src/train_model.py` lines 116–144) | Strips Reuters datelines and `\breuters\b` mentions before TF-IDF; run via `--strip-source-artifacts` |

*(Note: No deep learning models, neural networks, or alternative ML classifiers such as SVM/Naive Bayes/Random Forest are implemented in the repository.)*

### Complete Hyperparameters (`src/train_model.py` lines 116–144, 304–336, and `outputs/pipeline.joblib`)

- **`TextCleaner`:**
  - `strip_source`: `False` (default) or `True` (`--strip-source-artifacts`)
- **`TfidfVectorizer`:**
  - `max_features`: `10000`
  - `ngram_range`: `(1, 2)` (`--ngram-max 2`)
  - `min_df`: `2`
  - `max_df`: `0.9`
  - `stop_words`: `"english"` (318 stop words)
  - `sublinear_tf`: `True`
  - `strip_accents`: `"unicode"`
  - `lowercase`: `True`, `norm`: `"l2"`, `smooth_idf`: `True`, `use_idf`: `True`, `token_pattern`: `"(?u)\\b\\w\\w+\\b"`, `dtype`: `float64` (sklearn defaults)
- **`LogisticRegression`:**
  - `C`: `2.0` (`--C 2.0`)
  - `penalty`: `"l2"` (sklearn default)
  - `solver`: `"saga"`
  - `class_weight`: `"balanced"`
  - `max_iter`: `1000` (converged in `21` iterations for bundled default, `22` iterations for de-leaked run)
  - `tol`: `0.0001` (sklearn default)
  - `fit_intercept`: `True`
  - `random_state`: `42`
  - `n_jobs`: `None`
- **Decision / Inference Thresholding (`src/detect_fake_news.py` lines 17–41):**
  - `threshold`: `0.5` (`p(FAKE) >= 0.5` for binary evaluation)
  - `uncertainty_margin`: `0.10` (inference abstention band `[threshold - 0.05, threshold + 0.05] = [0.45, 0.55]` labeled `UNCERTAIN`)

### Hyperparameter Tuning & Cross-Validation

- **Hyperparameter Tuning:** **NOT FOUND** (no GridSearchCV, RandomizedSearchCV, or Optuna search exists in code; hyperparameters are fixed defaults exposed as CLI flags in `parse_args`, with CI smoke workflows overriding `--cv-folds 2 --max-features 3000 --ngram-max 1 --C 1.0` in `.github/workflows/ci.yml` lines 44–48).
- **Cross-Validation Setup (`src/train_model.py` lines 399–407):**
  - `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` on `X_train, y_train` (`n=1,592`) **only** (no test-set leakage).
  - Metrics logged across folds: `accuracy`, `macro_f1` (`f1_macro`), `roc_auc`.
- **Final Chosen Model & Rationale:** **TF-IDF + Logistic Regression (`outputs/pipeline.joblib`)**, selected as an interpretable, lightweight linear baseline to demonstrate honest leakage-aware text classification rather than to maximize real-world accuracy (`README.md` lines 15–19, 102–104; `docs/model_card.md` lines 5–11).

---

## 7. Results

> **Provenance:** Default (Leaked) numbers come directly from `outputs/metrics.json` and `outputs/leakage_report.json`. De-leaked (`--strip-source-artifacts`) numbers were obtained during inspection by executing `python src/train_model.py --outdir <scratch>/deleaked_out --strip-source-artifacts --eval-out-of-source` (matching the 3-decimal summary already documented in `README.md` lines 414–420 and `docs/model_card.md` lines 54–58).

### Overall Model Comparison Table

| Model / Variant | Evaluation Scope | Accuracy | Precision (FAKE) | Recall (FAKE) | F1 (FAKE) | Macro F1 | ROC-AUC | PR-AUC (AP) | Confounding Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Heuristic (`contains "reuters"`)** | Full deduplicated data (n=1,991) | 0.9950 | — | — | — | — | — | — | 1.000 |
| **Default (Leaked)** | 3-fold CV (train, n=1,592) | 0.9962 ± 0.0027 | — | — | — | 0.9962 ± 0.0027 | 0.9999 ± 0.0001 | — | — |
| **Default (Leaked)** | Train split (n=1,592) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | — |
| **Default (Leaked)** | **Holdout Test (n=399)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **De-leaked (`--strip-source-artifacts`)** | 3-fold CV (train, n=1,592) | 0.9943 ± 0.0015 | — | — | — | 0.9943 ± 0.0015 | 0.9999 ± 0.0001 | — | — |
| **De-leaked (`--strip-source-artifacts`)** | Train split (n=1,592) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | — |
| **De-leaked (`--strip-source-artifacts`)** | **Holdout Test (n=399)** | **0.9950** | **1.0000** | **0.9900** | **0.9950** | **0.9950** | **0.9999** | **1.0000** | **1.0000** |
| **Out-of-Source Holdout** | GroupShuffleSplit (`subject`) | *Infeasible / Skipped* | — | — | — | — | — | — | 1.000 |

Exact unrounded values:
- **Default CV (`outputs/metrics.json` lines 26–39):** `accuracy` = `0.9962323372300986` ± `0.002662465256058757`; `macro_f1` = `0.9962323260856386` ± `0.002662476268578318`; `roc_auc` = `0.9999289948284625` ± `0.00006447854032222551`.
- **De-leaked CV (scratch run `deleaked_out/metrics.json`):** `accuracy` = `0.9943467292044202` ± `0.0015376665555374219`; `macro_f1` = `0.9943467091292412` ± `0.0015376720091460766`; `roc_auc` = `0.9998674122439786` ± `0.00008138110971223822`.
- **De-leaked Holdout Test (scratch run `deleaked_out/metrics.json`):** `accuracy` = `0.9949874686716792`, `precision_fake` = `1.0`, `recall_fake` = `0.99`, `f1_fake` = `0.9949748743718593`, `macro_f1` = `0.9949874371859296`, `roc_auc` = `0.9999497487437186`, `average_precision` = `0.999950495049505`.

### Confusion Matrices & Per-Class Classification Reports

#### Default (Leaked) Model — Holdout Test (`outputs/metrics.json` lines 95–131)

| True \ Predicted | `REAL` (`0`) | `FAKE` (`1`) |
|---|---:|---:|
| **`REAL` (`0`)** | 199 | 0 |
| **`FAKE` (`1`)** | 0 | 200 |

| Class / Avg | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `REAL` | 1.0000 | 1.0000 | 1.0000 | 199 |
| `FAKE` | 1.0000 | 1.0000 | 1.0000 | 200 |
| `macro avg` | 1.0000 | 1.0000 | 1.0000 | 399 |
| `weighted avg` | 1.0000 | 1.0000 | 1.0000 | 399 |

#### De-leaked Model (`--strip-source-artifacts`) — Holdout Test (scratch run `deleaked_out/metrics.json`)

| True \ Predicted | `REAL` (`0`) | `FAKE` (`1`) |
|---|---:|---:|
| **`REAL` (`0`)** | 199 | 0 |
| **`FAKE` (`1`)** | 2 | 198 |

| Class / Avg | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `REAL` | 0.9900 | 1.0000 | 0.9950 | 199 |
| `FAKE` | 1.0000 | 0.9900 | 0.9950 | 200 |
| `macro avg` | 0.9950 | 0.9950 | 0.9950 | 399 |
| `weighted avg` | 0.9950 | 0.9950 | 0.9950 | 399 |

*(Exact values for `REAL` precision = `0.9900497512437811`, `FAKE` f1-score = `0.9949748743718593`, `macro avg` precision = `0.9950248756218906`, `weighted avg` f1 = `0.9949874057001801`.)*

### Holdout Probability Distribution & Uncertainty Band Behavior

Computed from `outputs/holdout_predictions.csv` (399 samples) and de-leaked scratch `holdout_predictions.csv`:

| Run | True Class | Min `prob_fake` | 25th Pct | Median | Mean | 75th Pct | Max `prob_fake` | Samples in `[0.45, 0.55]` (`UNCERTAIN`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Default (Leaked) | `REAL` (n=199) | 0.014863 | 0.064711 | 0.098577 | 0.122186 | 0.152259 | 0.469066 | 2 (rows 175, 342) |
| Default (Leaked) | `FAKE` (n=200) | 0.508248 | 0.850031 | 0.914590 | 0.885037 | 0.947155 | 0.985807 | 2 (rows 16, 275) |
| De-leaked | `REAL` (n=199) | 0.022443 | 0.070760 | 0.111826 | 0.132088 | 0.168964 | 0.482425 | 2 (rows 175, 342) |
| De-leaked | `FAKE` (n=200) | 0.459081 | 0.844363 | 0.910514 | 0.877696 | 0.944976 | 0.985490 | 3 (rows 16, 275, 323) |

### Top Learned TF-IDF Features (Logistic Regression Weights)

Extracted directly from `outputs/pipeline.joblib` (default) and scratch de-leaked `pipeline.joblib` (`clf.coef_[0]`, intercept `+0.0558` default / `-0.1591` de-leaked):

- **Default (Leaked) Top 10 FAKE (+) features:** `image` (+3.6671), `featured` (+3.4505), `featured image` (+3.4217), `getty` (+3.3775), `images` (+3.3455), `getty images` (+3.3454), `just` (+2.8913), `like` (+2.0286), `trump` (+1.8952), `fact` (+1.8066).
- **Default (Leaked) Top 10 REAL (−) features:** `reuters` (−5.0193), `said` (−3.5884), `washington reuters` (−3.2669), `president donald` (−3.2094), `washington` (−3.1254), `tax` (−2.4077), `republican` (−2.0866), `thursday` (−1.7941), `reuters president` (−1.7312), `wednesday` (−1.6685).
- **De-leaked Top 10 FAKE (+) features:** `image` (+3.8665), `featured` (+3.6374), `featured image` (+3.6062), `getty` (+3.5628), `images` (+3.5298), `getty images` (+3.5293), `just` (+3.0400), `like` (+2.1326), `trump` (+1.9192), `fact` (+1.9034).
- **De-leaked Top 10 REAL (−) features:** `said` (−3.9110), `president donald` (−3.5310), `tax` (−2.6930), `republican` (−2.2265), `thursday` (−1.9599), `wednesday` (−1.8249), `senate` (−1.7509), `committee` (−1.6851), `democratic` (−1.6432), `house` (−1.5332).

### Training Curves, Training Time, and Inference Time

- **Training/Validation Epoch Curves:** Not applicable (convex L2 Logistic Regression solved via SAGA; converged in `21` iterations for default and `22` iterations for de-leaked, `tol=1e-4`; per-iteration loss history is not logged).
- **Training Time:** Original bundled run timing is **NOT FOUND** in logs. Measured locally during inspection (`Python 3.13.5`, Windows):
  - Full `src/train_model.py` end-to-end wall time (data load, dedupe, 3-fold CV, fit, charts, joblib export): **`11.202 s`** (default) and **`12.785 s`** (de-leaked).
- **Inference Time (measured locally on bundled `outputs/pipeline.joblib`):**
  - Batch of 399 holdout articles: **`210.77 ms`** (**`0.528 ms/sample`**).
  - Single article (`predict_proba([text])`): **`1.25 ms`**.

### Saved Result Figures

- `outputs/charts/confusion_matrix.png` (`report_assets/confusion_matrix.png`)
- `outputs/charts/roc_curve.png` (`report_assets/roc_curve.png`)
- `outputs/charts/pr_curve.png` (`report_assets/pr_curve.png`)
- `outputs/charts/confidence_distribution.png` (`report_assets/confidence_distribution.png`)

### Overfitting / Underfitting / Shortcut Learning Diagnosis

- **Train vs Holdout Gap:** Virtually zero (`train` accuracy = `1.000`, `holdout_test` accuracy = `1.000` default / `0.995` de-leaked; 3-fold CV accuracy = `0.9962` default / `0.9943` de-leaked). There is no classical high-variance overfitting to random noise.
- **Severe Shortcut / Confounder Learning:** As explicitly documented in `docs/model_card.md` and `outputs/source_confounding_report.json`, near-perfect in-distribution scores are driven by **dataset source confounding (`confounding_score = 1.0`)**: even after removing `"Reuters"` datelines/mentions, `FAKE` articles remain trivially separable via `"Getty Images"` / `"Featured image via"` footers and `REAL` articles via wire-service attribution (`"said"`, weekday datelines). Generalization to unseen news publishers is untested and expected to be substantially lower.

### Misclassification Examples

- **Default (Leaked) Holdout Set (`outputs/holdout_predictions.csv`):** **0** misclassifications out of 399 samples.
- **De-leaked (`--strip-source-artifacts`) Holdout Set (scratch run):** **2** misclassifications out of 399 samples (both are `FAKE` articles predicted `REAL` at threshold `0.50`, and **both fall inside the default `UNCERTAIN` band `[0.45, 0.55]`** so neither produces a forced wrong verdict under 3-way abstention):
  1. **Holdout Row 16:** `true_label = FAKE`, `predicted_label = REAL`, `prob_fake = 0.459081` — Preview: `'A Capitol Hill press conference that was supposed to be about judicial nominations went quickly south when Senator Chuck Grassley (R-IA) suddenly felt the need to sneak out, and in the process almost knocked over the flags behind the podium'`
  2. **Holdout Row 275:** `true_label = FAKE`, `predicted_label = REAL`, `prob_fake = 0.495041` — Preview: `'With Donald Trump late on implementing the new sanctions against Russia, he knew he had to spring into actions. Did he do his job? No. Did he implement the sanctions like a big boy? Nope. What he did was close the office that coordinates sa'`

---

## 8. Implementation Details

### Programming Language & Library Versions

- **Language Requirement:** Python `>=3.10` (`pyproject.toml` line 6; CI runs Python `"3.10"` in `.github/workflows/ci.yml` line 21).
- **Bundled Artifact Environment (`outputs/artifact_environment.json` & `requirements-lock.txt`):**
  - Python: `3.10.0` (`Windows-10-10.0.19045-SP0`)
  - `scikit-learn`: `1.6.1` (`artifact_environment.json` line 4; note `requirements-lock.txt` line 5 lists `scikit-learn==1.8.0` while `outputs/artifact_environment.json` generated with the latest artifacts records `1.6.1`)
  - `pandas`: `2.2.3`
  - `numpy`: `1.26.4` (`requirements-lock.txt` lists `2.3.5`)
  - `matplotlib`: `3.10.0` (`requirements-lock.txt` lists `3.10.8`)
  - `joblib`: `1.4.2` (`requirements-lock.txt` lists `1.5.3`)
- **Declared Runtime & Dev Constraints (`requirements.txt`, `requirements-dev.txt`):**
  - `pandas>=2.0,<3.0`, `numpy>=1.25,<3.0`, `scikit-learn>=1.4,<2.0`, `matplotlib>=3.7,<4.0`, `joblib>=1.3,<2.0`, `streamlit>=1.33,<2.0`, `pytest>=8.0,<9.0`, `ruff>=0.4,<1.0`
- **Local Verification Environment (used during this inspection):**
  - Python `3.13.5`, `pandas 2.3.3`, `numpy 2.3.5`, `scikit-learn 1.7.2`, `matplotlib 3.10.8`, `joblib 1.5.2`, `streamlit 1.55.0`, `pytest 9.0.2`.
- **Hardware Used:** **NOT FOUND** in repository logs or docs (only OS `Windows-10-10.0.19045-SP0` is recorded in `outputs/artifact_environment.json`; CI runs on GitHub Actions `ubuntu-latest`).

### Key Code Snippets

#### 1. Data Loading & Deduplication (`src/train_model.py` lines 79–113)
```python
def build_labeled_frame(real_path: Path, fake_path: Path, text_col: str, include_title: bool) -> tuple[pd.DataFrame, DatasetProfile]:
    real = read_csv_any(real_path).copy()
    fake = read_csv_any(fake_path).copy()

    real_col = pick_text_column(real, text_col)
    fake_col = pick_text_column(fake, text_col)
    if real_col != fake_col:
        raise ValueError(f"Real and fake files resolved to different text columns: {real_col!r} vs {fake_col!r}")

    real["label"] = "REAL"
    fake["label"] = "FAKE"
    data = pd.concat([real, fake], ignore_index=True)

    base_text = data[real_col].fillna("").astype(str)
    if include_title and "title" in data.columns:
        title = data["title"].fillna("").astype(str)
        data["text_for_model"] = (title + " " + base_text).str.strip()
    else:
        data["text_for_model"] = base_text

    before = len(data)
    data["clean_text_for_dedupe"] = data["text_for_model"].map(clean_text)
    data = data[data["clean_text_for_dedupe"].str.len() > 0].copy()
    data = data.drop_duplicates(subset=["clean_text_for_dedupe", "label"]).reset_index(drop=True)
    after = len(data)
```

#### 2. Preprocessing & Leakage-Control Transformer (`src/text_clean.py` lines 23–85)
```python
DATELINE_RE = re.compile(r"^.{0,80}?\(reuters\)\s*-\s*", flags=re.IGNORECASE)
REUTERS_RE = re.compile(r"\breuters\b", flags=re.IGNORECASE)

def strip_source_artifacts(text: str | None) -> str:
    if not isinstance(text, str):
        return ""
    value = DATELINE_RE.sub("", text)
    value = REUTERS_RE.sub(" ", value)
    return WHITESPACE_RE.sub(" ", value).strip()

class TextCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, strip_source: bool = False) -> None:
        self.strip_source = strip_source

    def fit(self, X: Iterable[object], y: object | None = None) -> TextCleaner:
        return self

    def transform(self, X: Iterable[object]) -> list[str]:
        strip_source = getattr(self, "strip_source", False)
        cleaned = []
        for x in X:
            value = x if isinstance(x, str) else ""
            if strip_source:
                value = strip_source_artifacts(value)
            cleaned.append(clean_text(value))
        return cleaned
```

#### 3. Model Pipeline Definition (`src/train_model.py` lines 116–144)
```python
def build_pipeline(max_features: int, min_df: int, max_df: float, ngram_max: int, C: float, strip_source: bool = False) -> Pipeline:
    return Pipeline(
        steps=[
            ("cleaner", TextCleaner(strip_source=strip_source)),
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, ngram_max),
                    min_df=min_df,
                    max_df=max_df,
                    max_features=max_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=1000,
                    n_jobs=None,
                    random_state=42,
                    solver="saga",
                ),
            ),
        ]
    )
```

#### 4. Stratified Split, Train-Only Cross-Validation, and Fit (`src/train_model.py` lines 380–415)
```python
    X = data["text_for_model"]
    y = data["label"].map(LABEL_TO_ID).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state,
    )
    pipeline = build_pipeline(
        max_features=args.max_features, min_df=args.min_df, max_df=args.max_df,
        ngram_max=args.ngram_max, C=args.C, strip_source=args.strip_source_artifacts,
    )
    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_state)
    cv_scores = cross_validate(
        pipeline, X_train, y_train, cv=cv,
        scoring={"accuracy": "accuracy", "macro_f1": "f1_macro", "roc_auc": "roc_auc"}, n_jobs=1,
    )
    pipeline.fit(X_train, y_train)
    train_prob = pipeline.predict_proba(X_train)[:, 1]
    test_prob = pipeline.predict_proba(X_test)[:, 1]
```

#### 5. Source-Confounding Diagnostic (`src/evaluation.py` lines 55–93)
```python
    crosstab = (
        pd.crosstab(data[group_col], data[label_col])
        .reindex(columns=list(LABEL_NAMES), fill_value=0)
        .astype(int)
    )
    group_totals = crosstab.sum(axis=1)
    dominant_fraction = crosstab.max(axis=1) / group_totals.replace(0, np.nan)
    confounding_score = float(
        np.average(dominant_fraction.fillna(0.0), weights=group_totals)
    )
    groups_with_real = int((crosstab["REAL"] > 0).sum())
    groups_with_fake = int((crosstab["FAKE"] > 0).sum())
    feasible = groups_with_real >= 2 and groups_with_fake >= 2
```

#### 6. Checksum-Verified Pipeline Loading (`src/model_compat.py` lines 86–104)
```python
def load_pipeline(path: str | Path, *, verify: bool = True) -> Any:
    path = Path(path)
    if verify and verify_checksum(path) is False:
        raise ValueError(
            f"Checksum mismatch for {path}. The artifact does not match its "
            f"{path.name}.sha256 sidecar; it may be corrupted or modified. "
            "Retrain to regenerate it, or pass verify=False to bypass the check."
        )
    pipeline = joblib.load(path)
    return ensure_sklearn_compatibility(pipeline)
```

#### 7. Uncertainty-Aware Prediction (`src/detect_fake_news.py` lines 17–41)
```python
def classify_probability(
    prob_fake: float,
    threshold: float = 0.5,
    uncertainty_margin: float = 0.10,
) -> str:
    half_margin = uncertainty_margin / 2
    lower = max(0.0, threshold - half_margin)
    upper = min(1.0, threshold + half_margin)

    if lower <= prob_fake <= upper:
        return "UNCERTAIN"
    return "FAKE" if prob_fake > upper else "REAL"
```

### Saved Model Files

| File Path | Format | Size (bytes) | Purpose |
|---|---|---:|---|
| `outputs/pipeline.joblib` | joblib / pickle | 433,540 | Preferred end-to-end `Pipeline` (`TextCleaner` + `TfidfVectorizer` + `LogisticRegression`) |
| `outputs/pipeline.joblib.sha256` | UTF-8 text | 66 | SHA-256 hex digest (`e53fb6b653ffb504f58f5e88578fc10dd73b803b6d6f1be94fa637be8e7ad577`) |
| `outputs/vectorizer.joblib` | joblib / pickle | 352,742 | Legacy standalone `TfidfVectorizer` |
| `outputs/model.joblib` | joblib / pickle | 80,879 | Legacy standalone `LogisticRegression` |

---

## 9. Deployment / Application

- **Frameworks:**
  1. **Streamlit Web Dashboard** (`src/streamlit_app.py`)
  2. **Command-Line Interface** (`src/detect_fake_news.py`)
- **How to Run:**
  - Dashboard: `streamlit run src/streamlit_app.py` (or `make app`; supports optional `-- --pipeline <path>`)
  - CLI: `python src/detect_fake_news.py --text "..." [--pipeline outputs/pipeline.joblib] [--threshold 0.5] [--uncertainty-margin 0.10] [--json]`
- **Dashboard Features & Controls (`src/streamlit_app.py` lines 52–123):**
  - Sidebar displays model path, load status, holdout metrics from `outputs/metrics.json` (`Accuracy`, `Macro F1`, `ROC-AUC`), and an educational disclaimer warning.
  - Main panel provides a `text_area` input, `FAKE decision threshold` slider (`0.05`–`0.95`, default `0.50`, step `0.01`), `UNCERTAIN band width` slider (`0.00`–`0.30`, default `0.10`, step `0.01`), and `Analyze` button.
  - Outputs: `Prediction` metric (`REAL` / `FAKE` / `UNCERTAIN`), fake probability percentage, active decision-rule boundaries, confidence progress bar (or warning on `UNCERTAIN`), short-input warning when `< 8` tokens or `< 50` chars (`is_short_input`, lines 39–41), and responsible-use reminder.
- **CLI Output Format (`--json`):**
  ```json
  {
    "label": "REAL | FAKE | UNCERTAIN",
    "prob_fake": 0.54,
    "threshold": 0.5,
    "uncertainty_margin": 0.1,
    "model_path": "outputs/pipeline.joblib"
  }
  ```
- **Screenshots in Repository:** Local screenshot files are **NOT FOUND** in the repository. (`README.md` lines 4 and 388 embed two external GitHub user-attachment image URLs: a project banner and a Streamlit dashboard screenshot, neither of which is stored as a local file in the repo.)

---

## 10. Project History and Management

### Git Summary

- **Total Commits:** **80** commits on `main` (verified via `git rev-list --count --all`).
- **Date Range:** `2025-10-25` (`99f4dfd`) to `2026-08-23` (`f02ce2b`).
- **Contributors:** `Amir` (`88084572+AmirhosseinHonardoust@users.noreply.github.com`) — all 80 commits.

### Major Milestones Timeline (from Git History)

| Date | Commit / PR | Milestone |
|---|---|---|
| `2025-10-25` | `99f4dfd`, `95efaba` | Initial commit (`LICENSE`, `README.md`), initial CSV dataset (`Fake.csv`, `True.csv`), initial `src/` scripts, and baseline artifacts |
| `2026-05-11` | `1bd1b10` – `9471c2f` | Streamlit app and README updates |
| `2026-05-26` – `2026-05-27` | `3be784a` – `3b9f3d9` | Refactored CLI (`detect_fake_news.py`), added `model_compat.py`, `text_clean.py`, `train_model.py` updates |
| `2026-05-29` | `253e51b` (#1) | Added GitHub Actions CI workflow (`.github/workflows/ci.yml`), `class_distribution.png`, `confidence_distribution.png`, and `artifact_environment.json` |
| `2026-06-11` | `93d03b0` (#5) | Added training smoke CI and `tests/test_training_smoke_artifacts.py` |
| `2026-06-15` | `2dbfb72` (#7) | Added `--strip-source-artifacts` leakage-controlled training mode and updated `docs/model_card.md` |
| `2026-06-15` | `26e009a` (#8) | Removed legacy `src/utils.py` |
| `2026-06-15` | `9f0bf65` (#9) | Added `src/evaluation.py` (`source_confounding_report` and `out_of_source_evaluation`) and `tests/test_evaluation.py` |
| `2026-06-15` | `e84ef74` (#10) | Added SHA-256 checksum verification (`docs/security.md`, `model_compat.py`) and pre-`strip_source` pickle compatibility fix |
| `2026-06-15` | `68c208f` (#11), `2fecb15` | Updated CI to validate de-leaked smoke artifacts and uploaded current `outputs/` artifacts with `pipeline.joblib.sha256` |
| `2026-07-11` – `2026-08-23` | `47840f3` – `f02ce2b` | Final `README.md` documentation updates |

### TODOs, Known Bugs, or Notes

- `rg -n -i "todo|fixme|bug|hack|xxx" src tests docs README.md` returned **0 matches**.
- **Known Limitations / Caveats Documented:**
  - `outputs/artifact_environment.json` was trained on `scikit-learn 1.6.1`; loading in newer versions (e.g., `1.7.2` locally) emits `InconsistentVersionWarning` (though `load_pipeline` handles `multi_class` compatibility).
  - `docs/security.md` lines 41–47 notes that `.sha256` sidecars defend against accidental corruption or casual file swaps, not an attacker who can replace both files.

---

## 11. Limitations and Future Scope

### Limitations Evident from Code, Data, and Results

1. **Perfect Source Confounding (`confounding_score = 1.0`):** `politicsNews` = 100% `REAL`, `News` = 100% `FAKE`. Out-of-source holdout is mathematically infeasible (`out_of_source_split_feasible = false`).
2. **Residual Style/Boilerplate Leakage:** Stripping `"Reuters"` only reduces holdout accuracy from `1.000` to `0.995` because `FAKE` articles still contain `"Getty Images"` / `"Featured image"` credit footers and malformed apostrophes (`couldn t`), while `REAL` articles reflect wire-service style (`said`, weekday datelines).
3. **Small Educational Snapshot & Narrow Time Window:** Only 1,991 deduplicated articles from June–December 2017; lacks multi-publisher, multi-topic, and multi-year diversity.
4. **No Factual Verification:** Pure bag-of-n-grams statistical classifier; cannot check claims against external knowledge or evidence (`README.md` lines 85–96).
5. **Single Model Family & No Probability Calibration:** Only Logistic Regression (`C=2.0`, `saga`) is trained; no calibration metrics (Brier score, ECE) or reliability curves are computed.
6. **Short-Text Vulnerability:** Bag-of-n-grams style signals degrade on short headlines (`streamlit_app.py` lines 39–41 warns when `< 8` tokens or `< 50` chars).

### Future Improvements Suggested in Repository (`README.md` lines 561–573, `docs/data_statement.md` lines 34–43, `docs/model_card.md` lines 105–112)

1. Introduce **source-balanced and time-separated datasets** across multiple publishers and years, and run `--eval-out-of-source` on them.
2. Extend **artifact stripping** beyond Reuters datelines/mentions (e.g., `"Getty Images"`, `"Featured image via"`, social embed boilerplate).
3. Validate on **external datasets** from unseen publishers and report metrics sliced by source, topic, and date range.
4. Add **probability calibration metrics** (Brier score, reliability plots).
5. Add **explainability** (SHAP or top per-prediction TF-IDF feature contributions).
6. Add **out-of-distribution detection**, **Docker support**, and explore **stronger NLP models** (e.g., transformer embeddings).

---

## 12. Assets Inventory

All local visual assets in `outputs/charts/` have been copied to `report_assets/`:

| Original Path | Copied Asset Path | Size (bytes) | What It Shows | Best Report Section |
|---|---|---:|---|---|
| `outputs/charts/class_distribution.png` | `report_assets/class_distribution.png` | 27,745 | Bar chart of deduplicated class counts (`REAL: 992`, `FAKE: 999`) | Section 3 (Dataset) / Section 5 (EDA) |
| `outputs/charts/confusion_matrix.png` | `report_assets/confusion_matrix.png` | 24,576 | Holdout confusion matrix heatmap (TN=199, FP=0, FN=0, TP=200) | Section 7 (Results) |
| `outputs/charts/roc_curve.png` | `report_assets/roc_curve.png` | 45,430 | Holdout ROC curve (`AUC = 1.000`) vs random baseline diagonal | Section 7 (Results) |
| `outputs/charts/pr_curve.png` | `report_assets/pr_curve.png` | 27,617 | Holdout Precision-Recall curve (`AP = 1.000`) | Section 7 (Results) |
| `outputs/charts/confidence_distribution.png` | `report_assets/confidence_distribution.png` | 39,403 | Histogram of holdout `max(p, 1-p)` confidence proxy across 20 bins (`0.5`–`1.0`) | Section 7 (Results) / Section 9 (Uncertainty Band) |

*(Note: JSON diagnostic files `outputs/data_profile.json`, `outputs/leakage_report.json`, `outputs/source_confounding_report.json`, `outputs/metrics.json`, `outputs/artifact_environment.json`, and `outputs/holdout_predictions.csv` are structured data result files rather than images and remain in `outputs/`.)*

---

## 13. Reproducibility

### Step-by-Step Setup and Reproduction Commands

1. **Create virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   pip install -r requirements-dev.txt
   ```
   *(Or `pip install -r requirements-lock.txt` to match the bundled artifact package versions.)*

2. **Verify code syntax, linting, and unit tests (observed passing locally: 22 passed, 8 env-gated skipped):**
   ```bash
   python -m compileall src tests
   ruff check src tests
   pytest -q
   ```

3. **Reproduce default (leaked) training & evaluation:**
   ```bash
   python src/train_model.py --real data/True.csv --fake data/Fake.csv --outdir outputs
   ```

4. **Reproduce leakage-controlled (`--strip-source-artifacts`) training & evaluation:**
   ```bash
   python src/train_model.py --real data/True.csv --fake data/Fake.csv --outdir outputs_deleaked --strip-source-artifacts --eval-out-of-source
   ```

5. **Validate generated artifacts & CLI prediction schema:**
   ```bash
   python src/detect_fake_news.py --pipeline outputs/pipeline.joblib --text "Reuters reported that officials released a policy statement after the committee meeting." --json > outputs/prediction.json
   # Windows PowerShell:
   $env:FAKE_NEWS_TRAINING_OUTDIR="outputs"; $env:FAKE_NEWS_PREDICTION_JSON="outputs/prediction.json"; pytest -q tests/test_training_smoke_artifacts.py
   ```

6. **Launch Streamlit dashboard:**
   ```bash
   streamlit run src/streamlit_app.py
   ```

### Random Seeds Used

- `train_test_split`: `random_state=42` (`--random-state 42`, `src/train_model.py` line 387)
- `StratifiedKFold`: `random_state=42` (`src/train_model.py` line 399)
- `LogisticRegression`: `random_state=42` (`src/train_model.py` line 139)
- `GroupShuffleSplit` (in `out_of_source_evaluation`): `random_state=42` (`src/evaluation.py` line 139)

---

## 14. Missing Information

The following items commonly required in a college-level ML report were **NOT FOUND** in the repository and must be supplied by you if needed:

1. **Academic / Report Metadata:** Course name/code, instructor or supervisor name, institution/department, and student ID.
2. **Dataset Provenance & License:** Exact original dataset name, source URL (e.g., Kaggle/ISOT Fake News Dataset if applicable — not stated in repo), sampling methodology used to create the 999-row subsets, and upstream dataset license.
3. **Literature Review & Citations:** Academic papers, related work references, and prior benchmarks to cite in the background section.
4. **Hardware Specifications:** CPU/RAM specs of the machine used to generate the bundled `outputs/` artifacts (only `Windows-10-10.0.19045-SP0` is recorded in `outputs/artifact_environment.json`).
5. **Alternative Model Comparisons:** No other ML/DL models (e.g., MultinomialNB, LinearSVC, Random Forest, LSTM, BERT/DistilBERT) were trained in this repository; only Logistic Regression and the `contains "reuters"` heuristic exist.
6. **Hyperparameter Search Logs:** No GridSearch/Optuna experiment logs exist (hyperparameters `max_features=10000`, `ngram_max=2`, `min_df=2`, `max_df=0.9`, `C=2.0` were set directly).
7. **Training / Loss Curves:** Convex SAGA Logistic Regression does not log per-iteration objective loss curves.
8. **Calibration Metrics:** Brier score and calibration/reliability curve data are not computed (listed under Future Improvements).
9. **Local Dashboard Screenshots:** No local `.png`/`.jpg` screenshot files of the Streamlit UI or banner are stored in the repository (only remote `github.com/user-attachments/assets/...` URLs appear in `README.md`).
10. **External / Unseen-Publisher Test Results:** No external test dataset from non-Reuters / non-2017 sources is present in the repo.
