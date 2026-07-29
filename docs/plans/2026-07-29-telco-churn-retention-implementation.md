# Telco Churn Retention Portfolio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a public, recruiter-first customer-churn portfolio repository that demonstrates leakage-safe modeling, calibrated probabilities, and capacity-aware retention decisions without redistributing the source dataset or overstating business impact.

**Architecture:** A small installable Python package owns every analytical rule. The notebook and a single command-line entry point call the same package functions. Development-only model selection produces a locked model, calibration choice, and outreach-policy definition; only then does a separate function evaluate the untouched holdout. Machine-readable artifacts feed the notebook and README, so every headline claim has one evidence source.

**Tech Stack:** Python 3.11, pandas, NumPy, scikit-learn, XGBoost, SciPy, Matplotlib, seaborn, Jupyter/nbclient, pytest, Ruff, GitHub Actions.

## Global Constraints

- Work only in the new 'telco-churn-retention-modeling' repository. Do not alter the archived D804 course repository.
- Do not connect a remote or publish to GitHub during implementation. Publishing is a separate user-approved step after final review.
- Do not commit the source CSV, derived row-level data, trained model binaries, WGU materials, old notebooks, local paths, IDE settings, ZIP files, credentials, or screenshots.
- Target Python 3.11 and keep runtime plus development dependencies in 'pyproject.toml'.
- Use random seed '42' for every controllable split, fold, search, permutation, and estimator.
- Use a stratified 80/20 development–holdout split and the same shuffled stratified five-fold object for all candidates.
- All target-related EDA, preprocessing fitting, model search, calibration selection, and outreach-policy design must use development data only.
- Do not inspect holdout targets until the champion, calibration method, capacity policies, and reporting fields are locked.
- Do not tune after holdout evaluation.
- Use no SMOTE and no automatic IQR capping.
- Keep candidate search bounded to at most 30 sampled configurations per individual model.
- Select on cross-validation average precision (AP) and apply the approved one-standard-error simplicity rule.
- Compare uncalibrated and sigmoid-calibrated out-of-fold probabilities by Brier score. A tie at reported precision keeps the uncalibrated model.
- Treat the 20% outreach policy as a hypothetical illustration, not a business recommendation.
- Use synthetic fixtures for automated tests. Full data, tuning, notebook execution, and figure QA are release checks rather than CI jobs.
- Follow test-driven development for behavioral code: add one failing test, run it and confirm the expected failure, implement the minimum behavior, then rerun the focused and full suites.
- Keep commits scoped to one task. Before every commit, review 'git diff --check', the staged diff, and repository status.

## Planned File Map

The approved structure is extended by six narrowly scoped files needed to keep responsibilities honest:

- 'tests/conftest.py' — shared synthetic telco fixtures.
- 'tests/test_modeling.py' — model search and champion-selection contracts.
- 'tests/test_evaluation.py' — calibration, metrics, and slice contracts.
- 'src/churn_retention/reporting.py' — tables and figures only; no modeling decisions.
- 'src/churn_retention/workflow.py' and 'src/churn_retention/__main__.py' — the single full-analysis entry point.

No other structural expansion is authorized without updating the design or recording a justified plan deviation.

---

## Task 1: Establish the package, environment, and public boundary

**Files:**

- Create: 'pyproject.toml'
- Create: '.gitignore'
- Create: 'LICENSE'
- Create: 'README.md'
- Create: 'src/churn_retention/__init__.py'
- Create: 'tests/test_package.py'
- Create: 'data/README.md'
- Create directories: 'reports/figures/', 'reports/metrics/'

### Step 1: Add the package import test first

- [ ] Create 'tests/test_package.py':

    from importlib import import_module


    def test_package_imports() -> None:
        package = import_module("churn_retention")
        assert package.__version__ == "0.1.0"

- [ ] Run:

    python -m pytest tests/test_package.py -q

  Expected: collection or import failure because the package and project metadata do not exist.

### Step 2: Add the minimal installable project

- [ ] Create 'pyproject.toml' with these responsibilities:

    [build-system]
    requires = ["setuptools>=75", "wheel"]
    build-backend = "setuptools.build_meta"

    [project]
    name = "telco-churn-retention-modeling"
    version = "0.1.0"
    description = "Leakage-safe churn modeling and cost-aware retention analysis."
    readme = "README.md"
    requires-python = ">=3.11,<3.12"
    license = { text = "MIT" }
    dependencies = [
        "joblib>=1.4",
        "matplotlib>=3.9",
        "numpy>=2.0",
        "pandas>=2.2",
        "scikit-learn>=1.5",
        "scipy>=1.14",
        "seaborn>=0.13",
        "xgboost>=2.1",
    ]

    [project.optional-dependencies]
    dev = [
        "ipykernel>=6.29",
        "nbclient>=0.10",
        "nbformat>=5.10",
        "pytest>=8.3",
        "ruff>=0.8",
    ]

    [project.scripts]
    churn-retention = "churn_retention.__main__:main"

    [tool.setuptools.packages.find]
    where = ["src"]

    [tool.pytest.ini_options]
    testpaths = ["tests"]
    addopts = "-ra"

    [tool.ruff]
    target-version = "py311"
    line-length = 100

    [tool.ruff.lint]
    select = ["E", "F", "I", "B", "UP"]

- [ ] Create 'src/churn_retention/__init__.py':

    __version__ = "0.1.0"

- [ ] Create the initial 'README.md' required by the package build:

    # Telco Customer Churn: Cost-Aware Retention Modeling

    This repository contains a reproducible, leakage-safe customer-churn
    analysis and capacity-aware retention decision study. The full verified
    portfolio narrative will be written after the analysis artifacts are
    generated.

    The source CSV is intentionally not redistributed. See data/README.md.

- [ ] Install the editable development environment with the available Python 3.11 runtime:

    python -m pip install -e ".[dev]"

- [ ] Rerun:

    python -m pytest tests/test_package.py -q

  Expected: '1 passed'.

### Step 3: Lock the public repository boundary

- [ ] Create '.gitignore' covering:

    .venv/
    .worktrees/
    __pycache__/
    *.py[cod]
    .pytest_cache/
    .ruff_cache/
    .ipynb_checkpoints/
    .vscode/
    .idea/
    .env
    *.pkl
    *.pickle
    *.joblib
    *.zip
    data/*.csv
    data/*.parquet

- [ ] Add an MIT 'LICENSE' using the user's confirmed public portfolio name and year 2026. Check the repository Git author first; if the public name cannot be established, ask rather than invent it. The license covers repository code and prose only, not the source dataset.

- [ ] Create 'data/README.md' with:

  - the exact expected filename;
  - the Kaggle 'blastchar/telco-customer-churn' acquisition page;
  - the expected SHA-256 '88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A';
  - a statement that the CSV is intentionally not redistributed because the page does not provide a clear redistribution license;
  - the reference dimensions, 7,043 rows and 21 source columns;
  - a warning not to commit raw or derived customer-level files.

- [ ] Add '.gitkeep' files to retain the empty 'reports/figures/' and 'reports/metrics/' directories. Remove them when Task 7 creates real tracked artifacts.

### Step 4: Verify and commit the foundation

- [ ] Run:

    python -m pytest -q
    python -m ruff check .
    git diff --check
    git status --short

  Expected: tests and lint pass; only Task 1 files are uncommitted; no ignored data or environment files appear.

- [ ] Commit:

    git add pyproject.toml .gitignore LICENSE README.md data src tests reports
    git commit -m "build: establish churn portfolio foundation"

---

## Task 2: Implement the data contract and fixed split

**Files:**

- Create: 'tests/conftest.py'
- Create: 'tests/test_data.py'
- Create: 'src/churn_retention/data.py'

### Step 1: Build a reusable synthetic fixture

- [ ] Add a 'synthetic_telco_frame' fixture in 'tests/conftest.py' with at least 20 rows, both target labels, unique 'customerID', all 21 required source columns, and one blank 'TotalCharges'. Values must include:

  - both genders and senior-citizen values;
  - all three contract types;
  - DSL, fiber optic, and no internet service;
  - churn and non-churn examples in every split-relevant group.

  Generate repeated rows through a deterministic loop, but make every customer identifier unique and keep the full fixture readable.

### Step 2: Write failing data-contract tests

- [ ] Add tests that assert:

    from churn_retention.data import (
        REFERENCE_SHA256,
        DatasetContractError,
        load_telco_data,
        split_development_holdout,
    )


    def test_load_parses_blank_total_charges_as_missing(
        tmp_path, synthetic_telco_frame
    ) -> None:
        path = tmp_path / "telco.csv"
        synthetic_telco_frame.to_csv(path, index=False)

        loaded = load_telco_data(path, verify_checksum=False)

        assert loaded["TotalCharges"].isna().sum() == 1
        assert loaded["TotalCharges"].dtype.kind == "f"


    def test_load_rejects_duplicate_customer_ids(
        tmp_path, synthetic_telco_frame
    ) -> None:
        frame = synthetic_telco_frame.copy()
        frame.loc[1, "customerID"] = frame.loc[0, "customerID"]
        path = tmp_path / "telco.csv"
        frame.to_csv(path, index=False)

        with pytest.raises(DatasetContractError, match="customerID.*unique"):
            load_telco_data(path, verify_checksum=False)


    def test_split_is_stratified_and_reproducible(
        synthetic_telco_frame
    ) -> None:
        first = split_development_holdout(
            synthetic_telco_frame, test_size=0.20, random_state=42
        )
        second = split_development_holdout(
            synthetic_telco_frame, test_size=0.20, random_state=42
        )

        pd.testing.assert_index_equal(first.X_development.index, second.X_development.index)
        pd.testing.assert_series_equal(first.y_holdout, second.y_holdout)
        assert set(first.y_development.unique()) == {0, 1}
        assert first.customer_id_development.is_unique
        assert "customerID" not in first.X_development
        assert "Churn" not in first.X_development

- [ ] Add separate tests for:

  - missing file;
  - checksum mismatch;
  - missing required column;
  - unexpected target label;
  - wrong reference dimensions when checksum verification is enabled;
  - 'Yes' mapping to 1 and 'No' mapping to 0;
  - nonunique identifiers;
  - identifier, target, feature, and row-index alignment.

- [ ] Run:

    python -m pytest tests/test_data.py -q

  Expected: import failure because 'data.py' does not exist.

### Step 3: Implement the contract

- [ ] Add these public types and functions to 'src/churn_retention/data.py':

    REFERENCE_FILENAME: Final[str]
    REFERENCE_SHA256: Final[str]
    REQUIRED_COLUMNS: Final[tuple[str, ...]]


    class DatasetContractError(ValueError):
        """Raised when the local source data violate the documented contract."""


    @dataclass(frozen=True)
    class DataSplit:
        X_development: pd.DataFrame
        X_holdout: pd.DataFrame
        y_development: pd.Series
        y_holdout: pd.Series
        customer_id_development: pd.Series
        customer_id_holdout: pd.Series


    sha256_file(path: Path) -> str


    load_telco_data(
        path: str | Path,
        *,
        verify_checksum: bool = True,
        expected_sha256: str = REFERENCE_SHA256,
    ) -> pd.DataFrame


    split_development_holdout(
        frame: pd.DataFrame,
        *,
        test_size: float = 0.20,
        random_state: int = 42,
    ) -> DataSplit

- [ ] Implement validation in this order so errors remain precise:

  1. path exists and is a file;
  2. checksum matches when enabled;
  3. CSV parses;
  4. required columns exist;
  5. reference dimensions match when checksum verification is enabled;
  6. 'customerID' contains no missing values and is unique;
  7. 'Churn' contains only 'Yes' and 'No';
  8. 'tenure', 'MonthlyCharges', and converted 'TotalCharges' are numeric.

- [ ] Preserve the original row index. Convert only 'TotalCharges' during loading. Map the target and remove target plus identifier inside 'split_development_holdout'.

- [ ] Use 'train_test_split(..., stratify=y, random_state=42)' once and apply its returned indices to features, target, and identifiers.

### Step 4: Verify and commit

- [ ] Run:

    python -m pytest tests/test_data.py -q
    python -m pytest -q
    python -m ruff check .
    git diff --check

  Expected: all tests and lint pass.

- [ ] Commit:

    git add src/churn_retention/data.py tests/conftest.py tests/test_data.py
    git commit -m "feat: enforce telco data contract"

---

## Task 3: Build leakage-safe preprocessing

**Files:**

- Create: 'tests/test_pipeline.py'
- Create: 'src/churn_retention/preprocessing.py'

### Step 1: Write preprocessing tests before implementation

- [ ] Add tests for schema inference, missing-value removal, finite values, unseen categories, stable output columns, and training-only fitted statistics.

- [ ] The training-boundary regression test must use deliberately different medians:

    from churn_retention.preprocessing import build_preprocessor, infer_feature_schema


    def test_numeric_imputer_learns_only_from_fit_rows() -> None:
        training = pd.DataFrame(
            {
                "tenure": [1.0, 3.0, np.nan],
                "MonthlyCharges": [20.0, 30.0, 40.0],
                "TotalCharges": [20.0, 90.0, 160.0],
                "Contract": ["Month-to-month", "One year", "Month-to-month"],
            }
        )
        holdout = pd.DataFrame(
            {
                "tenure": [np.nan, 10_000.0],
                "MonthlyCharges": [50.0, 60.0],
                "TotalCharges": [250.0, 600.0],
                "Contract": ["Two year", "Month-to-month"],
            }
        )
        schema = infer_feature_schema(training)
        transformer = build_preprocessor(schema, scale_numeric=False)

        transformer.fit(training)
        transformed = transformer.transform(holdout)
        names = transformer.get_feature_names_out()
        tenure_index = list(names).index("numeric__tenure")

        assert transformed[0, tenure_index] == pytest.approx(2.0)

- [ ] Add an unseen-category test with 'Contract="Unexpected contract"' only in the transform frame and assert transformation succeeds without changing feature count.

- [ ] Add a test that excludes 'customerID' and 'Churn' defensively if either appears and raises a clear error when no usable features remain.

- [ ] Run:

    python -m pytest tests/test_pipeline.py -q

  Expected: import failure because 'preprocessing.py' does not exist.

### Step 2: Implement schema inference and preprocessing

- [ ] Add:

    @dataclass(frozen=True)
    class FeatureSchema:
        numeric: tuple[str, ...]
        categorical: tuple[str, ...]


    infer_feature_schema(features: pd.DataFrame) -> FeatureSchema


    build_preprocessor(
        schema: FeatureSchema,
        *,
        scale_numeric: bool,
    ) -> ColumnTransformer


    build_model_pipeline(
        estimator: BaseEstimator,
        schema: FeatureSchema,
        *,
        scale_numeric: bool,
    ) -> Pipeline

- [ ] Infer numeric columns from pandas numeric dtypes and categorical columns from object, string, Boolean, or category dtypes. Keep source-column order stable.

- [ ] Numeric branch:

  - median 'SimpleImputer';
  - optional 'StandardScaler' only for scale-sensitive models.

- [ ] Categorical branch:

  - constant 'MissingUnknown' imputation;
  - 'OneHotEncoder(handle_unknown="ignore", sparse_output=False)'.

- [ ] Configure 'ColumnTransformer' to drop unlisted columns, return verbose readable feature names, and produce dense finite arrays suitable for every candidate.

- [ ] Do not fit any transformer inside these builder functions.

### Step 3: Verify and commit

- [ ] Run:

    python -m pytest tests/test_pipeline.py -q
    python -m pytest -q
    python -m ruff check .
    git diff --check

- [ ] Commit:

    git add src/churn_retention/preprocessing.py tests/test_pipeline.py
    git commit -m "feat: add leakage-safe preprocessing"

---

## Task 4: Implement common folds, bounded candidate search, and champion selection

**Files:**

- Create: 'tests/test_modeling.py'
- Create: 'src/churn_retention/modeling.py'

### Step 1: Define and test stable modeling interfaces

- [ ] Add tests for:

  - five shuffled stratified folds with seed 42;
  - the required candidate names;
  - scale-sensitive logistic regression receiving scaling while tree models do not;
  - fixed XGBoost 'scale_pos_weight' candidates exactly '(1.0, 2.0, 3.0)';
  - every search having 'n_iter <= 30';
  - identical fold indices reused for candidates;
  - average precision (AP) as the refit score;
  - the one-standard-error simplicity rule.

- [ ] Test the simplicity rule without fitting expensive models:

    from churn_retention.modeling import select_champion


    def test_select_champion_prefers_simpler_model_within_one_standard_error() -> None:
        summary = pd.DataFrame(
            [
                {
                    "model": "logistic_regression",
                    "mean_test_average_precision": 0.620,
                    "std_test_average_precision": 0.010,
                    "complexity_rank": 1,
                },
                {
                    "model": "xgboost",
                    "mean_test_average_precision": 0.625,
                    "std_test_average_precision": 0.015,
                    "complexity_rank": 3,
                },
            ]
        )

        selected = select_champion(summary, n_splits=5)

        assert selected == "logistic_regression"

- [ ] Add a counter-test where the simpler model falls outside the best model's standard error and XGBoost is selected.

- [ ] Run:

    python -m pytest tests/test_modeling.py -q

  Expected: import failure because 'modeling.py' does not exist.

### Step 2: Implement candidate specifications

- [ ] Add:

    @dataclass(frozen=True)
    class SearchSpec:
        name: str
        estimator: BaseEstimator
        parameter_distributions: Mapping[str, Sequence[object]]
        n_iter: int
        scale_numeric: bool
        complexity_rank: int


    @dataclass
    class SearchOutcome:
        searches: dict[str, RandomizedSearchCV]
        summary: pd.DataFrame
        best_estimators: dict[str, BaseEstimator]


    make_cv(
        *,
        n_splits: int = 5,
        random_state: int = 42,
    ) -> StratifiedKFold


    make_candidate_specs(*, random_state: int = 42) -> dict[str, SearchSpec]


    search_candidates(
        X: pd.DataFrame,
        y: pd.Series,
        schema: FeatureSchema,
        *,
        cv: StratifiedKFold,
        random_state: int = 42,
    ) -> SearchOutcome


    select_champion(summary: pd.DataFrame, *, n_splits: int) -> str


    build_soft_voting_candidate(
        tuned_estimators: Mapping[str, BaseEstimator],
    ) -> BaseEstimator

- [ ] Candidate policy:

  - DummyClassifier: 'DummyClassifier(strategy="prior")' deterministic prevalence baseline, no search;
  - Logistic Regression: 'LogisticRegression' with class weights, 'C', and penalty-compatible solver choices;
  - Random Forest: 'RandomForestClassifier' with class weights, tree count, depth, minimum leaf size, and feature sampling;
  - XGBoost: 'XGBClassifier' with depth, learning rate, estimators, subsampling, column sampling, regularization, and fixed scale weights 1.0/2.0/3.0;
  - Soft Voting: 'VotingClassifier(voting="soft")' assembled after individual searches from suitable tuned probabilistic candidates.

- [ ] Use a multi-metric scoring dictionary with:

  - 'average_precision': 'average_precision';
  - 'roc_auc': 'roc_auc';
  - precision, recall, and F1 scorers with positive label 1 and zero-division safety.

- [ ] Keep Brier score and log loss out of 'RandomizedSearchCV' ranking; they are computed from common out-of-fold probabilities in Task 5.

- [ ] Record mean and standard deviation for every search score, mean fit time, and mean score time. Add explicit 'complexity_rank' and 'search_iterations' columns. Task 5 will append common OOF Brier, log loss, and measured inference time before the model-comparison artifact is final.

- [ ] Compute the best-model standard error as 'best_std / sqrt(n_splits)'. Eligible alternatives
  have mean AP at least 'best_mean - best_standard_error'. Choose the lowest complexity rank among
  eligible candidates; break remaining ties by higher mean AP and then stable model name.

### Step 3: Add a fast integration test

- [ ] Fit only dummy and logistic candidates against the synthetic fixture with a two-fold test CV and tiny search space. Assert:

  - both searches finish;
  - predictions have one probability per input row;
  - the positive-class probability is in '[0, 1]';
  - 'model_comparison' fields are populated.

  This test verifies the pipeline/search seam without running production search sizes.

### Step 4: Verify and commit

- [ ] Run:

    python -m pytest tests/test_modeling.py -q
    python -m pytest -q
    python -m ruff check .
    git diff --check

- [ ] Commit:

    git add src/churn_retention/modeling.py tests/test_modeling.py
    git commit -m "feat: compare churn model candidates"

---

## Task 5: Add out-of-fold calibration, metrics, slices, and case review

**Files:**

- Create: 'tests/test_evaluation.py'
- Create: 'src/churn_retention/evaluation.py'

### Step 1: Write metric and calibration tests

- [ ] Add unit tests with small fixed arrays for:

  - average precision (AP), ROC-AUC, precision, recall, F1, Brier, and log loss;
  - positive-class convention '1';
  - threshold comparison at 0.50;
  - index/probability alignment;
  - empty and single-class slices returning explicit unavailable metrics rather than crashing;
  - calibration tie retaining 'uncalibrated';
  - lower sigmoid Brier selecting 'sigmoid'.

- [ ] Use a pure selection function to test calibration policy:

    from churn_retention.evaluation import choose_calibration_method


    def test_calibration_tie_keeps_uncalibrated() -> None:
        assert (
            choose_calibration_method(
                uncalibrated_brier=0.150004,
                sigmoid_brier=0.150003,
                decimals=4,
            )
            == "uncalibrated"
        )


    def test_lower_reported_sigmoid_brier_selects_sigmoid() -> None:
        assert (
            choose_calibration_method(
                uncalibrated_brier=0.151,
                sigmoid_brier=0.149,
                decimals=4,
            )
            == "sigmoid"
        )

- [ ] Run:

    python -m pytest tests/test_evaluation.py -q

  Expected: import failure because 'evaluation.py' does not exist.

### Step 2: Implement evaluation contracts

- [ ] Add:

    @dataclass(frozen=True)
    class CalibrationAssessment:
        method: Literal["uncalibrated", "sigmoid"]
        uncalibrated_brier: float
        sigmoid_brier: float
        uncalibrated_oof_probability: pd.Series
        sigmoid_oof_probability: pd.Series


    classification_metrics(
        y_true: pd.Series,
        probability: pd.Series,
        *,
        threshold: float = 0.50,
    ) -> dict[str, float | int | None]


    choose_calibration_method(
        *,
        uncalibrated_brier: float,
        sigmoid_brier: float,
        decimals: int = 4,
    ) -> Literal["uncalibrated", "sigmoid"]


    assess_calibration_oof(
        estimator: BaseEstimator,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        cv: StratifiedKFold,
    ) -> CalibrationAssessment


    fit_locked_estimator(
        estimator: BaseEstimator,
        method: Literal["uncalibrated", "sigmoid"],
        X: pd.DataFrame,
        y: pd.Series,
        *,
        cv: StratifiedKFold,
    ) -> BaseEstimator


    segment_performance(
        frame: pd.DataFrame,
        y_true: pd.Series,
        probability: pd.Series,
        *,
        group_columns: Sequence[str],
        threshold: float = 0.50,
    ) -> pd.DataFrame


    representative_errors(
        frame: pd.DataFrame,
        y_true: pd.Series,
        probability: pd.Series,
        *,
        count_per_type: int = 5,
    ) -> pd.DataFrame

- [ ] Generate OOF probabilities only from development rows. For sigmoid comparison, use a fold-safe calibration wrapper whose calibration fit remains inside each outer validation boundary.

- [ ] Preserve the original pandas index in every probability series and reject misaligned indices before computing any metric.

- [ ] Time a fixed-size 'predict_proba' call for each fitted candidate after common OOF comparison and report milliseconds per 1,000 rows. Measure it outside cross-validation, label it as a local benchmark, and never use it to override the approved average precision (AP) plus simplicity selection rule.

- [ ] Segment fields:

  - operational: 'Contract', derived tenure band, 'InternetService';
  - responsibility diagnostics: 'gender', 'SeniorCitizen';
  - output group, group value, n, churn count/rate, mean predicted risk, AP when defined, precision,
    recall, F1, Brier, false positives, and false negatives.

- [ ] Tenure bands must be fixed before holdout evaluation: '0-12', '13-24', '25-48', '49-72'. Do not derive bins from target behavior.

- [ ] Representative errors must omit 'customerID' and preserve only non-identifying explanatory fields, actual class, predicted probability, predicted class, and error type.

### Step 3: Verify and commit

- [ ] Run:

    python -m pytest tests/test_evaluation.py -q
    python -m pytest -q
    python -m ruff check .
    git diff --check

- [ ] Commit:

    git add src/churn_retention/evaluation.py tests/test_evaluation.py
    git commit -m "feat: evaluate calibration and churn errors"

---

## Task 6: Implement capacity policies, value sensitivity, and the locked workflow

**Files:**

- Create: 'tests/test_decision.py'
- Create: 'tests/test_workflow.py'
- Create: 'src/churn_retention/decision.py'
- Create: 'src/churn_retention/reporting.py'
- Create: 'src/churn_retention/workflow.py'
- Create: 'src/churn_retention/__main__.py'

### Step 1: Write exact decision-math tests

- [ ] Test the ranked capacity rule against fixed labels and probabilities:

    from churn_retention.decision import evaluate_outreach_policies


    def test_twenty_percent_policy_flags_exactly_two_of_ten() -> None:
        y = pd.Series([1, 0, 1, 0, 0, 1, 0, 0, 1, 0])
        probability = pd.Series([0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05])

        result = evaluate_outreach_policies(
            y, probability, capacities=(0.20,), threshold=0.50
        )
        row = result.loc[result["policy"] == "top_20_percent"].iloc[0]

        assert row["contacted"] == 2
        assert row["true_positives"] == 1
        assert row["false_positives"] == 1
        assert row["precision"] == pytest.approx(0.5)
        assert row["recall"] == pytest.approx(0.25)
        assert row["lift"] == pytest.approx(1.25)

- [ ] Define the exact rounding contract: ranked capacity contacts 'ceil(n * capacity)' rows, ordered by probability descending with stable original-index tie breaking.

- [ ] Add tests for top 10%, 20%, 30%, threshold 0.50, zero contacts, no positive cases, all positive cases, tied probabilities, and mismatched indices.

- [ ] Test illustrative net value:

    from churn_retention.decision import illustrative_net_value


    def test_illustrative_net_value_formula() -> None:
        assert illustrative_net_value(
            true_positives=8,
            contacted=20,
            retained_customer_value=500,
            intervention_success_rate=0.25,
            contact_cost=50,
        ) == pytest.approx(0.0)

- [ ] Run:

    python -m pytest tests/test_decision.py -q

  Expected: import failure because 'decision.py' does not exist.

### Step 2: Implement decision functions

- [ ] Add:

    CAPACITIES: Final[tuple[float, ...]] = (0.10, 0.20, 0.30)
    CONTACT_COSTS: Final[tuple[int, ...]] = (25, 50, 100)
    RETAINED_VALUES: Final[tuple[int, ...]] = (250, 500, 1000)
    SUCCESS_RATES: Final[tuple[float, ...]] = (0.10, 0.25, 0.50)


    evaluate_outreach_policies(
        y_true: pd.Series,
        probability: pd.Series,
        *,
        capacities: Sequence[float] = CAPACITIES,
        threshold: float = 0.50,
    ) -> pd.DataFrame


    illustrative_net_value(
        *,
        true_positives: int,
        contacted: int,
        retained_customer_value: float,
        intervention_success_rate: float,
        contact_cost: float,
    ) -> float


    build_value_sensitivity(
        policy_results: pd.DataFrame,
        *,
        contact_costs: Sequence[float] = CONTACT_COSTS,
        retained_values: Sequence[float] = RETAINED_VALUES,
        success_rates: Sequence[float] = SUCCESS_RATES,
    ) -> pd.DataFrame

- [ ] Output policy, capacity or threshold, contacted count/share, true positives, false positives, false negatives, precision, recall/churn capture, and lift. Use safe division and explicit 'NaN' where a metric is undefined.

### Step 3: Test the workflow boundary before implementation

- [ ] Add 'tests/test_workflow.py' with dependency-injected lightweight estimators/search settings. Verify:

  - 'develop_model' accepts development features and labels only;
  - it returns a frozen 'LockedDevelopmentResult' containing champion name, fitted candidate template, calibration decision, OOF metrics, and fixed policy definitions;
  - 'evaluate_locked_holdout' separately accepts that locked result plus holdout data;
  - artifact writers reject row-level identifiers;
  - output filenames match the approved four metrics artifacts;
  - calling the synthetic workflow twice with seed 42 produces identical tables.

- [ ] Run:

    python -m pytest tests/test_workflow.py -q

  Expected: import failure because 'workflow.py' does not exist.

### Step 4: Implement the two-stage workflow

- [ ] Add:

    @dataclass(frozen=True)
    class AnalysisConfig:
        random_state: int = 42
        test_size: float = 0.20
        n_splits: int = 5
        capacities: tuple[float, ...] = (0.10, 0.20, 0.30)
        threshold: float = 0.50


    @dataclass(frozen=True)
    class LockedDevelopmentResult:
        champion_name: str
        champion_template: BaseEstimator
        calibration_method: Literal["uncalibrated", "sigmoid"]
        model_comparison: pd.DataFrame
        development_metrics: Mapping[str, object]
        outreach_policy_definition: Mapping[str, object]


    @dataclass(frozen=True)
    class FinalAnalysisResult:
        locked: LockedDevelopmentResult
        holdout_metrics: Mapping[str, object]
        outreach_scenarios: pd.DataFrame
        value_sensitivity: pd.DataFrame
        segment_performance: pd.DataFrame
        representative_errors: pd.DataFrame
        permutation_importance: pd.DataFrame


    develop_model(
        X_development: pd.DataFrame,
        y_development: pd.Series,
        *,
        config: AnalysisConfig,
    ) -> LockedDevelopmentResult


    evaluate_locked_holdout(
        locked: LockedDevelopmentResult,
        X_development: pd.DataFrame,
        y_development: pd.Series,
        X_holdout: pd.DataFrame,
        y_holdout: pd.Series,
        *,
        source_holdout: pd.DataFrame,
        config: AnalysisConfig,
    ) -> FinalAnalysisResult


    run_analysis(
        data_path: str | Path,
        output_root: str | Path,
        *,
        config: AnalysisConfig = AnalysisConfig(),
    ) -> FinalAnalysisResult

- [ ] 'develop_model' performs candidate search, soft-voting construction, common OOF comparison, one-standard-error selection, calibration assessment, and policy locking. It must have no holdout argument.

- [ ] 'evaluate_locked_holdout' fits the locked estimator/calibration on all development rows exactly once, predicts holdout probabilities, computes final metrics, policies, sensitivity grid, slices, representative errors, and permutation importance. It must not tune or alter the locked policy.

- [ ] 'run_analysis' is the only full-data orchestration function. It loads and validates data, performs the split, calls the two stages in order, writes artifacts, and returns the result.

### Step 5: Implement reporting and the command-line entry point

- [ ] In 'reporting.py', add pure artifact functions:

    write_metric_artifacts(
        result: FinalAnalysisResult,
        metrics_dir: str | Path,
    ) -> None


    write_figures(
        result: FinalAnalysisResult,
        *,
        development_frame: pd.DataFrame,
        development_target: pd.Series,
        figures_dir: str | Path,
    ) -> None

- [ ] Write exactly:

  - 'model_comparison.csv';
  - 'holdout_metrics.json';
  - 'outreach_scenarios.csv';
  - 'segment_performance.csv'.

  Include value-sensitivity rows in 'outreach_scenarios.csv' using an explicit 'scenario_type' column rather than adding an undocumented fifth artifact.

- [ ] Write exactly six PNG figures with stable descriptive filenames:

  1. 'development_churn_distribution.png'
  2. 'cv_model_comparison.png'
  3. 'calibration_curve.png'
  4. 'holdout_precision_recall_curve.png'
  5. 'outreach_capacity_lift.png'
  6. 'permutation_importance.png'

- [ ] Use accessible colors, readable labels, direct titles, source/denominator notes where needed, and at least 150 DPI. Close figures after saving.

- [ ] Add an 'argparse' entry point in '__main__.py':

    build_parser() -> argparse.ArgumentParser


    main(argv: Sequence[str] | None = None) -> int

  Required invocation:

    python -m churn_retention --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --output reports

  Return zero on success and a concise nonzero error for missing or invalid data. Do not swallow tracebacks for unexpected programming errors.

### Step 6: Verify and commit

- [ ] Run:

    python -m pytest tests/test_decision.py tests/test_workflow.py -q
    python -m pytest -q
    python -m ruff check .
    git diff --check

- [ ] Commit:

    git add src/churn_retention tests/test_decision.py tests/test_workflow.py
    git commit -m "feat: add cost-aware retention workflow"

---

## Task 7: Execute the real analysis and build the reader-facing notebook

**Files:**

- Create: 'notebooks/customer_churn_retention_analysis.ipynb'
- Create or update: 'reports/metrics/model_comparison.csv'
- Create or update: 'reports/metrics/holdout_metrics.json'
- Create or update: 'reports/metrics/outreach_scenarios.csv'
- Create or update: 'reports/metrics/segment_performance.csv'
- Create or update: six files under 'reports/figures/'
- Update only if evidence requires: source modules and their focused tests

**Required skills during this task:**

- 'data-analytics:jupyter-notebooks' for notebook construction and clean-kernel execution.
- 'data-analytics:visualize-data' for figure design and visual QA.
- 'data-analytics:validate-data' for independent result reconciliation.
- If execution fails or produces unexpected output, use 'superpowers:systematic-debugging' before changing code.

### Step 1: Confirm the private input without staging it

- [ ] Place or confirm the source CSV at the documented local path.

- [ ] Run a read-only validation:

    python -c "from churn_retention.data import load_telco_data; print(load_telco_data('data/WA_Fn-UseC_-Telco-Customer-Churn.csv').shape)"

  Expected: '(7043, 21)'.

- [ ] Run:

    git status --short --ignored

  Expected: the CSV appears only as ignored, never staged.

### Step 2: Run the full analysis once

- [ ] Execute the documented entry point:

    python -m churn_retention --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --output reports

- [ ] Capture elapsed time and any warnings in the implementation report. Treat nonfinite search scores, convergence warnings, failed fits, or inconsistent candidate rows as defects to diagnose, not harmless noise.

- [ ] Once holdout results have been exposed, code changes may fix demonstrated correctness or reproducibility defects only. Do not use holdout performance to change features, candidates, search spaces, calibration, or policies. If a correctness fix invalidates results, discard all previous holdout artifacts, justify the fix with development-only or synthetic evidence, and regenerate the entire evidence chain.

- [ ] Confirm:

  - all five candidates are represented or a documented candidate failure is treated as a blocking issue;
  - no search exceeds 30 configurations;
  - the champion follows the one-standard-error rule;
  - calibration choice follows reported OOF Brier scores;
  - holdout artifacts appear only after the locked development result;
  - every probability is finite and within '[0, 1]';
  - no row-level customer identifier is written.

### Step 3: Independently reconcile artifacts

- [ ] Recompute, in a separate verification process, at least:

  - holdout row count and churn count;
  - average precision (AP), ROC-AUC, Brier, log loss, precision, recall, F1;
  - top-10%, top-20%, top-30%, and threshold-0.50 contact counts;
  - top-20% precision, churn capture, lift, false positives, and missed churners;
  - one row from each value-sensitivity input dimension;
  - segment totals and group sample sizes.

- [ ] Require exact equality for counts and tolerance '1e-10' for recomputed floating-point metrics before rounding.

- [ ] Inspect all CSV/JSON fields for stale, duplicated, or undocumented values.

### Step 4: Build the notebook from source logic

- [ ] Create the notebook with 'nbformat' or Jupyter-native tooling, not manual raw JSON editing.

- [ ] Use the approved section order exactly:

  1. TL;DR
  2. Business context and decision
  3. Data source and quality audit
  4. Development–holdout boundary
  5. Focused development-only EDA
  6. Leakage-safe preprocessing
  7. Candidate-model comparison
  8. Calibration and outreach scenarios
  9. One-time holdout evaluation
  10. Feature and segment interpretation
  11. Limitations, responsible use, and next steps

- [ ] Import analytical logic from 'churn_retention'. Do not copy preprocessing, scoring, threshold, calibration, or value formulas into notebook cells.

- [ ] Make the holdout boundary visible in prose and execution order. Before section 9, do not display holdout target counts, distributions, metrics, or target-related slices.

- [ ] Use the 20% policy as a clearly hypothetical middle-capacity illustration while retaining 10%, 20%, 30%, and 0.50 results.

- [ ] Include representative false-positive and false-negative patterns without customer identifiers.

- [ ] Explain:

  - why average precision (AP) is primary;
  - why SMOTE and IQR capping were not used;
  - why the selected champion may differ from the numerical top score;
  - how calibration was selected;
  - why feature importance and slices are noncausal;
  - why hypothetical net value is not verified ROI.

- [ ] Write TL;DR numbers only after execution, directly from result artifacts.

### Step 5: Execute the notebook from a clean kernel

- [ ] Execute with 'nbclient' or an equivalent clean-kernel command using a timeout long enough for the bounded search.

- [ ] Verify:

  - every code cell has an execution count;
  - no error output or traceback exists;
  - no hidden state is required;
  - rerunning produces the same selected model, reported metrics within deterministic tolerance, and identical count-based policies;
  - notebook output contains no local absolute path.

### Step 6: Perform visual QA

- [ ] Open all six PNG files individually and inspect:

  - title and axis meaning;
  - legible text at normal GitHub width;
  - no label collision or clipping;
  - honest axis range and denominator;
  - color contrast;
  - consistent rounded values;
  - no unsupported causal or ROI language.

- [ ] Inspect notebook-rendered versions as well as standalone PNGs.

### Step 7: Run the full evidence gate and commit

- [ ] Run:

    python -m pytest -q
    python -m ruff check .
    git diff --check
    git status --short --ignored

- [ ] Confirm staged content contains no CSV under 'data/', derived row-level file, model binary, WGU content, local path, or secret.

- [ ] Commit:

    git add notebooks reports src tests
    git commit -m "feat: publish reproducible churn analysis"

---

## Task 8: Write the recruiter-first README, add CI, and perform release audit

**Files:**

- Update: 'README.md'
- Create: '.github/workflows/tests.yml'
- Update if real commands differ: 'data/README.md'
- Update if implementation deviated: 'docs/specs/2026-07-29-telco-churn-retention-design.md'
- Update: 'pyproject.toml' only for verified environment or lint corrections

**Required skills during this task:**

- 'data-analytics:build-report' for recruiter-first narrative structure.
- 'data-analytics:validate-data' for claim-to-artifact reconciliation.
- 'superpowers:verification-before-completion' before any completion claim.
- 'superpowers:requesting-code-review' for final whole-branch review.

### Step 1: Add CI before writing outcome claims

- [ ] Create '.github/workflows/tests.yml' for pushes and pull requests:

    name: tests

    on:
      push:
      pull_request:

    jobs:
      test:
        runs-on: ubuntu-latest
        steps:
          - uses: actions/checkout@v4
          - uses: actions/setup-python@v5
            with:
              python-version: "3.11"
              cache: pip
          - run: python -m pip install --upgrade pip
          - run: python -m pip install -e ".[dev]"
          - run: python -c "import churn_retention"
          - run: python -m pytest -q
          - run: python -m ruff check .

- [ ] Confirm tests use only synthetic fixtures and CI has no data-download step, secret, notebook execution, or full tuning.

- [ ] If available locally, validate the YAML syntax; otherwise inspect indentation and rely on the later GitHub run only after the user approves publishing.

### Step 2: Write the README from verified artifacts

- [ ] Start with the public title:

    # Telco Customer Churn: Cost-Aware Retention Modeling

- [ ] Thirty-second view:

  - one-sentence value proposition;
  - 7,043-row, 21-column source-data statement;
  - champion and why it was selected;
  - verified cross-validation and holdout values;
  - top-20% hypothetical capacity result;
  - outreach-capacity hero chart;
  - links to notebook, methodology, and reproduction.

- [ ] Three-minute view:

  - decision owner and retention-capacity constraint;
  - key operational segments and error patterns;
  - all capacity trade-offs;
  - illustrative value formula and assumption table;
  - personal contribution;
  - limitations and responsible-use boundary.

- [ ] Technical review:

  - data contract and nonredistribution;
  - development/holdout boundary;
  - fold-fitted preprocessing;
  - no SMOTE and no IQR capping;
  - five candidates and bounded tuning;
  - one-standard-error selection;
  - calibration comparison;
  - one-time holdout evaluation;
  - interpretation and segment diagnostics;
  - repository map and reproduction.

- [ ] Use only three or four decision-relevant figures. Prefer capacity/lift, model comparison, calibration, and permutation importance or a stronger verified segment figure.

- [ ] Add honest provenance:

  - originated as an MS Computer Science capstone;
  - independently redesigned for portfolio use;
  - course prompts and original submission are not included;
  - later enhancements include leakage controls, common validation, calibration, decision analysis, tests, and reproducible packaging.

- [ ] Add responsible-use statements from the design without dilution.

- [ ] Do not add unsupported badges, “production-ready,” “deployed,” “high accuracy,” “saved money,” or other claims not supported by artifacts.

### Step 3: Document exact reproduction paths

- [ ] Provide separate concise commands for Windows PowerShell and macOS/Linux:

  1. create Python 3.11 virtual environment;
  2. activate it;
  3. install '.[dev]';
  4. acquire and place the CSV;
  5. run tests;
  6. run the full analysis entry point;
  7. execute or open the notebook.

- [ ] State that full search runtime depends on hardware and avoid promising a duration until measured.

- [ ] Confirm every documented command works in a clean local environment. If Windows uses a nonstandard Python path on this machine, document standard 'py -3.11' and 'python3.11' alternatives without embedding the local absolute runtime path.

### Step 4: Reconcile every public claim

- [ ] Build a claim ledger containing each README number, its artifact filename, field/row, exact stored value, and displayed rounding.

- [ ] Independently check notebook TL;DR and conclusion against the same ledger.

- [ ] Search tracked files for:

  - old GitLab hostnames;
  - “WGU” outside the intentional provenance section;
  - local drive prefixes;
  - 'customerID' values or row-level outputs;
  - old notebook filenames;
  - 'SMOTE' claims inconsistent with the final design;
  - pickle/joblib extensions;
  - unfinished-marker strings or template placeholders;
  - internal workflow or skill names in public-facing files.

- [ ] Use 'git ls-files' to confirm excluded content is absent from the full tracked history of the new repository.

### Step 5: Run final verification

- [ ] From the intended final branch, run fresh:

    python -m pytest -q
    python -m ruff check .
    python -m churn_retention --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --output reports

- [ ] Re-execute the notebook from a clean kernel after the final workflow run.

- [ ] Reconcile artifacts and public numbers one final time.

- [ ] Run:

    git diff --check
    git status --short

  Expected: only Task 8 changes before commit; clean after commit.

- [ ] Commit:

    git add README.md .github data/README.md docs pyproject.toml
    git commit -m "docs: present cost-aware churn portfolio"

### Step 6: Request independent whole-repository review

- [ ] Provide the reviewer:

  - approved design specification;
  - this implementation plan;
  - complete branch diff from the design commit;
  - test, lint, notebook-execution, artifact-reconciliation, and visual-QA evidence.

- [ ] Ask the reviewer to prioritize:

  - leakage or holdout misuse;
  - metric/calibration mistakes;
  - decision-policy and value-formula errors;
  - data-license or privacy boundary violations;
  - README claims not traceable to artifacts;
  - cross-platform reproduction problems.

- [ ] Address validated findings through the review/fix process. Do not silently waive important findings.

### Step 7: Present branch-finish choices

- [ ] After all findings are resolved and fresh verification passes, use the branch-finishing workflow and ask the user whether to:

  1. merge locally;
  2. create a GitHub repository and push;
  3. keep the branch as-is.

  Creating the public GitHub repository remains a separate explicit user decision.

---

## Definition of Done

- [ ] The archived D804 repository remains unchanged and disconnected from its former school remote.
- [ ] The new repository has clean, independent history and no remote unless separately approved.
- [ ] The reference CSV passes checksum, shape, schema, target, numeric, and unique-ID checks.
- [ ] All candidates use the same fixed development split and stratified folds.
- [ ] Preprocessing learns only from training folds; no SMOTE or IQR capping exists.
- [ ] Champion selection, calibration choice, and outreach policies are made without holdout labels.
- [ ] Holdout is evaluated once after the development result is locked, with no later tuning.
- [ ] Four machine-readable metric artifacts and six inspected figures exist.
- [ ] Notebook executes cleanly from top to bottom and imports shared package logic.
- [ ] README headline values and notebook conclusions reconcile with artifacts.
- [ ] Automated tests and Ruff pass locally; GitHub Actions is configured for synthetic-data checks.
- [ ] No raw/derived data, row identifiers, model binaries, local paths, WGU assessment content, secrets, or stale course material is tracked.
- [ ] Provenance, hypothetical economics, noncausal interpretation, fairness limits, and deployment requirements are explicit.
- [ ] A recruiter can identify the problem, method, outcome, and author contribution in roughly 30 seconds.
- [ ] A technical reviewer can verify the leakage boundary, model/calibration logic, and decision calculations.
