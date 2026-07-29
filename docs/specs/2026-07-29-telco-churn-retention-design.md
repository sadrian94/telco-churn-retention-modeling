# Telco Customer Churn: Cost-Aware Retention Modeling

**Design date:** 2026-07-29  
**Status:** Approved for implementation planning

## 1. Purpose

This repository will turn a graduate capstone customer-churn model into a clean, public, job-hunting portfolio project. It will demonstrate how to move from raw customer records to a reproducible, leakage-safe classification workflow and then translate model probabilities into transparent retention-prioritization scenarios.

The project will not present a classifier as a deployed business system. It will show the analytical, modeling, engineering, and decision-making work needed before deployment.

## 2. Portfolio Positioning

### Personal brand

The broader portfolio positions the author as a data and operations professional who combines analytics, machine learning, and engineering judgment to improve decisions and business processes.

### Primary audiences

- Data Scientist
- Applied Data Scientist
- Product, Growth, or Customer Analytics Data Scientist
- Decision Scientist
- Customer or Marketing Analytics Scientist

### Secondary audience

- Junior Machine Learning Engineer

### Evidence this repository must provide

- Business and stakeholder framing
- Data-quality judgment
- Leakage-safe preprocessing and validation
- Imbalanced-class evaluation
- Model comparison and bounded tuning
- Probability calibration
- Capacity-aware decision analysis
- Reproducible Python structure and targeted tests
- Clear communication to technical and nontechnical readers

## 3. Scope

### In scope

- A recruiter-first English README
- One rewritten, fully executed analysis notebook
- Reusable source modules for data, preprocessing, modeling, evaluation, and decision analysis
- A clean development/holdout experiment
- Dummy, logistic-regression, random-forest, XGBoost, and soft-voting candidates
- Bounded hyperparameter search
- Probability calibration assessment
- Outreach-capacity and hypothetical cost-sensitivity scenarios
- Machine-readable result artifacts
- High-signal figures
- Targeted unit tests
- Lightweight GitHub Actions checks
- Data-source, license, provenance, and responsible-use documentation

### Out of scope for phase one

- Streamlit or another web demo
- REST API or model-serving endpoint
- Cloud deployment
- Model registry or production monitoring
- A large MLOps framework
- Heart Disease Bayesian Network work
- Releasing pre-trained pickle or joblib artifacts
- Claiming real retention savings or deployment results
- Adding models solely to inflate the comparison count

## 4. Repository Boundary

The public portfolio repository will be a new Git repository with clean history. The original course repository remains a separate local archive and will not be used as the Git base for the public project.

### Repository name

`telco-churn-retention-modeling`

### Public title

**Telco Customer Churn: Cost-Aware Retention Modeling**

### Proposed structure

```text
telco-churn-retention-modeling/
├── README.md
├── LICENSE
├── pyproject.toml
├── .gitignore
├── data/
│   └── README.md
├── notebooks/
│   └── customer_churn_retention_analysis.ipynb
├── src/
│   └── churn_retention/
│       ├── __init__.py
│       ├── data.py
│       ├── preprocessing.py
│       ├── modeling.py
│       ├── evaluation.py
│       └── decision.py
├── tests/
│   ├── test_data.py
│   ├── test_pipeline.py
│   └── test_decision.py
├── reports/
│   ├── figures/
│   └── metrics/
├── docs/
│   └── specs/
└── .github/
    └── workflows/
        └── tests.yml
```

### Excluded content

The public repository and its history must not include:

- WGU prompts, task documents, inherited README text, or GitLab links
- Course-submission notebooks or HTML exports
- Repository screenshots
- ZIP archives
- `.vscode` settings
- Raw or derived CSV files
- Saved train, validation, test, or resampled splits
- Pickle or joblib model files
- Absolute local paths
- Secrets, tokens, credentials, or private identifiers

### Provenance

The README will state that the project originated as an MS Computer Science capstone and was independently redesigned for a public portfolio. It will distinguish original course work from the later leakage, validation, engineering, and decision-analysis enhancements without reproducing assessment prompts.

## 5. Data Source and Contract

### Source

The project uses the Telco Customer Churn dataset distributed through the Kaggle `blastchar/telco-customer-churn` page and attributed there to IBM sample data.

The Kaggle page identifies the files as belonging to the original authors but does not provide a clear redistribution license. The repository will therefore provide acquisition instructions and will not redistribute the CSV.

### Expected local file

`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

### Expected SHA-256

`88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A`

The loader will fail with a clear message when the file is absent, the checksum differs, required columns are missing, target labels are unexpected, or `customerID` is not unique.

### Minimum schema checks

- 7,043 rows for the reference file
- 21 source columns
- Unique `customerID`
- Target column named `Churn`
- Target labels limited to `Yes` and `No`
- Required numeric fields: `tenure`, `MonthlyCharges`, `TotalCharges`
- Blank `TotalCharges` values treated as missing during parsing

## 6. Experimental Boundary

The fixed experiment flow is:

```text
raw data
→ schema and quality checks
→ stratified 80/20 development–holdout split
→ development-only EDA
→ fold-fitted preprocessing and model search
→ out-of-fold calibration and decision analysis
→ locked champion and reporting policy
→ one-time final holdout evaluation
```

### Split and validation

- Use a fixed random seed of `42`.
- Reserve 20% of rows as the final stratified holdout.
- Use shuffled stratified five-fold cross-validation within development data.
- Reuse the same folds for every model candidate.
- Do not inspect holdout targets during EDA, feature decisions, tuning, calibration selection, or outreach-policy design.
- Do not tune again after final holdout evaluation.

## 7. Preprocessing

### Identifier and target

- Retain `customerID` only for uniqueness and row-alignment checks.
- Exclude it from model features.
- Map `Churn=Yes` to `1` and `Churn=No` to `0` with an explicit validated mapping.

### Numeric features

- Parse `TotalCharges` with invalid or blank strings converted to missing values.
- Fit median imputation inside each training fold.
- Apply scaling only inside model pipelines that require it.
- Do not apply automatic IQR capping. Valid high-charge or long-tenure customers are meaningful observations rather than errors by default.

### Categorical features

- Fit imputation and one-hot encoding inside each training fold.
- Configure the encoder to handle previously unseen categories without failure.
- Preserve transformed feature names for interpretation.

### Required invariants

- No missing or infinite values after transformation.
- Identical transformed feature schema for training and holdout data.
- No preprocessing statistics learned from validation or holdout rows.

## 8. Class-Imbalance Strategy

The project will not use SMOTE in phase one.

Reasons:

- The churn rate is approximately 26.5%, which is meaningful but not extremely rare.
- The original SMOTE workflow ran resampling outside cross-validation.
- Ordinary SMOTE after one-hot encoding can create fractional category combinations with weak business meaning.
- Class weighting and decision-threshold analysis are simpler to audit and explain.

Logistic regression and random forest will use appropriate class-weight candidates. XGBoost will search fixed `scale_pos_weight` candidates of `1.0`, `2.0`, and `3.0`; the search space will not be calculated from validation or holdout labels. The decision layer will explicitly show the trade-off between churn capture and false-positive outreach.

## 9. Candidate Models and Selection

### Candidates

1. `DummyClassifier`
2. Logistic Regression
3. Random Forest
4. XGBoost
5. Soft Voting Classifier assembled from suitable tuned candidates

The voting classifier is a candidate, not a predetermined winner.

### Search policy

- Use bounded `RandomizedSearchCV` spaces.
- Use no more than 30 sampled configurations for an individual candidate.
- Use identical stratified folds.
- Record mean, standard deviation, fit time, and score time.
- Fix all controllable estimator random seeds.

### Primary selection metric

Cross-validation average precision (AP).

### Secondary metrics

- ROC-AUC
- Precision
- Recall
- F1 score
- Brier score
- Log loss
- Fit time
- Inference time

### Simplicity rule

If candidates fall within one standard error of the best mean AP, prefer the simpler, more stable,
and easier-to-explain model. The README must explain any case where the numerically highest score
is not selected.

## 10. Probability Calibration

The selected model will be assessed with out-of-fold development probabilities.

- Compare the uncalibrated model with sigmoid calibration.
- Select sigmoid calibration only when it produces a lower out-of-fold Brier score.
- If Brier scores tie at reported precision, retain the uncalibrated model.
- Report a calibration curve and Brier score.
- Fit the locked calibration choice on all development data before final holdout prediction.

Calibration selection must not use holdout labels.

## 11. Decision Layer

The project will frame predictions as retention-prioritization scenarios rather than automatic decisions.

### Capacity policies

Evaluate these policies using ranked probabilities:

- Contact the top 10% highest-risk customers.
- Contact the top 20% highest-risk customers.
- Contact the top 30% highest-risk customers.
- Use the default probability threshold of `0.50` as a technical comparison.

For each policy, report:

- Number and share of customers flagged
- Precision
- Recall and churn capture
- Lift over random selection
- False positives
- Missed churners

The 20% capacity policy will be the reference illustration in the README, clearly labeled as a hypothetical middle-capacity scenario rather than a recommendation for a real company. All four policies remain visible.

### Hypothetical cost sensitivity

Use the transparent formula:

```text
illustrative net value
= true positives × retained-customer value × intervention success rate
− customers contacted × contact/incentive cost
```

Evaluate a documented grid:

- Contact/incentive cost: `$25`, `$50`, `$100`
- Retained-customer value: `$250`, `$500`, `$1,000`
- Intervention success rate: `10%`, `25%`, `50%`

These values are illustrative inputs, not observed company economics. The project will not state that it generated or would necessarily generate real savings.

## 12. Interpretation and Error Analysis

### Model interpretation

- Use model-agnostic permutation importance for the champion model.
- Preserve readable transformed feature names.
- Use native coefficients or feature importance only as supplementary evidence.
- Describe associations, not causal effects.

### Operational segments

Report performance and probability behavior across:

- Contract type
- Tenure bands
- Internet service type

### Exploratory responsibility slices

Report error slices for:

- Gender
- Senior-citizen indicator

These slices are exploratory diagnostics, not a fairness certification or causal analysis. Small groups must show sample sizes, and unstable results must be labeled accordingly.

### Case review

Inspect representative large false positives and false negatives without exposing customer identifiers. Summarize common feature patterns and their possible operational implications.

## 13. Result Artifacts

The executed workflow will write:

- `reports/metrics/model_comparison.csv`
- `reports/metrics/holdout_metrics.json`
- `reports/metrics/outreach_scenarios.csv`
- `reports/metrics/segment_performance.csv`

Expected high-signal figures:

1. Development-set churn distribution
2. Cross-validation model comparison
3. Calibration curve
4. Precision–recall curve
5. Outreach capacity and lift chart
6. Feature or segment interpretation chart

All README headline claims must be traceable to these executed artifacts.

## 14. Notebook Design

The notebook is a reader-facing analytical report, not a scratchpad. It will execute top to bottom in a clean Python kernel and import production logic from `src/`.

Section order:

1. `TL;DR`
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

The `TL;DR` and conclusions will be written from executed outputs, not estimates.

## 15. README Design

The README will support three reading depths.

### Thirty-second view

- One-sentence value proposition
- Dataset size
- Champion model
- Verified CV and holdout results
- Outreach-capacity hero chart
- Links to the notebook, methodology, and reproduction steps

### Three-minute view

- Business problem and stakeholder
- Retention-capacity constraint
- Key findings and actionable segments
- Outreach trade-offs
- Assumptions and limitations
- Clear statement of the author's contribution

### Technical review

- Leakage boundary
- Preprocessing design
- Class-imbalance decision
- Candidate models and bounded tuning
- Selection and simplicity rules
- Calibration
- Holdout evaluation
- Error slices
- Repository structure and local reproduction

The README will use three or four of the most decision-relevant figures. It will not use unsupported badges, vague claims such as "high accuracy," or language implying production deployment.

## 16. Testing and CI

### Data tests

- Required columns and expected target labels
- Unique `customerID`
- Blank `TotalCharges` parsed as missing
- Clear missing-file and checksum-mismatch errors

### Pipeline tests

- No missing or infinite transformed values
- Unseen categories transform successfully
- Training and holdout schemas align
- Preprocessing fits only on supplied training rows

### Evaluation tests

- Row and probability alignment
- Correct metric inputs and positive-class convention
- Graceful handling of single-class or empty slices

### Decision tests

- Capacity policies flag the intended share of rows
- Precision, recall, lift, and count calculations
- Hypothetical net-value formula
- Safe divide-by-zero behavior

### GitHub Actions

On pushes and pull requests, CI will run:

- Package import smoke test
- `pytest`
- `ruff check`

Tests will use synthetic fixtures and will not require the private local CSV. CI will not run full tuning or execute the notebook.

## 17. Reproducibility

- Target Python 3.11.
- Manage runtime and development dependencies in `pyproject.toml`.
- Document Windows and macOS/Linux setup commands.
- Fix controllable random seeds.
- Use one shared source implementation for notebook and tests.
- Provide a single documented full-analysis entry point.
- Do not commit generated model binaries.

Before release, execute the notebook from a clean kernel and reconcile README values against the machine-readable artifacts.

## 18. Responsible Use

The README and notebook must state:

- The data represent a sample or fictional telco context rather than current operational data.
- Model outputs are prioritization signals, not automatic customer decisions.
- Feature importance does not establish causality.
- Hypothetical cost scenarios are sensitivity analyses, not verified ROI.
- Group error slices do not constitute a full fairness audit.
- Deployment would require current data, stakeholder-defined costs, intervention testing, governance, monitoring, and privacy review.

## 19. Completion Criteria

The project is complete when:

1. A fresh clone can follow the README to create the environment and acquire the dataset.
2. The reference data file passes schema and checksum validation.
3. All automated tests pass locally and in GitHub Actions.
4. The notebook executes from a clean kernel without errors, tracebacks, or hidden state.
5. Every candidate uses the same development split and cross-validation folds.
6. Preprocessing, calibration, and decision design do not use holdout labels.
7. Holdout evaluation occurs only after the champion and reporting policy are locked.
8. README headline values reconcile with report artifacts.
9. A recruiter can identify the problem, method, outcome, and author contribution in approximately 30 seconds.
10. A technical reviewer can verify leakage prevention, calibration, and decision calculations.
11. Public Git history contains none of the excluded course, data, binary, local-path, or credential material.
12. Provenance and limitations are explicit and accurate.
