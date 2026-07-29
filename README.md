# Telco Customer Churn: Cost-Aware Retention Modeling

This project turns churn probabilities into auditable retention-capacity trade-offs: who a
retention team could prioritize when it can contact only a fixed share of customers, and what
errors it would accept at each capacity.

## Executive Summary — 30-second view

- **Data:** 7,043 rows and 21 source columns from the IBM Telco Customer Churn sample distributed
  through Kaggle. The source CSV is validated locally and intentionally not redistributed.
- **Model choice:** a random forest was selected by the development-set one-standard-error rule.
  Its five-fold average precision (AP) was **0.663 ± 0.020**; soft voting scored
  **0.671 ± 0.019** (mean ± fold standard deviation), but the random forest was the less-complex
  candidate inside the statistically competitive band.
- **Sealed holdout:** on 1,409 customers with 374 churners, the locked model produced **0.653 AP**,
  **0.844 ROC-AUC**, and **0.136 Brier score**. At the locked 0.50 threshold, precision was
  **67.3%** and recall was **50.0%**.
- **Capacity illustration:** contacting the top 20% by predicted risk meant 282 contacts and reached
  189 of 374 churners: **50.5% churn capture**, **67.0% precision**, and **2.52× lift** over random
  selection. This is a retrospective, hypothetical middle-capacity scenario—not a policy
  recommendation or an estimated causal outreach effect.

[Read the executed notebook](notebooks/customer_churn_retention_analysis.ipynb) ·
[Review the methodology](docs/specs/2026-07-29-telco-churn-retention-design.md) ·
[Reproduce the analysis](#reproduce-locally)

![Outreach capacity and lift across the locked policies](reports/figures/outreach_capacity_lift.png)

## Three-minute view

### The decision belongs to retention operations

The intended decision owner is a retention operations team choosing how many customers it can
responsibly contact. A probability threshold alone does not express that constraint, so the
analysis locks three ranked capacity policies—10%, 20%, and 30%—plus a 0.50 threshold comparator
before opening the holdout. Higher capacity captures more churners but also creates more outreach
to customers who did not churn.

The holdout evidence makes that exchange explicit:

| Locked policy | Contacted | Precision | Churn capture | Lift | False positives | Missed churners |
|---|---:|---:|---:|---:|---:|---:|
| Top 10% risk | 141 (10.0%) | 77.3% | 29.1% | 2.91× | 32 | 265 |
| Top 20% risk — illustration | 282 (20.0%) | 67.0% | 50.5% | 2.52× | 93 | 185 |
| Top 30% risk | 423 (30.0%) | 58.6% | 66.3% | 2.21× | 175 | 126 |
| Probability ≥ 0.50 | 278 (19.7%) | 67.3% | 50.0% | 2.53× | 91 | 187 |

These are retrospective results on the 1,409-row holdout. They measure ranking and classification
behavior; they do not show that an offer would prevent churn.

### Risk and errors concentrate in operationally useful—but noncausal—slices

- **Month-to-month contracts:** 773 customers, a 42.6% observed churn rate, and 56.8% recall. All
  91 false positives at the 0.50 threshold were in this contract group, while 142 churners in the
  group were missed.
- **First-year tenure:** 449 customers in the 0–12 month band, a 47.9% churn rate, and 69.8% recall.
  This slice contained 68 false positives and 65 false negatives.
- **Fiber-optic service:** 613 customers, a 41.1% churn rate, and 61.5% recall, with 78 false
  positives and 97 false negatives.

These patterns are monitoring and investigation prompts, not causes or treatment rules. Gender
and senior-citizen slices are retained as exploratory error diagnostics with sample sizes; they are
not a fairness certification and should not drive differential treatment.

![Permutation importance for the selected model](reports/figures/permutation_importance.png)

### Economics are an assumption grid, not ROI

The sensitivity calculation is deliberately transparent:

```text
illustrative net value
= true positives × retained-customer value × intervention success rate
− customers contacted × contact/incentive cost
```

| Assumption | Values evaluated |
|---|---|
| Contact/incentive cost | $25, $50, $100 |
| Retained-customer value | $250, $500, $1,000 |
| Intervention success rate | 10%, 25%, 50% |

For example, the top-20% policy yields an illustrative **$9,525** only under the specific inputs of
$50 per contact, $500 retained-customer value, and 25% intervention success. None of those inputs
is observed company economics, so this is sensitivity analysis—not verified ROI or claimed savings.

### What I contributed and where the project came from

The work originated as an MS Computer Science capstone and was independently redesigned for
portfolio use. I rebuilt the analysis around a clean Python package, a fixed development/holdout
boundary, shared stratified folds, fold-fitted preprocessing, bounded model search, explicit
calibration selection, capacity-aware decision analysis, synthetic automated tests, machine-readable
artifacts, and reproducible packaging. Course prompts and the original submission are not included.

### Responsible-use boundary

- The data represent a static sample or fictional telco context, not current operational data and
  not a defined production prediction horizon.
- Model outputs are prioritization signals, not automatic customer decisions.
- Feature importance, segment differences, and error patterns are associative; they do not establish
  causality.
- Hypothetical cost scenarios are sensitivity analyses, not verified ROI.
- Group error slices do not constitute a full fairness audit.
- Deployment would require current representative data, stakeholder-defined costs, a defined
  prediction horizon, randomized intervention testing, governance, monitoring, and privacy review.

### What would need to happen next

1. Have retention operations define feasible contact capacity, contact/incentive costs, and the
   service constraints that a policy must respect.
2. Rebuild and prospectively validate the model on current, representative data with an explicit
   prediction horizon and monitored subgroup performance.
3. Test outreach through a randomized intervention with measured incremental retention, customer
   experience, and cost before treating any value estimate as realized impact.

## Technical review

### Leakage boundary and model selection

The dataset is split once with seed 42 into 80% development data and a sealed 20% holdout. The
development partition alone supports EDA, feature-schema inference, candidate search, champion
selection, calibration choice, and policy definition. All candidates reuse the same five shuffled,
stratified folds. The holdout is evaluated once after the model, calibration method, capacities,
and threshold are locked; there is no post-holdout tuning.

Numeric parsing, median imputation, categorical missing-value handling, one-hot encoding, and any
scaling are fitted inside each training fold. `customerID` is used only for validation and alignment,
never as a feature. **No SMOTE** is used: the development churn share is 26.5%, probability quality
matters, and ordinary post-encoding oversampling can create weakly meaningful fractional category
combinations. **No automatic IQR capping** is used because high recurring charges and long tenure
can be legitimate business observations.

Five candidates share the same validation basis: dummy, logistic regression, random forest,
XGBoost, and soft voting. Individual searches are bounded at 30 configurations. Average precision
(AP) is the primary score; it is scikit-learn's step-weighted summary of the precision–recall curve,
not trapezoidal area under that curve. The one-standard-error rule favors the least-complex
statistically competitive candidate rather than automatically choosing the largest mean score.

![Development cross-validation model comparison](reports/figures/cv_model_comparison.png)

### Calibration, final evaluation, and interpretation

Uncalibrated and sigmoid-calibrated random-forest probabilities are compared using development-only
out-of-fold Brier score. The uncalibrated result was **0.1346** versus **0.1353** for sigmoid, so the
lower score selected the uncalibrated output before holdout access. The final holdout Brier score was
0.136. The calibration curve below is development-only evidence.

![Development-only calibration comparison](reports/figures/calibration_curve.png)

Final evaluation reports aggregate ranking, probability, classification, capacity, and segment
diagnostics. Permutation importance measures association with holdout AP under feature shuffling;
correlated features may share or mask importance. Segment tables report their own sample sizes and
error counts. Neither analysis establishes causes or identifies an effective intervention.

### Data contract and public boundary

The loader checks the expected SHA-256, 7,043 × 21 shape, required columns, target labels, numeric
parsing, and unique identifier before analysis. The acquisition page does not provide a clear
redistribution license, so the raw CSV and standalone customer-level exports remain untracked. The
executed notebook and machine-readable reports persist only aggregate error-pattern summaries and
metrics. The repository does not publish trained model binaries or row-level exports.

See [data acquisition and handling](data/README.md) for the source link, checksum, expected filename,
and placement instructions.

### Evidence map

| Path | Purpose |
|---|---|
| [`notebooks/customer_churn_retention_analysis.ipynb`](notebooks/customer_churn_retention_analysis.ipynb) | Executed reader-facing analysis |
| [`src/churn_retention/`](src/churn_retention/) | Shared data, preprocessing, modeling, evaluation, decision, and reporting logic |
| [`reports/metrics/`](reports/metrics/) | Four machine-readable result artifacts |
| [`reports/figures/`](reports/figures/) | Six generated analytical figures |
| [`tests/`](tests/) | Synthetic data-contract, leakage, metric, decision, workflow, and package tests |
| [`docs/specs/2026-07-29-telco-churn-retention-design.md`](docs/specs/2026-07-29-telco-churn-retention-design.md) | Approved methodology and responsible-use design |

## Reproduce locally

Use Python 3.11. Full candidate search and notebook runtime depend on local hardware; no fixed
duration is promised. The analysis command overwrites the aggregate files under `reports/`.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the source linked in
[`data/README.md`](data/README.md), then place it at
`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Validate, test, and run:

```powershell
python -c "from churn_retention.data import load_telco_data; print(load_telco_data('data/WA_Fn-UseC_-Telco-Customer-Churn.csv').shape)"
python -m pytest -q
python -m ruff check .
python -m churn_retention --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --output reports
python -c "from pathlib import Path; import nbformat; from nbclient import NotebookClient; p=Path('notebooks/customer_churn_retention_analysis.ipynb'); n=nbformat.read(p, as_version=4); NotebookClient(n, timeout=600, kernel_name='python3').execute(cwd='.'); nbformat.write(n, p)"
```

### macOS or Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Download the same CSV, place it at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`, then validate,
test, and run:

```bash
python -c "from churn_retention.data import load_telco_data; print(load_telco_data('data/WA_Fn-UseC_-Telco-Customer-Churn.csv').shape)"
python -m pytest -q
python -m ruff check .
python -m churn_retention --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --output reports
python -c "from pathlib import Path; import nbformat; from nbclient import NotebookClient; p=Path('notebooks/customer_churn_retention_analysis.ipynb'); n=nbformat.read(p, as_version=4); NotebookClient(n, timeout=600, kernel_name='python3').execute(cwd='.'); nbformat.write(n, p)"
```

The notebook imports the same package logic as the command-line workflow. To review without
re-executing it, open the checked-in executed notebook directly in GitHub, VS Code, or a compatible
Jupyter interface.

## License

Project code and documentation are available under the [MIT License](LICENSE). The dataset is not
covered by that license and is not redistributed here.
