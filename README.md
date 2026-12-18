# Mortgage Loan Denial Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.13-blue) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange) ![CatBoost](https://img.shields.io/badge/Model-CatBoost-yellow) ![Dataset](https://img.shields.io/badge/Dataset-HMDA%202025-blue)

A machine learning research project investigating whether historical mortgage denial outcomes can be predicted accurately without directly incorporating applicants' demographic characteristics.

**Ramapo College of New Jersey | CMPS 320 — Machine Learning | Final Group Project**

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Model Performance](#model-performance)
- [Final Model](#final-model)
- [Feature Importance](#feature-importance)
- [Demographic Fairness](#demographic-fairness)
- [Getting Started](#getting-started)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Contributors](#contributors)
- [References](#references)

## Project Overview

Mortgage lending decisions involve financial, loan, property, and applicant characteristics. This project uses supervised binary classification to investigate patterns in historical mortgage decisions in New Jersey, compare machine learning algorithms, and assess the impact of removing direct demographic predictors.

### Research Objectives

- Predict whether a home-purchase mortgage application was approved or denied.
- Compare traditional classifiers, boosting algorithms, neural networks, and ensembles.
- Improve minority-class prediction through hyperparameter and classification threshold optimization.
- Identify influential predictors and potential target leakage or selection-induced shortcuts.
- Evaluate whether removing direct demographic information preserves predictive performance and reduces observed group-level disparities.

**Key finding:** The preferred CatBoost model achieved an F1-score of **0.5741** and ROC-AUC of **0.8429** using 27 predictors, retaining approximately 99.69% of the original optimized CatBoost model's F1-score while excluding preapproval and direct demographic predictors.

## Dataset

The project uses the 2025 Home Mortgage Disclosure Act (HMDA) loan-level dataset for New Jersey, available through the FFIEC/CFPB HMDA platform.

| Dataset characteristic | Value |
| --- | ---: |
| Original records | 370,769 |
| Original columns | 99 |
| Eligible home-purchase applications | 94,379 |
| Final modeling applications | 85,352 |
| Approved applications | 76,358 (89.46%) |
| Denied applications | 8,994 (10.54%) |
| Training applications | 68,281 |
| Test applications | 17,071 |

### Target Variable

The binary target, `denied`, is derived from `action_taken` after retaining home-purchase applications (`loan_purpose == 1`).

| HMDA action code | Outcome | Target |
| --- | --- | ---: |
| 1 | Loan originated | 0 |
| 2 | Application approved but not accepted | 0 |
| 3 | Application denied | 1 |

Other outcomes, including withdrawn, incomplete, purchased loans, and separate preapproval outcomes, are excluded. The positive class is denial. These labels represent historical lending decisions, not independently established creditworthiness.

### Predictor Categories

- **Financial:** income, debt-to-income ratio, loan-to-value ratio, loan amount, property value.
- **Loan and property:** loan type, loan term, lien status, occupancy, construction and housing characteristics.
- **Geographic and socioeconomic:** county, metropolitan area, census tract characteristics and area income measures.
- **Demographic:** age, race, ethnicity and sex of applicants and co-applicants, used in initial experiments and fairness evaluation but excluded as direct inputs to the preferred model.

## Methodology

```mermaid
flowchart TD
    A[Raw NJ HMDA data] --> B[Filter eligible home-purchase outcomes]
    B --> C[Exploratory analysis and feature cleaning]
    C --> D[Missing-value filtering]
    D --> E[Stratified 80/20 split]
    E --> F[Training and preprocessing]
    F --> G[Model comparison and optimization]
    G --> H[Feature importance and ablation]
    H --> I[Demographic fairness evaluation]
    I --> J[Preferred CatBoost configuration]
    E --> K[Held-out test evaluation]
    J --> K
```

### 1. Exploratory Analysis and Feature Selection

The notebook examines feature distributions, missingness, denial rates, redundancy, and categorical associations using chi-square tests and Cramér's V. Pricing and closing-cost variables that are systematically unavailable for denied applications are removed to reduce target leakage. Redundant and outcome-dependent fields are also excluded.

### 2. Missing-Value Treatment and Preprocessing

Applications must have at least three of four core financial variables available: income, debt-to-income ratio, loan-to-value ratio, and property value. Remaining numerical missing values are median-imputed for conventional models, categorical missingness is represented explicitly, numerical measurements are standardized, and categorical predictors are one-hot encoded. CatBoost uses its native categorical feature handling.

The data is split using stratification and `random_state=42`. Conventional preprocessing is fitted on the training partition and applied to the test partition. The notebook's initial preprocessing is performed before some internal cross-validation experiments, so those validation estimates should not be treated as fully leakage-free fold-level pipeline estimates.

### 3. Model Development and Optimization

The following classifiers are evaluated:

| Traditional models | Advanced models |
| --- | --- |
| Logistic Regression | XGBoost |
| Decision Tree | CatBoost |
| Random Forest | Deep Neural Network (scikit-learn MLPClassifier) |

Additional experiments include probability-based ensembles and stacking. The workflow uses stratified cross-validation, grid-search hyperparameter tuning, class weighting where applicable, and classification threshold optimization using training out-of-fold predictions. F1-score is the primary optimization metric because denial is the minority class.

### 4. Evaluation Metrics

- **Accuracy:** proportion of correctly classified applications.
- **Precision:** proportion of predicted denials that were actually denied.
- **Recall:** proportion of actual denials correctly identified.
- **F1-score:** harmonic mean of precision and recall.
- **ROC-AUC:** ability to rank denied applications above approved applications across thresholds.
- **Average Precision (AP):** summary of precision-recall performance across thresholds.

## Model Performance

The majority-class baseline achieves 89.46% accuracy by predicting every application as approved, but identifies no denials. This illustrates why accuracy alone is insufficient.

### Optimized Test-Set Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority-class baseline | 0.8946 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1054 |
| Logistic Regression | 0.9076 | 0.5786 | 0.4541 | 0.5089 | 0.8175 | 0.5483 |
| Decision Tree | 0.9239 | 0.7294 | 0.4419 | 0.5504 | 0.7916 | 0.5153 |
| Random Forest | 0.9162 | 0.6388 | 0.4719 | 0.5428 | 0.8347 | 0.5403 |
| XGBoost | 0.9214 | 0.6756 | 0.4886 | 0.5671 | 0.8496 | 0.6189 |
| Deep Neural Network | 0.9267 | 0.7894 | 0.4147 | 0.5437 | 0.8353 | 0.5846 |
| CatBoost (original optimized) | 0.9250 | 0.7129 | 0.4830 | **0.5759** | 0.8544 | 0.6238 |
| Full Stacking Ensemble | 0.9255 | 0.7207 | 0.4792 | 0.5756 | 0.8555 | 0.6274 |
| CatBoost without preapproval | 0.9234 | 0.6953 | 0.4858 | 0.5720 | 0.8462 | 0.6175 |
| **Preferred CatBoost (27 predictors)** | **0.9269** | **0.7436** | **0.4675** | **0.5741** | **0.8429** | **0.6151** |

The table reports selected configurations; the notebook contains the full ensemble comparison. Original CatBoost achieved the highest observed F1-score, while the full stack achieved comparable performance. The preferred model was selected for its balance of performance, reduced feature complexity, and fairness considerations rather than the highest test F1 alone.

## Final Model

The preferred CatBoost configuration excludes preapproval and ten direct demographic predictors.

| Configuration | Raw predictors | Threshold | Test F1-score |
| --- | ---: | ---: | ---: |
| Original optimized CatBoost | 38 | 0.51 | 0.5759 |
| Without preapproval | 37 | 0.50 | 0.5720 |
| Without preapproval and direct demographics | 27 | 0.54 | 0.5741 |

- **92.69% accuracy**
- **74.36% precision** — approximately three out of four predicted denials match historical denials.
- **46.75% recall** — slightly less than half of historical denials are identified.
- **28.95% fewer raw predictors** than the original optimized CatBoost.

The preferred model retains the optimized hyperparameters and uses a threshold selected through stratified cross-validation. Geographic and socioeconomic predictors remain, so demographic proxies may still influence predictions.

## Feature Importance

Built-in and permutation importance analyses identify debt-to-income ratio as the dominant predictor after removing preapproval. Other influential variables include loan type, loan-to-value ratio, income, property value, and loan amount.

In the intermediate 37-predictor model, permuting debt-to-income ratio reduced Average Precision by approximately 0.4167, a relative reduction of 67.48%.

### Preapproval Shortcut

All retained applications involving preapproval requests were associated with approved outcomes under the selected outcome definition. This creates a selection-induced predictive shortcut. Removing preapproval reduced F1-score only from 0.5759 to 0.5720, motivating its exclusion from the preferred configuration. Removing this feature does not eliminate the underlying selection bias.

Feature importance describes predictive associations, not causal effects.

## Demographic Fairness

Two CatBoost configurations, both excluding preapproval, are compared with and without direct demographic predictors. Group-level analysis examines predicted denial rates and classification error rates, particularly false positives (historically approved applications predicted as denied).

At a common threshold of 0.50:

| Group comparison | FPR gap with demographics | FPR gap without demographics | Relative gap reduction |
| --- | ---: | ---: | ---: |
| Black–White | 2.64 percentage points | 1.77 percentage points | 32.95% |
| Hispanic–Non-Hispanic | 2.29 percentage points | 1.45 percentage points | 36.68% |

Removing direct demographic predictors preserves comparable overall performance and reduces several observed disparities. However, some groups experience increased false-positive rates, residual disparities remain, and small subgroup sizes limit interpretation. These descriptive findings do not establish fairness, legal compliance, or absence of discrimination.

## Getting Started

### Core Project Files

```text
.
├── project.ipynb    # Complete analysis, modeling and evaluation
├── state_NJ.csv     # Raw NJ HMDA dataset (obtain separately if absent)
└── README.md        # Project documentation
```

### Requirements

The saved notebook reports Python 3.13.17. The primary dependencies are pandas, NumPy, Matplotlib, Seaborn, SciPy, scikit-learn, XGBoost, CatBoost, and Jupyter. Exact package versions are not pinned here; use compatible versions and record your environment for reproducibility.

From the cloned repository directory, create a virtual environment:

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost catboost jupyterlab ipykernel
```

### Obtain the Data

1. Visit the [HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/).
2. Obtain the 2025 New Jersey loan-level data with the full set of fields and outcomes used by the project.
3. Save the CSV as `state_NJ.csv` in the same directory as `project.ipynb`.

The notebook reads the CSV using a relative path. The source CSV is approximately 140 MB (134 MiB), exceeding GitHub's standard 100 MiB per-file limit. Keep it outside ordinary Git tracking or use Git LFS if the team explicitly chooses to distribute it through the repository.

### Run the Notebook

```bash
jupyter lab project.ipynb
```

Select the environment created above, restart the kernel, and run all cells in order. The notebook covers data loading, exploratory analysis, cleaning, preprocessing, model fitting, optimization, feature importance, fairness analysis, and final evaluation. Hyperparameter searches and stacking may take considerable time depending on hardware.

The reported results come from saved notebook outputs. Exact reproduction may depend on library versions, hardware, and the dataset release. A fresh end-to-end execution has not been verified as part of preparing this README.

## Limitations

- **Class imbalance:** only 10.54% of applications were denied; the preferred model misses more than half of actual denials.
- **Selection bias:** filtering lending outcomes and missing financial information changes the analyzed population.
- **Missing information:** actual credit scores, detailed credit history, assets, and employment stability are unavailable.
- **Historical labels:** historical decisions may reflect existing inequities and are not independent measures of creditworthiness.
- **Indirect demographic proxies:** geographic and socioeconomic variables can retain demographic information.
- **Validation:** repeated test-set inspection, preprocessing before some internal folds, and non-fully-nested stacking may introduce optimism into reported estimates.
- **Generalizability:** the analysis covers one state and one reporting year.
- **Fairness uncertainty:** subgroup estimates can be unstable; formal confidence intervals, significance tests, and intersectional analysis are not established here.
- **Interpretability:** feature importance is not evidence of causation.

## Future Work

- Evaluate random oversampling, undersampling, SMOTENC, and alternative class weighting using training-fold-only resampling and out-of-fold threshold selection.
- Investigate alternative missing-value treatments and broader lending outcome definitions.
- Validate using additional states, reporting years, and independent datasets.
- Use fully nested cross-validation and fold-specific preprocessing.
- Explore SHAP explanations and indirect demographic proxy analysis.
- Investigate fairness-aware learning, calibration, subgroup confidence intervals, and intersectional fairness.

## Contributors

- Adam M.
- Abdurahim Sanginov
- Jay Munoz
- Zakwan Dadabhai

## References

- [FFIEC/CFPB HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/)
- [HMDA Loan-Level Dataset Field Documentation](https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [CatBoost Documentation](https://catboost.ai/docs/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)

## Research Use and License

This repository is an academic research project, not a production mortgage underwriting system. Its predictions should not be used to approve or deny real applications. No software license is asserted by this README; consult the repository's license, if provided, and applicable dataset terms before redistribution or reuse.
