# Finding Donors for CharityML

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-0.17%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-2ea44f?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

> A supervised learning pipeline to identify potential high-income donors for a charity organization, built on U.S. Census data.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Models Evaluated](#models-evaluated)
- [Results](#results)
- [Key Findings](#key-findings)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Technologies](#technologies)

---

## Project Overview

This project was completed as part of the **Udacity Machine Learning Engineer Nanodegree**. The goal is to apply supervised learning techniques to real-world U.S. Census data to determine which individuals are most likely to donate to a charity organization.

The full pipeline covers exploratory data analysis, feature engineering, model selection, hyperparameter tuning, and feature importance analysis.

---

## Business Problem

**CharityML** is a fictitious Silicon Valley charity that supports aspiring machine learning practitioners. After mailing nearly 32,000 letters, they discovered that virtually all donations came from individuals earning **more than $50,000 per year**.

With nearly **15 million** working Californians as a potential target population, sending mail to every resident would be cost-prohibitive. This project builds a classification model to identify the most likely donors, dramatically reducing outreach costs while maximizing donation yield.

---

## Dataset

The dataset is derived from the **1994 U.S. Census database** and contains 45,222 records with 13 features.

| Feature | Type | Description |
|---|---|---|
| `age` | Continuous | Age of the individual |
| `workclass` | Categorical | Employment sector |
| `education_level` | Categorical | Highest level of education |
| `education-num` | Continuous | Years of education |
| `marital-status` | Categorical | Marital status |
| `occupation` | Categorical | Type of occupation |
| `relationship` | Categorical | Relationship role in household |
| `race` | Categorical | Race of the individual |
| `sex` | Categorical | Sex of the individual |
| `capital-gain` | Continuous | Capital gains in the year |
| `capital-loss` | Continuous | Capital losses in the year |
| `hours-per-week` | Continuous | Weekly hours worked |
| `native-country` | Categorical | Country of origin |
| **`income`** | **Target** | **Whether income exceeds $50,000** |

**Key statistic:** Only **24.78%** of individuals in the dataset earn more than $50,000 annually, making this a moderately imbalanced classification problem.

---

## Project Workflow

```
Census Data
    |
    v
Data Exploration       -- Summary statistics, class distribution
    |
    v
Data Preprocessing     -- Log transformation, MinMax scaling, one-hot encoding
    |
    v
Naive Predictor        -- Establishes performance baseline
    |
    v
Model Evaluation       -- 3 supervised learners at 1%, 10%, 100% training size
    |
    v
Best Model Selection   -- Justified on accuracy, F-score, and compute cost
    |
    v
Hyperparameter Tuning  -- GridSearchCV with 5-fold cross-validation
    |
    v
Feature Importance     -- Extracted via feature_importances_
    |
    v
Reduced Feature Model  -- Performance comparison using top 5 features
```

---

## Models Evaluated

Three supervised learning algorithms were selected and benchmarked at increasing training sizes:

### 1. Gaussian Naive Bayes
A probabilistic classifier that applies Bayes' theorem under the conditional independence assumption. Selected as a fast probabilistic baseline.

### 2. Decision Tree Classifier
A tree-based algorithm that partitions the feature space using information gain. Selected for its interpretability and natural handling of categorical features.

### 3. AdaBoost Classifier (Selected Model)
An ensemble boosting method that iteratively trains weak learners and re-weights misclassified samples at each round. Selected for its superior generalization performance and robustness to class imbalance.

---

## Results

### Naive Predictor Baseline

| Metric | Score |
|---|---|
| Accuracy | 0.2478 |
| F-score (beta=0.5) | 0.2917 |

### Model Comparison (100% Training Data, Test Set)

| Model | Test Accuracy | Test F-score |
|---|---|---|
| Gaussian Naive Bayes | 0.5977 | 0.4209 |
| Decision Tree | 0.8186 | 0.6279 |
| **AdaBoost** | **0.8483** | **0.7029** |

### Optimized AdaBoost (GridSearchCV)

Best hyperparameters: `n_estimators=200`, `learning_rate=1.0`

| Metric | Unoptimized | Optimized |
|---|---|---|
| Accuracy | 0.8483 | 0.8495 |
| F-score (beta=0.5) | 0.7029 | 0.7039 |

### Feature Selection Comparison (Top 5 Features vs. All 103)

| Metric | Full Model | Reduced Model |
|---|---|---|
| Accuracy | 0.8495 | 0.8468 |
| F-score (beta=0.5) | 0.7039 | 0.7052 |

The 5-feature model performs virtually on par with the full model, demonstrating that most predictive signal is concentrated in a small subset of features.

---

## Key Findings

**Top 5 most predictive features identified by AdaBoost:**

1. `capital-gain` -- Direct wealth indicator; highest feature importance at ~24.6%
2. `marital-status (Married-civ-spouse)` -- Socioeconomic proxy; ~15.2%
3. `capital-loss` -- Investment activity indicator; ~10.6%
4. `education-num` -- Years of education correlate strongly with earning potential; ~10.3%
5. `age` -- Career progression and seniority; ~9.7%

Capital loss appearing in the top 5 was a notable finding -- individuals who experience investment losses are still active market participants, which itself signals a higher wealth tier. The presence of `hours-per-week` was notably absent from the top 5 despite intuitive expectations, suggesting that structural and wealth-indicator features outweigh labor input alone in predicting income class.

---

## Installation

**Requirements:** Python 3.8 or higher

```bash
git clone https://github.com/mukhtardualeh/finding-donors-charityml.git
cd finding-donors-charityml
pip install -r requirements.txt
```

**requirements.txt contents:**

```
numpy
pandas
scikit-learn>=0.17
matplotlib
jupyter
```

---

## Usage

Launch the notebook from the project directory:

```bash
jupyter notebook finding_donors.ipynb
```

All code cells are pre-executed and outputs are embedded. You can re-run individual sections or execute the full notebook from top to bottom.

---

## Project Structure

```
finding-donors-charityml/
|
|-- finding_donors.ipynb    # Main project notebook (fully executed)
|-- report.html             # HTML export of the executed notebook
|-- census.csv              # U.S. Census dataset
|-- visuals.py              # Supplementary visualization helper (Udacity)
|-- README.md               # Project documentation
```

---

## Technologies

| Tool | Purpose |
|---|---|
| Python | Core programming language |
| pandas | Data loading, manipulation, and encoding |
| NumPy | Numerical operations and array handling |
| scikit-learn | Model training, evaluation, and grid search |
| Matplotlib | Visualization support via visuals.py |
| Jupyter Notebook | Interactive development environment |

---

## Acknowledgments

Dataset sourced from the UCI Machine Learning Repository. Project structure and evaluation framework provided by Udacity as part of the Machine Learning Engineer Nanodegree curriculum.
