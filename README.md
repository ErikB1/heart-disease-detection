# Heart Disease Detection

----
A Python repository for training and evaluating classic machine learning models on the UCI Heart Disease dataset. This repository includes data preprocessing, exploratory summaries, model training with hyperparameter tuning, and saving of trained pipelines and performance summaries.

## Project Overview

Many healthcare providers use predictive models to identify individuals at risk of heart disease. This project leverages classic machine learning algorithms—Logistic Regression, Random Forest, Support Vector Machine (SVM), Decision Tree, and K-Nearest Neighbors (KNN)—to classify patients based on their heart health indicators. The steps include:

1. Loading and preprocessing the UCI Heart Disease dataset (`data/heart.csv`).

2. Performing train/test splits with stratification.

3. Running grid‐search cross‐validation to tune hyperparameters for each classifier.

4. Evaluating performance on held-out test data (accuracy, F1-score, precision, recall, ROC-AUC, confusion matrix).

5. Saving the best pipelines as joblib files.

6. Generating summary files (CSV and JSON) that capture cross‐validation metrics and final test metrics.

## Setup

```bash
poetry install
poetry shell
```

## Data Preparation
The `data/heart.csv file` is assumed to follow the UCI Heart Disease dataset format (columns include age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, and target).

### Loading & Cleaning

Run `src/data_preparation.py` to see how the data is loaded and preprocessed under the hood.

- The function `preprocess_data(df)` imputes numeric missing values (if any) using `SimpleImputer(median)`, then returns a clean `DataFrame`.

- `split_data(...)` performs a stratified train/test split (default 80/20, `random_state=42`).

### Accessing Train/Test Splits
If you prefer to import directly from code:

```python
from src.data_preparation import X_train, X_test, Y_train, Y_test, DF
```

- `DF` is the fully preprocessed DataFrame (features + target).

- `X_train, X_test, Y_train, Y_test` are NumPy/pandas objects ready for modeling.

## Exploratory Data Analysis
To get a quick overview of the dataset:

```bash
python -m src.summarize_data
```

By default, this will:

- Print the first five rows.

- Show class balance (percentage of patients with/without heart disease).

- Display summary statistics (mean, standard deviation, min/max) for each feature.

To save a correlation heatmap (PNG) in a directory of your choice:

```bash
python -m src.summarize_data --save_fig_dir=figures
```

## Model Training & Evaluation

The `train_and_evaluate.py` script trains five classifiers with hyperparameter tuning and reports their performance.

### Supported Classifiers

| Name               | Pipeline Components                                |
| ------------------ | -------------------------------------------------- |
| LogisticRegression | `StandardScaler` (optional) + `LogisticRegression` |
| RandomForest       | `RandomForestClassifier`                           |
| SVM                | `StandardScaler` + `SVC(probability=True)`         |
| DecisionTree       | `DecisionTreeClassifier`                           |
| KNeighbors         | `StandardScaler` + `KNeighborsClassifier`          |

For each pipeline we perform `GridSearchCV` for hyperparameter tuning.
It

- Uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.

- `GridSearchCV` scores on `"roc_auc"` by default (so models maximize ROC-AUC).

- After finding the best hyperparameters, the script refits on the entire training set.

### Performance Metrics

For both cross-validation and test evaluation, the following metrics are computed:

- Accuracy

- F1-score

- Precision

- Recall

- ROC-AUC (where applicable)

- Confusion Matrix

- Classification Report (per‐class precision, recall, F1)

To run the script:

```bash
python -m src.models.train_and_evaluate
```
By default, trained pipeline files (`.joblib`) will be saved under `src/models_saved/`. A summary CSV (`heart_disease_model_summary.csv`) and JSON (`heart_disease_model_summary.json`) will appear in `src/results_summary/`.

If you want to specify a different output directory for the model pipelines:

```bash
python -m src.models.train_and_evaluate --save_dir=my_saved_models
```

- The script will create `my_saved_models/` if it does not exist.

- Summary files will still be written to `src/results_summary/`.

## Models & Results

`src/models_saved/` Contains pretrained pipelines (joblib files) for quick inference without retraining. Filenames:

- `DecisionTree_pipeline.joblib`

- `KNeighbors_pipeline.joblib`

- `LogisticRegression_pipeline.joblib`

- `RandomForest_pipeline.joblib`

- `SVM_pipeline.joblib`

`src/results_summary/` contains:

- `heart_disease_model_summary.csv`: A table with one row per classifier, including hyperparameters, CV mean ± std for each metric, and final test metrics.

- `heart_disease_model_summary.json`: Same content in JSON format, suitable for programmatic consumption.