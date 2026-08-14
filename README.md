# 🏠 House Price Prediction — Machine Learning

A complete end-to-end machine learning project for predicting residential house prices using the **House Prices - Advanced Regression Techniques** dataset from Kaggle.

The project explores the complete data science workflow, including exploratory data analysis, data cleaning, feature engineering, feature selection, dimensionality reduction, machine learning pipelines, model comparison, ensemble modeling, evaluation, and Kaggle submission generation.

---

## 📌 Project Overview

The goal of this project is to predict the final sale price of residential properties in **Ames, Iowa** using the features provided in the Kaggle House Prices dataset.

The dataset contains information describing different aspects of residential properties, including:

- Property quality
- Living area
- Basement characteristics
- Garage information
- Exterior and interior features
- Neighborhood information
- House age and remodeling information
- Sale characteristics

The target variable is:

**`SalePrice`**

---

## 🎯 Objectives

The main objectives of this project are to:

- Understand the structure and quality of the dataset.
- Identify important data quality problems through EDA.
- Clean and prepare the dataset for machine learning.
- Handle missing values and outliers.
- Transform skewed and zero-inflated features.
- Explore feature selection and feature extraction techniques.
- Build and compare three different preprocessing pipelines.
- Compare multiple regression models.
- Select the best-performing pipeline and final model.
- Train the final model and generate Kaggle predictions.

---

## 📂 Dataset

This project uses the Kaggle competition:

**House Prices - Advanced Regression Techniques**

Kaggle competition:

https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

The competition provides:

- `train.csv` — training data containing the target `SalePrice`
- `test.csv` — competition test data without `SalePrice`
- `sample_submission.csv` — required submission format
- `data_description.txt` — description of the dataset features

The Kaggle dataset is not included in this repository. It must be downloaded from the competition page.

---

# 🔍 Exploratory Data Analysis

The project begins with Exploratory Data Analysis (EDA) to understand the structure and quality of the dataset.

Descriptive statistics, visualizations, and profiling were used to identify:

- Missing values
- Outliers
- Highly dominant categorical categories
- High-cardinality categorical features
- Low-frequency categories
- Skewed continuous variables

`ydata-profiling` was also used to generate automated dataset reports.

---

# 🧹 Data Cleaning

Based on the findings from EDA, several data cleaning operations were performed.

### Categorical missing values

For selected categorical features, missing values were interpreted as the absence of the corresponding property feature and replaced with:

`non-existent`

### Feature type correction

`MSSubClass`, which was initially represented numerically, was transformed into ordinal categories.

### Feature screening

Features were screened using:

- Coefficient of variation
- Dominant category percentage
- Number of distinct categories

This was used to remove features considered to provide insufficient information.

### Outlier detection

Outliers were identified using **Isolation Forest** with a contamination level of `0.02`.

### Missing-value analysis

Missing rows and columns were analyzed according to predefined thresholds.

Remaining numerical missing values were handled using **KNN Imputer**.

---

# 🔄 Data Transformation

Different transformations were applied according to the characteristics of the features.

### Discretization

Selected zero-inflated continuous variables were discretized using:

**`KBinsDiscretizer`**

with:

- `n_bins = 4`
- `strategy = 'quantile'`

### Power Transformation

Selected skewed continuous variables were transformed using:

- **Box-Cox** when appropriate
- **Yeo-Johnson** when negative or zero values required it

These transformations were used to reduce skewness and create more suitable feature distributions for modeling.

---

# 🎯 Feature Selection

Several supervised feature-selection techniques were explored.

### Filter Methods

The project investigated statistical and information-based approaches including:

- `f_regression`
- `mutual_info_regression`
- `f_classif`
- `mutual_info_classif`

### Wrapper Methods

Wrapper-based feature selection was also investigated using:

**RFECV — Recursive Feature Elimination with Cross-Validation**

with a Decision Tree Regressor as the estimator.

---

# 🧩 Feature Extraction

Dimensionality reduction and feature extraction techniques were also explored:

- Principal Component Analysis (**PCA**)
- Kernel PCA
- Linear Discriminant Analysis (**LDA**)

These methods were investigated as alternative approaches for reducing the dimensionality of the prepared dataset.

---

# ⚙️ Machine Learning Pipelines

Three different pipelines were created to compare alternative preprocessing and feature-selection strategies.

## Pipeline 1

Pipeline 1 uses feature-selection methods directly within the preprocessing stages.

### Numerical features

- Feature selection
- Min-Max scaling

### Nominal features

- Ordinal encoding
- Feature selection
- One-hot encoding

### Ordinal features

- Feature selection
- Min-Max scaling

### Final model

- Decision Tree Regressor

---

## Pipeline 2

Pipeline 2 introduces Kernel PCA for numerical features and then applies wrapper-based feature selection.

### Numerical features

- Standard scaling
- Kernel PCA

### Nominal features

- One-hot encoding
- Standard scaling

### Ordinal features

- Standard scaling

### Additional step

- Wrapper-based feature selection

### Final model

- Decision Tree Regressor

---

## Pipeline 3

Pipeline 3 uses standard preprocessing followed by wrapper-based feature selection.

### Numerical features

- Standard scaling

### Nominal features

- One-hot encoding
- Standard scaling

### Ordinal features

- Standard scaling

### Additional step

- Wrapper-based feature selection

### Final model

- Decision Tree Regressor

Pipeline 3 provided the better overall result in the experiments and was therefore selected as the preferred feature-processing approach.

---

# 🤖 Model Selection

After comparing the pipelines, several regression models were evaluated using the transformed features.

The final model selected for this project was a **Stacking Regressor**.

The ensemble combines:

- Linear Regression
- Linear SVR
- MLP Regressor
- K-Nearest Neighbors Regressor

The final estimator of the stacking model is:

**Linear Regression**

The Stacking Regressor uses:

- `cv = 5`
- `n_jobs = -1`
- `passthrough = False`

---

# 📊 Target Transformation

Because house prices are highly skewed, the target variable was log-transformed before training:

```python
y_log = np.log(y)

📈 Model Performance

The selected Stacking Regressor achieved the following results on the validation test set:

| Metric      | Training Set |    Test Set |
| ----------- | -----------: | ----------: |
| R²          |       0.9586 |  **0.9081** |
| RMSE        |       0.0796 |  **0.1191** |
| MAPE        |      0.4723% | **0.7498%** |
| Correlation |       0.9791 |  **0.9592** |

🔗 Links
Kaggle Notebook

https://www.kaggle.com/code/barmanjabbarnia/house-price-prediction

Kaggle Competition

https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

👤 Author

Barman Jabbarnia

Data Scientist