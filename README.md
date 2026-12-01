# California Housing Price Prediction

An end-to-end Machine Learning regression project based on the California Housing dataset, following the practical workflow presented in **Chapter 2 of [Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow](https://github.com/ageron/handson-ml3)** by Aurélien Géron.

The project aims to predict median house values across California districts using demographic, geographic, and housing-related features. It covers the complete machine learning workflow, from data exploration and preprocessing to model training, hyperparameter tuning, and final evaluation.

## Project Overview

This project demonstrates how to build a complete regression workflow using Python and Scikit-learn.

**Main objectives:**
- Explore and understand the dataset through statistical analysis and visualization.
- Prepare data using appropriate preprocessing techniques.
- Engineer meaningful features to improve model performance.
- Build reusable preprocessing pipelines.
- Train and compare multiple regression models.
- Fine-tune the Random Forest model using hyperparameter search.
- Evaluate the final model on unseen test data.

## Dataset

The project uses the **California Housing dataset**, containing information collected from the 1990 California census.

| Property | Description |
|---|---|
| Number of instances | 20,640 |
| Number of features | 9 input features |
| Target variable | `median_house_value` |
| Data type | Numerical and categorical |
| Missing values | Present in `total_bedrooms` |

The dataset includes features such as:
- `longitude` and `latitude`
- `housing_median_age`
- `total_rooms` and `total_bedrooms`
- `population` and `households`
- `median_income`
- `ocean_proximity`

**Dataset source:** [Aurélien Géron's Housing Dataset](https://github.com/ageron/data/raw/main/housing.tgz)

The dataset is downloaded automatically when the notebook is executed. It is excluded from this repository through `.gitignore`.

## Project Workflow

### 1. Data Loading and Exploration

- Download and load the dataset using Pandas.
- Inspect dataset structure, data types, and missing values.
- Generate descriptive statistics.
- Explore categorical feature distributions.

### 2. Exploratory Data Analysis (EDA)

- Visualize numerical feature distributions using histograms.
- Explore geographical data using scatter plots.
- Analyze relationships between features.
- Investigate correlations with the target variable.

### 3. Data Splitting

- Create income categories using `pd.cut()`.
- Apply stratified sampling to preserve income-category distributions.
- Separate training and test datasets.

### 4. Feature Engineering

Create additional features to capture meaningful relationships between existing variables:

- Rooms per household.
- Bedrooms ratio.
- Population per household.
- Log-transformed numerical features.
- Geographical cluster similarity features using K-Means.

### 5. Data Preprocessing

Apply different preprocessing techniques based on feature types:

**Numerical features**
- Missing-value imputation using `SimpleImputer`.
- Feature scaling using `StandardScaler`.
- Log transformations using `FunctionTransformer`.

**Categorical features**
- One-hot encoding using `OneHotEncoder`.

**Geographical features**
- K-Means clustering.
- Gaussian RBF similarity using `rbf_kernel`.

### 6. Pipelines and Custom Transformers

Build reusable preprocessing workflows using:

- `Pipeline`
- `ColumnTransformer`
- `FunctionTransformer`
- Custom `ClusterSimilarity` transformer

These pipelines help organize preprocessing steps and apply consistent transformations during model training and prediction.

### 7. Model Training and Evaluation

Train and evaluate the following regression models:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Use Root Mean Squared Error (RMSE) and 10-fold cross-validation to compare model performance.

### 8. Hyperparameter Tuning

Improve the Random Forest model using:

- `GridSearchCV`
- `RandomizedSearchCV`

Evaluate different combinations of geographical cluster counts and Random Forest parameters.

### 9. Feature Importance

Analyze the trained Random Forest model to identify the most influential features.

The most important feature in the saved notebook results is `log__median_income`, followed by geographical and engineered housing features.

### 10. Final Model Evaluation

Evaluate the selected model on the held-out test set.

Use:
- Test RMSE.
- Bootstrap confidence interval at a 95% confidence level.

## Model Results

### Cross-Validation Results

The following table shows the saved 10-fold cross-validation results:

| Model | Mean RMSE |
|---|---:|
| Linear Regression | 68,972.89 |
| Decision Tree Regressor | 67,013.36 |
| Random Forest Regressor | **47,124.60** |

The Random Forest model achieved the lowest average RMSE among the compared models.

### Final Test Evaluation

| Metric | Result |
|---|---:|
| Test RMSE | **$41,422.17** |
| 95% Bootstrap Confidence Interval | $39,487.54 – $43,654.05 |

The confidence interval provides an estimate of the uncertainty around the model's test RMSE.

## Technologies and Libraries

- **Python 3.12**
- **NumPy 2.2.0**
- **Pandas 2.2.3**
- **Scikit-learn 1.9.0**
- **SciPy 1.18.0**
- **Matplotlib 3.9.3**
- **Jupyter Notebook**

## Project Structure

```text
california-housing-ml-project/
│
├── california_housing.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

The dataset is downloaded automatically into the local `datasets/` directory when running the notebook for the first time.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/ahmedabdrabo1/california-housing-ml-project.git

cd california-housing-ml-project
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `california_housing.ipynb` and run the cells sequentially from top to bottom.

**Note:** An internet connection is required on the first run to download the dataset automatically.

## Key Learnings

Throughout this project, I practiced and strengthened my understanding of:

- Exploratory Data Analysis and data visualization.
- Stratified sampling and data leakage prevention.
- Feature engineering and feature transformations.
- Numerical and categorical preprocessing.
- Scikit-learn pipelines and custom transformers.
- Regression models and cross-validation.
- Hyperparameter optimization.
- Feature importance and model evaluation.
- Bootstrap confidence intervals.

## References

- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*.
- [Official Book Repository](https://github.com/ageron/handson-ml3)
- [California Housing Dataset](https://github.com/ageron/data/raw/main/housing.tgz)

---

**Author:** [Ahmed Abdrabo](https://github.com/ahmedabdrabo1)

**GitHub Repository:** [california-housing-ml-project](https://github.com/ahmedabdrabo1/california-housing-ml-project)