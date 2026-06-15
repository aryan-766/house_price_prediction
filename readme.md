# 🏠 House Price Prediction Pipeline

An end-to-end Machine Learning project built with Python, Scikit-Learn, XGBoost, and Streamlit.

## Features

* Exploratory Data Analysis (EDA)
* Feature Engineering
* Missing Value Handling
* Outlier Treatment
* Feature Scaling
* One-Hot Encoding
* Multiple ML Models

  * Ridge Regression
  * Gradient Boosting
  * Random Forest
  * XGBoost
  * Stacking Regressor
  * Voting Regressor
* Cross Validation
* Model Evaluation
* Interactive Streamlit Dashboard
* Live House Price Prediction

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* Optuna
* Matplotlib
* Seaborn
* Streamlit
* Joblib

## Project Structure

```text
house_price_prediction/
│
├── app.py
├── requirements.txt
│
└── src/
    ├── data_loader.py
    ├── feature_engineer.py
    ├── preprocessor.py
    ├── trainer.py
    ├── evaluator.py
    └── tuner.py
```

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd house_price_prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install XGBoost:

```bash
pip install xgboost
```

Run the application:

```bash
streamlit run app.py
```

## Workflow

1. Load Dataset
2. Perform EDA
3. Engineer Features
4. Preprocess Data
5. Train Models
6. Compare Performance
7. Generate Predictions

## Future Improvements

* Model Deployment
* Docker Support
* CI/CD Pipeline
* Cloud Deployment
* Advanced Hyperparameter Optimization

## Author

Aryan Jain
AI/ML Engineer
