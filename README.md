# Predicting 30-Day Hospital Readmission with Machine Learning

This project uses patient and hospital-stay data to predict whether a patient will be readmitted within 30 days. It compares three machine learning models in Python and explains which variables drive the predictions.

## Dataset

**[Hospital Patient Readmission Dataset (Kaggle)](https://www.kaggle.com/datasets/mohamedasak/hospital-patient-readmission-dataset)**

- 8,000 patient records and 17 columns
- Demographics, diagnosis, length of stay, medications, insurance and discharge information
- Target: `label` (1 = readmitted within 30 days, 0 = not readmitted)
- 77.3% of the patients were readmitted

## Methods

1. **Exploratory analysis:** summary statistics, plots, PCA and K-means clustering
2. **Data preparation:** removal of a data leakage variable, feature engineering and encoding
3. **Models:** Logistic Regression, Random Forest and XGBoost, with class weights
4. **Evaluation:** 80/20 stratified split, with six metrics on the test set
5. **Interpretation:** SHAP values

## Results

| Model | AUC | Balanced accuracy | Accuracy | Sensitivity | Specificity | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.813 | 0.734 | 0.718 | 0.704 | 0.763 | 0.794 |
| Random Forest | 0.818 | 0.749 | 0.754 | 0.757 | 0.741 | 0.826 |
| XGBoost | 0.821 | 0.745 | 0.729 | 0.715 | 0.774 | 0.803 |

- The three models performed similarly. **Logistic Regression is the preferred model** because it is easier to interpret and its AUC is only 0.008 below XGBoost.
- **Age, previous readmissions and length of stay** were the most influential variables in the XGBoost model.
- AUC and balanced accuracy are the main metrics. Because most patients were readmitted, predicting readmission for everyone would give an F1 of 0.87 but a specificity of 0.

## Requirements

| Software | Version |
|---|---|
| Python | 3.12.3 |
| pandas | 2.3.2 |
| numpy | 1.26.4 |
| matplotlib | 3.9.2 |
| scikit-learn | 1.7.2 |
| statsmodels | 0.14.5 |
| xgboost | 3.5.0 |

## How to Run

1. Download or clone this repository.
2. Install the libraries:

   ```bash
   pip install pandas==2.3.2 numpy==1.26.4 matplotlib==3.9.2 scikit-learn==1.7.2 statsmodels==0.14.5 xgboost==3.5.0 jupyter
   ```




## Author

**Magali Eisik** · [LinkedIn](https://www.linkedin.com/in/magali-eisik/) · [GitHub](https://github.com/Magal88)
