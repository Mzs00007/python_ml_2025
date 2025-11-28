# Forest Fires Classification Project - Poster Content

**Student Number:** 3359098

## 1. Project Methodology
I followed the CRISP-DM methodology for this data mining project:
1.  **Business Understanding:** The goal is to predict if a forest fire will exceed 4% burned area (True/False) to aid in resource management.
2.  **Data Understanding:** Explored the dataset to understand variables, distributions, and identify data quality issues.
3.  **Data Preparation:** Cleaned the data by removing duplicates and outliers. Encoded categorical variables (`month`, `day`) and scaled numerical features. Split data into Training (80%) and Test (20%) sets.
4.  **Modelling:** Trained three models (Logistic Regression, Random Forest, SVM) using 5-fold Cross-Validation to tune hyperparameters.
5.  **Evaluation:** Selected the best model based on accuracy and evaluated it on the held-out Test set.
6.  **Deployment:** (Simulated by this report).

## 2. Data Understanding
The dataset contains 517 records. The target variable is `area` (categorical: T/F).

| Variable | Type | Role | Description | Usage in Model | Consequence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **X, Y** | Numeric (Discrete) | Feature | Spatial coordinates | Used | Captures spatial patterns of fires. |
| **month, day** | Categorical | Feature | Time of occurrence | Used (One-Hot Encoded) | Seasonality is critical for fire risk. |
| **FFMC, DMC, DC, ISI** | Numeric (Continuous) | Feature | FWI system indices | Used (Scaled) | Direct indicators of fuel moisture and spread potential. |
| **temp, RH, wind, rain** | Numeric (Continuous) | Feature | Meteorological data | Used (Scaled) | Weather conditions directly affect fire behavior. |
| **area** | Categorical (Binary) | Target | Burned area > 4% | Target | The variable we want to predict. |

**Consequence:** Treating `month` and `day` as categorical requires One-Hot Encoding, which increases the dimensionality of the dataset but avoids imposing an artificial order (e.g., Monday < Tuesday) that doesn't exist for fire risk magnitude.

## 3. Data Preparation
**Error Detection:**
I used a histogram of the `FFMC` (Fine Fuel Moisture Code) variable to detect potential errors.
*   **Observation:** The histogram showed a single extreme outlier with an FFMC value of `18.7` (far below the typical range of 80-90+ for fires).
*   **Action:** Upon inspection, this record also had `ISI=0` but `area=True`, which is physically inconsistent for a spreading fire. I removed this record as an error.
*   **Cleaning:** I also detected and removed **13 duplicate rows** to prevent data leakage and bias.

*(Insert Image: `histogram_FFMC_error.png` here)*

## 4. Modelling
I trained three models using Grid Search Cross-Validation (CV) to find the best hyperparameters.

| Model | Hyperparameters Tuned | Best Values | Validation Accuracy (CV) | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | `C` (Regularization), `solver` | `C=10`, `solver='lbfgs'` | 66.67% | Baseline linear model. Simple and interpretable. |
| **Random Forest** | `n_estimators`, `max_depth`, `min_samples_split` | `n_estimators=50`, `max_depth=10`, `min_samples_split=2` | **86.33%** | Ensemble method robust to overfitting and handles non-linearities well. |
| **SVM** | `C`, `kernel`, `gamma` | `C=10`, `kernel='rbf'`, `gamma='scale'` | 74.64% | Powerful for high-dimensional spaces (after one-hot encoding). |

**Selection:** Random Forest achieved the highest Cross-Validation accuracy (86.33%) and was selected as the final model.

## 5. Results and Errors
**Final Model:** Random Forest
**Test Set Accuracy:** **89.11%**

**Confusion Matrix:**
*(Insert Image: `confusion_matrix.png` here)*

| | Predicted False | Predicted True |
| :--- | :---: | :---: |
| **Actual False** | **37** (TN) | 7 (FP) |
| **Actual True** | 4 (FN) | **53** (TP) |

**Interpretation:**
The model is very effective. It correctly identified 53 out of 57 large fires (True) and 37 out of 44 small fires (False).
*   **Precision (True):** 88% - When it predicts a large fire, it is usually correct.
*   **Recall (True):** 93% - It catches 93% of the actual large fires.
*   **Usefulness:** The high recall for the "True" class is crucial for fire management, as missing a large fire (False Negative) is more costly than a false alarm.

## 6. Insights
**Feature Importance:**
*(Insert Image: `feature_importance.png` here)*

*   **Key Drivers:** The Random Forest model reveals that **Meteorological variables** (Temp, RH, Wind) and **FWI indices** (DMC, DC) are the most important predictors.
*   **Spatial/Temporal:** `X` and `Y` coordinates also play a role, suggesting some locations are more prone to large fires. `month` and `day` are less significant than the direct weather conditions.
*   **Bias/Fairness:** The model relies heavily on physical measurements (weather/fuel), which is objective. However, if the historical data has geographical bias (e.g., more sensors in certain areas), the model might be biased towards those regions.

## 7. References
1.  Cortez, P., & Morais, A. (2007). A Data Mining Approach to Predict Forest Fires using Meteorological Data. *In Proceedings of the 13th EPIA 2007 - Portuguese Conference on Artificial Intelligence*, December, Guimarães, Portugal.
2.  Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
