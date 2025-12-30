
# Solar PV Power Output Prediction in Egypt (Aswan Weather Data)

## 0. Problem Framing

Egypt has one of the highest solar radiation levels worldwide, and Aswan in particular is a prime location for photovoltaic (PV) installations. The goal of this work is to **predict the power output of solar PV panels** from recent **meteorological features** (temperature, dew point / humidity, wind speed, pressure and calendar information). This supports **capacity planning, grid stability, and demand-side management**.

Because the target `Solar(PV)` is continuous but the evaluation in this assignment requires classification metrics (confusion matrix, accuracy, ROC, etc.), we formulate the problem as a **3-class classification task**:

* **Low PV output** – bottom 33% of daily values  
* **Medium PV output** – middle 33%  
* **High PV output** – top 33%  

The output class is denoted as `Solar_Class` and derived using quantile-based binning.

---

## 1. State of the Art (Short Summary)

Recent work on PV power prediction shows a strong trend towards **non-linear machine learning and deep learning models** that use meteorological and system features:

* **LSTM and deep learning models** on Egyptian PV datasets (Aswan & Cairo) report highly accurate short-term forecasts when using irradiance, temperature and other inputs.  
* **Ensemble tree models** (Random Forest, XGBoost, LightGBM) often outperform single models for short-term PV forecasting in multiple climates.  
* **Hybrid and explainable ML** combines tree ensembles with SHAP/LIME to interpret drivers of PV output.  
* **Region-specific studies in Egypt** confirm the strong effect of ambient temperature, solar irradiance, wind speed and humidity on PV efficiency, and emphasise the need to account for climate-change-driven shifts in weather patterns.

These results suggest that, although we restrict ourselves here to classical supervised algorithms (Naive Bayes, K-NN, Decision Trees, LDA, PCA-based models), tree-based ensembles and deep learning are natural next steps for this dataset.

---

## 2. Data Description

The CSV file `AswanData_weatherdata.csv` contains **398 daily observations** with the following fields:

* `Date` – calendar date of the observation.  
* `AvgTemperture` – average daily ambient temperature (°F).  
* `AverageDew(point via humidity)` – average daily dew point (°F).  
* `Humidity` – average relative humidity (%).  
* `Wind` – average wind speed.  
* `Pressure` – average atmospheric pressure.  
* `Solar(PV)` – measured daily PV power output (continuous target).  

Derived features:

* `Month` – month extracted from `Date`.  
* `DayOfYear` – day of year extracted from `Date`.  
* `Solar_Class` – categorical target with three classes (Low / Medium / High), produced by quantile-based binning of `Solar(PV)`.

No missing values were detected in the dataset.

---

## 3. Pre-processing & Exploratory Data Analysis

### 3.1 Basic statistics

For all numeric variables (including `Solar(PV)`), we computed:

* Min, Max, Mean, Variance, Standard Deviation  
* Skewness and Kurtosis

In summary:

* `AvgTemperture` is moderately left-skewed (warmer days more frequent), with high variance, reflecting seasonal and daily variation.  
* `Humidity` shows right skewness, indicating more dry days with occasional humid spikes.  
* `Solar(PV)` has mean ≈ 24.38 with values between ≈ 8.6 and 40.0, and moderate right skewness (many medium-output days, fewer very low days).  

### 3.2 Covariance & Correlation

We computed the covariance and Pearson correlation matrices for all numeric features and visualised a correlation heat map. Key relationships:

* `Solar(PV)` shows positive correlation with `AvgTemperture` and negative correlation with `Humidity`, consistent with PV panels performing better on hot, dry, clear days.  
* `Pressure` and `Wind` have weaker but non-negligible correlations with `Solar(PV)`.  
* `AvgTemperture` and `AverageDew(point via humidity)` are moderately correlated, reflecting shared dependence on air mass and season.

### 3.3 Visualisation

We plotted:

* Histograms for each feature to check distribution shape and outliers.  
* Time series of `Solar(PV)` over the year to identify seasonal patterns.  
* Scatter plots of each feature versus `Solar(PV)` to reveal trend directions and non-linearities.

The scatter plots show generally increasing PV output with temperature and decreasing output with humidity, with noticeable non-linearity and heteroscedasticity (variance changing with the level of the predictor).

---

## 4. Statistical Tests

To quantify relationships:

1. **Chi-square test** between `Solar_Class` and `Month`  
   * Highly significant (p << 0.001) → PV output class depends strongly on the month, confirming seasonality.

2. **One-way ANOVA** of `Solar(PV)` across months  
   * Again p << 0.001, indicating that mean PV output differs across months.

3. **Two-sample t-test** of `Solar(PV)` between hot months (Apr–Sep) and cooler months (Oct–Mar)  
   * p < 0.01 → statistically significant difference in PV output between hotter and cooler seasons.

These tests support the inclusion of calendar features (Month, DayOfYear) in the predictive models.

---

## 5. Feature Reduction & Selection

Two classical dimensionality-reduction techniques were explored:

1. **Linear Discriminant Analysis (LDA)** – used as a classifier and implicitly as a supervised dimensionality-reduction method maximising class separability.  
2. **Principal Component Analysis (PCA)** – unsupervised reduction to 3 components, followed by LDA classifier on the PCA scores (PCA+LDA pipeline).

For this dataset, PCA+LDA did **not** outperform the best models based on original features, which is consistent with the modest number of features and the non-linear nature of the problem.

---

## 6. Model Implementations

We formulate a 3-class classification problem for `Solar_Class`. Features used:

* `AvgTemperture`, `AverageDew(point via humidity)`, `Humidity`, `Wind`, `Pressure`, `Month`, `DayOfYear`.

### 6.1 Data split & normalisation

* 80% training, 20% testing, stratified by `Solar_Class`.  
* A `ColumnTransformer` + `StandardScaler` is applied to all numeric features.  
* The same pre-processing is used inside all model pipelines to avoid data leakage.

### 6.2 Models

For each model we compute: confusion matrix, accuracy, error rate, precision, recall, F1-score, ROC-AUC (macro, where applicable), 5-fold cross-validation accuracy, and train/test accuracy (for overfitting diagnosis).

Implemented models:

1. **Naive Bayes (Gaussian)**  
2. **K-Nearest Neighbours (K-NN)** with distances: Euclidean, Manhattan, Minkowski (p=3).  
3. **Decision Tree (entropy)** with a small regularisation (`min_samples_leaf=5`).  
4. **Linear Discriminant Analysis (LDA)** classifier.  
5. **PCA + LDA** (3 principal components, then LDA).  

---

## 7. Quantitative Results

### 7.1 Metric summary

Below is a summary of the main performance metrics for all models (values based on the current run of the notebook):

| Model                |   Train_Acc |   Test_Acc |   CV_Mean_Acc |   F1_macro |   ROC_AUC_macro |
|:---------------------|------------:|-----------:|--------------:|-----------:|----------------:|
| DecisionTree_entropy |       0.912 |      0.762 |         0.789 |      0.751 |           0.884 |
| KNN_euclidean        |       0.767 |      0.700 |         0.663 |      0.685 |           0.836 |
| KNN_manhattan        |       0.811 |      0.675 |         0.718 |      0.666 |           0.852 |
| KNN_minkowski_p3     |       0.745 |      0.613 |         0.646 |      0.597 |           0.805 |
| Naive Bayes          |       0.497 |      0.375 |         0.460 |      0.348 |           0.572 |
| LDA                  |       0.503 |      0.375 |         0.442 |      0.376 |           0.583 |
| PCA+LDA              |       0.453 |      0.362 |         0.427 |      0.352 |           0.577 |

Notes:

* `Train_Acc` vs `Test_Acc` allows diagnosing overfitting / underfitting.  
* `CV_Mean_Acc` is the mean 5-fold cross-validated accuracy on the full dataset.  
* `ROC_AUC_macro` is the macro-averaged one-vs-rest ROC-AUC (multi-class).

### 7.2 Confusion matrices & interpretation

The notebook plots a confusion matrix for each model. Qualitative observations:

* **DecisionTree_entropy** and **KNN_euclidean / KNN_manhattan** concentrate most mass on the diagonal, with some confusion between `Medium` and `High`.  
* **Naive Bayes, LDA, and PCA+LDA** show extensive off-diagonal entries, misclassifying many `Low` days as `High` or `Medium`, indicating model bias and misspecified assumptions (e.g., Gaussian independence).

### 7.3 Overfitting / underfitting

From the table:

* **DecisionTree_entropy**  
  * Train accuracy ≈ 0.91, Test accuracy ≈ 0.76, CV mean ≈ 0.79.  
  * Train–test gap > 0.1 → mild overfitting but still good generalisation.  
* **KNN models**  
  * Train accuracies ≈ 0.75–0.81, Test accuracies ≈ 0.61–0.70.  
  * Also show some overfitting, but less extreme than a fully unpruned tree.  
* **Naive Bayes, LDA, PCA+LDA**  
  * Both train and test accuracies are low (≈ 0.36–0.50), with small gaps → underfitting / high bias, unable to capture the non-linear structure of the data.

In other words, **DecisionTree_entropy** is the best among the required algorithms, with acceptable overfitting. K-NN (especially Manhattan distance) is a strong runner-up. Simpler linear models underfit.

FROC (Free-response ROC) is mainly used for detection tasks (e.g., object detection in medical images) and is not directly applicable to this multi-class day-level classification; therefore it is not computed.

---

## 8. Comparison with Related Work

Most recent PV power prediction studies use richer feature sets (including direct solar irradiance, cloud cover, panel characteristics) and more expressive models (ensembles, deep learning). Typical performances:

* ANN / LSTM models on Egyptian PV datasets (Aswan & Cairo) report R² above 0.98 and very low RMSE for short-term regression.  
* Gradient Boosting, XGBoost, LightGBM often outperform individual trees and K-NN in RMSE/MAE, especially when tuned carefully and supplied with irradiance and cloud features.  
* Hybrid ML + physical models and Earth-observation-driven models further reduce error but require richer data sources.

Our assignment, restricted to classical models and small daily-level weather features, achieves test accuracy around **0.76** for 3-class classification using a Decision Tree. This is reasonable but below what is possible with more advanced methods and more detailed input data.

---

## 9. Conclusions & Future Work

1. The chosen quantile-based binning of `Solar(PV)` into three classes makes it possible to use classification-oriented metrics (confusion matrix, F1, ROC), at the cost of discarding exact power values.  
2. Temperature, humidity, pressure and calendar features significantly influence PV output, confirmed by both correlation analysis and formal statistical tests (Chi-square, ANOVA, t-test).  
3. Among the required algorithms, a Decision Tree with entropy criterion achieves the best balance of accuracy and interpretability, with some overfitting but acceptable cross-validated performance.  
4. Simpler linear/probabilistic models (Naive Bayes, LDA) underfit and are not recommended as final models for this task.  
5. For production-grade forecasting, future work should consider:
   * Treating the problem as regression on `Solar(PV)` (kWh) rather than classification.  
   * Incorporating solar irradiance, cloud cover, and panel-level measurements.  
   * Trying tree ensembles (Random Forest, XGBoost, LightGBM) and recurrent neural networks (LSTM/GRU).  
   * Adding explainability (SHAP) to quantify the contribution of each meteorological feature.

---
---

## References (Examples)

* Abdel-Nasser, M., & Mahmoud, K. (2017). Accurate photovoltaic power forecasting models using deep LSTM.  
* Konstantinou, M. et al. (2021). **Solar Photovoltaic Forecasting of Power Output Using Machine Learning**. *Atmosphere*, 12(1), 124.  
* Essam, Y. et al. (2022). Investigating photovoltaic solar power output forecasting using machine learning.  
* Dhingra, S. (2023). Solar PV Power Forecasting Using Machine Learning (Master’s thesis).  
* Aouidad, H. I. et al. (2024). Machine learning-based short-term solar power forecasting.
---

## 10. Additional Methods Added (SVD, Linear/Logistic Regression, Neural Networks, Extra Statistics & Learning Curves)

This section documents the **newly added work** appended to the original notebook and report (without changing earlier parts).  
The additions cover the remaining items requested, including **SVD**, **Linear Regression**, **Logistic Regression (multinomial + ordinal)**, **Neural Networks (feed-forward + feedback)**, **additional statistical tests**, **confusion-matrix interpretation**, **overfitting / underfitting curves**, and **additional charts**.

---

### 10.1 Singular Value Decomposition (SVD) for Feature Reduction / Selection

We introduced **TruncatedSVD** as an SVD-based dimensionality-reduction approach on the **scaled feature matrix**.  
A pipeline is built as:

`StandardScaler  →  TruncatedSVD (3 components)  →  Multinomial Logistic Regression`

**Why SVD here?**
- It compresses the feature space into a small number of orthogonal components.
- It can reduce noise and multicollinearity, and may improve generalisation in linear models.

**How it is evaluated**
- Confusion matrix + full classification report (precision/recall/F1).
- Learning curve (train vs cross-validation accuracy) to detect **overfitting** or **underfitting**.
- ROC curves using one-vs-rest (OvR) probabilities.

---

### 10.2 Linear Regression (Regression Formulation)

In addition to classification, we added a **regression formulation** to predict the continuous target:

- Target: `Solar(PV)` (continuous)
- Model: **Linear Regression**
- Metrics: **RMSE**, **MAE**, **R²**
- Charts:
  - **Residual plot** (Actual − Predicted vs Predicted) to detect bias / heteroscedasticity.
  - **Coefficient bar chart** to interpret the direction and strength of each feature (after scaling).

This gives an interpretable baseline and matches common PV-forecasting practice (regression on power output).

---

### 10.3 Logistic Regression (Multinomial + Ordinal)

We added two logistic regression variants for `Solar_Class`:

#### A) Multinomial Logistic Regression
- Treats the 3 classes as **unordered** (standard multi-class setup).
- Produces probability estimates → enables **ROC curves** (OvR).

#### B) Ordinal Logistic Regression (Ordered Logit)
Because `Low < Medium < High` is naturally ordered, we also implemented **Ordered Logit** (ordinal logistic regression).  
This method models thresholds between ordered categories and can be more appropriate than multinomial logistic regression when the class order matters.

For both models we provide:
- Confusion matrix + interpretation
- Classification report
- Learning curve for diagnosing bias/variance behaviour (multinomial model)

---

### 10.4 Additional Statistical Methods (Z-test + Extra ANOVA Example)

The original work already included **Chi-square**, **t-test**, and **ANOVA**.  
We added additional statistical examples requested:

- **Z-test** for mean difference of `Solar(PV)` between **hot months** (Apr–Sep) and **cool months** (Oct–Mar).  
  This acts as a large-sample approximation test for difference in means.

- **One-way ANOVA** comparing `Solar(PV)` mean across the **Solar_Class** groups (Low/Medium/High).  
  This validates that the binned classes correspond to statistically different mean power levels.

---

### 10.5 Neural Networks

We added two neural-network implementations:

#### A) Feed-Forward Neural Network (MLPClassifier)
A classic **Multi-Layer Perceptron** classifier trained on the same scaled tabular features:
- Confusion matrix + interpretation
- Classification report
- Learning curve (train vs cross-validation accuracy)

#### B) Feedback Neural Network (RNN)
To satisfy the “feedback” requirement, we implemented a simple **Recurrent Neural Network (RNN)** in **PyTorch**:
- Data is sorted by date and represented as a daily sequence.
- We build sliding windows of the last **7 days** to predict the next day’s `Solar_Class`.
- We plot **train vs test accuracy over epochs** to highlight overfitting / underfitting dynamics for the RNN.
- Confusion matrix + interpretation on the time-based test split.

---

### 10.6 Confusion Matrix Interpretation + Overfitting / Underfitting Curves

For each newly added classification model we provide:
- A confusion matrix plot.
- A short automatic interpretation including:
  - overall accuracy,
  - weakest class recall,
  - most frequent misclassification direction.

For overfitting / underfitting:
- **Learning curves** (training vs cross-validation accuracy) are plotted for:
  - SVD + Logistic Regression
  - Multinomial Logistic Regression
  - Feed-Forward MLPClassifier
- **Epoch accuracy curves** (train vs test) are plotted for the RNN.

Typical interpretation guidelines used:
- **Overfitting**: training accuracy high, validation/test accuracy noticeably lower, widening gap.
- **Underfitting**: both training and validation/test accuracies are low and close together.
- **Good fit**: both are reasonably high and close with a small stable gap.

---

### 10.7 Extra Charts for Result Interpretation

New charts appended include:
- Confusion matrices for each added classification model.
- Learning curves (overfitting/underfitting diagnosis).
- Multi-class ROC curves (one-vs-rest) where probability outputs are available.
- Regression residual plot for linear regression.
- Coefficient bar chart for linear regression interpretability.

---

### 10.8 Updated Results Summary

The notebook updates the existing `results` dictionary and prints an expanded summary table including:
- SVD + Logistic Regression
- Multinomial Logistic Regression
- Ordinal Logistic Regression
- Feed-Forward Neural Network (MLPClassifier)
- Feedback Neural Network (RNN, time-based split)
- Linear Regression metrics are reported separately (RMSE/MAE/R²) because it is a regression task.
