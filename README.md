# House Price Prediction — Advanced Regression Techniques

A complete end-to-end machine learning project for the **[Kaggle House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)** competition.

The project focuses on understanding the structure of the housing data, handling feature-specific missingness, engineering meaningful property-level features, comparing different model families, tuning promising models, and combining complementary models through out-of-fold ensemble learning.

### Final Results

* **Final Ensemble:** 55% Lasso + 45% tuned XGBoost
* **5-Fold CV RMSE:** `0.108536`
* **Kaggle RMSLE:** `0.12774`
* **Kaggle Rank:** `1,383 / 3,693`
* **Approx. Percentile:** Top 37.5%

**Competition:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

---

## 1. Problem

The Ames housing dataset contains 1,460 training observations and 80 original predictors describing residential properties.

The prediction target, `SalePrice`, presents several challenges:

* Strong right-skew
* Numerical and categorical variables with different structures
* Extensive missing values
* Missing values that can represent feature absence rather than unknown information
* Correlated predictors
* Nonlinear relationships and interactions between property characteristics

The competition evaluates predictions using RMSLE, so the target was modeled as:

```python
y = np.log1p(SalePrice)
```

RMSE calculated on this log-transformed target is equivalent to RMSLE for the competition's target transformation.

---

## 2. Exploratory Data Analysis

EDA was used to understand the target distribution, numerical features, correlations, missing-value patterns, and relationships between housing characteristics before modeling.

### Target Distribution

`SalePrice` was strongly right-skewed, with a skewness of approximately **1.883**.

![Target Distribution](images/target_distribution.png)

The logarithmic transformation compressed the long upper tail and produced a more suitable target distribution for regression.

### Log-Transformed Target

![Log Target Distribution](images/log_target_distribution.png)

### Numerical Feature Distributions

The numerical variables showed substantial differences in scale and distribution, supporting the need for appropriate preprocessing before fitting the models.

![Numerical Feature Distributions](images/numerical_feature_distribution.png)

### Correlation Analysis

The correlation structure was examined to identify strongly related predictors and understand relationships between major housing characteristics.

![Correlation Heatmap](images/correlation_heatmap.png)

These findings informed the subsequent preprocessing, feature engineering, and model selection stages.

---

## 3. Missing-Value Strategy

Missing values were handled according to the **meaning of each feature**, rather than applying a single imputation rule to every column.

For housing-related categorical variables, missingness can represent the **absence of the corresponding feature**.

Examples include:

* Missing garage-related values → no garage
* Missing basement-related values → no basement
* Missing fireplace-related values → no fireplace
* Similar feature-specific cases → the corresponding feature is absent

Where missingness represented feature absence, categorical values were explicitly filled with `"None"` to preserve that information.

> **Missing information ≠ absence of the feature**

### Numerical Imputation

Numerical variables were handled using median-based imputation where appropriate.

Two strategies were used:

* **Global median:** used when the overall feature distribution provided an appropriate estimate.
* **Neighborhood median:** used for `LotFrontage`, where property location provides useful context for estimating missing frontage values.

Using the neighborhood median for `LotFrontage` preserved local variation that would be lost with a single dataset-wide value.

---

## 4. Feature Representation & Encoding

Categorical variables were separated into **ordinal** and **nominal** features based on their underlying meaning.

### Ordinal Features

Ordinal variables contain a natural ordering, such as quality and condition ratings.

These were encoded while **preserving their order**.

### Nominal Features

Nominal variables have no inherent ranking, such as neighborhood, property type, and sale-related categories.

These were encoded using **one-hot encoding**, avoiding artificial numerical relationships between categories.

| Feature Type    | Treatment                                      |
| --------------- | ---------------------------------------------- |
| Numerical       | Numerical preprocessing                        |
| Ordinal         | Order-preserving encoding                      |
| Nominal         | One-hot encoding                               |
| Feature absence | `"None"` where missingness represented absence |

The `Id` column was removed because it identifies observations rather than representing a meaningful property characteristic.

After feature engineering and preprocessing, the feature matrix contained **262 processed features**.

---

## 5. Feature Engineering

Additional features were created to represent important property-level characteristics more directly.

Key engineered features included:

* `TotalSF` — combined property area
* `TotalBathrooms` — aggregate bathroom measure
* `HouseAge` — property age at sale
* `RemodAge` — years since remodeling
* `GarageAge` — garage age
* `TotalPorchSF` — combined porch area
* `HasGarage`
* `HasBsmt`
* `HasFireplace`
* `HasPool`
* `Has2ndFloor`
* `OverallQual_GrLivArea` — quality × living-area interaction

These features provided models with aggregate measures and interactions that were not directly available from individual raw columns.

---

## 6. Modeling

Five regression approaches were evaluated:

* Lasso
* Ridge
* Random Forest
* XGBoost
* CatBoost

The models were evaluated using the same **5-fold cross-validation strategy** and RMSE on the log-transformed target.

The comparison included both baseline and tuned versions where applicable.

---

## 7. Baseline & Tuned Model Performance

| Model         | Status       | Mean CV RMSE |  Std CV RMSE |
| ------------- | ------------ | -----------: | -----------: |
| **Lasso**     | **Baseline** | **0.111994** |     0.006220 |
| Lasso         | Tuned        |     0.112112 |     0.006210 |
| Ridge         | Baseline     |     0.114557 |     0.007814 |
| Ridge         | Tuned        |     0.114163 |     0.008329 |
| Random Forest | Baseline     |     0.131119 |     0.007875 |
| XGBoost       | Baseline     |     0.114747 |     0.006650 |
| **XGBoost**   | **Tuned**    | **0.113517** | **0.004476** |
| CatBoost      | Baseline     |     0.116734 |     0.008573 |
| CatBoost      | Tuned        |     0.114264 |     0.006803 |

![Model Comparison](images/model_comparison.png)

### Key Findings

* Baseline Lasso achieved the lowest individual mean CV RMSE.
* Lasso tuning did not improve its baseline score.
* Ridge showed a small improvement after tuning.
* XGBoost improved after tuning and produced the lowest fold-to-fold standard deviation among the individual models.
* Random Forest performed considerably worse than the leading approaches.
* CatBoost improved after tuning but did not surpass Lasso or tuned XGBoost.

These results motivated testing an ensemble rather than selecting a model solely by complexity.

---

## 8. Lasso + XGBoost Ensemble

Lasso and XGBoost were selected for ensemble experimentation because they represent different modeling approaches:

* **Lasso:** regularized linear model
* **XGBoost:** nonlinear gradient-boosted tree model

Out-of-fold predictions were generated for both models using the same 5-fold splits.

Weights from **0% to 100% in 5% increments** were evaluated, with the XGBoost weight defined as:

```text
XGBoost weight = 1 − Lasso weight
```

![Ensemble Weights](images/ensemble_weights.png)

The best configuration was:

* **Lasso — 55%**
* **XGBoost — 45%**

The final ensemble was then evaluated independently using the same 5-fold cross-validation framework.

---

## 9. Final Results

| Model                        | Mean CV RMSE |  Std CV RMSE |
| ---------------------------- | -----------: | -----------: |
| Lasso                        |     0.111994 |     0.006220 |
| Tuned XGBoost                |     0.113517 |     0.004476 |
| **Lasso + XGBoost Ensemble** | **0.108536** | **0.005353** |

The ensemble improved the mean CV RMSE from **0.111994 for Lasso** to **0.108536**.

This represents approximately a **3.1% improvement** over the strongest individual model.

---

## 10. Kaggle Evaluation

The final submission achieved:

| Metric               |            Result |
| -------------------- | ----------------: |
| Kaggle RMSLE         |       **0.12774** |
| Leaderboard Position | **1,383 / 3,693** |
| Approx. Percentile   |     **Top 37.5%** |

The Kaggle score provides an external evaluation on the competition's unseen test set, complementing the local 5-fold cross-validation results.

[View the Kaggle Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

---

## 11. Potential Improvements

Several directions remain for further experimentation:

* Leakage-safe preprocessing entirely inside cross-validation pipelines
* More extensive feature engineering and interaction features
* Residual and error analysis
* Neighborhood-specific feature representations
* Multi-model blending with CatBoost
* Optimized multi-model weighting
* Stacking with a meta-model
* More systematic hyperparameter optimization using Optuna

These experiments could determine whether the current ensemble can be improved further while maintaining robust cross-validation performance.

---

## 12. Project Structure

```text
house-prices-advanced-regression/
│
├── images/
│   ├── target_distribution.png
│   ├── log_target_distribution.png
│   ├── numerical_feature_distribution.png
│   ├── correlation_heatmap.png
│   ├── model_comparison.png
│   └── ensemble_weights.png
│
├── House_Prices_Advanced_Regression_Techniques.ipynb
├── README.md
└── ...
```

---

## 13. Technologies

* Python
* Google Colab / Jupyter Notebook
* pandas
* NumPy
* Matplotlib
* scikit-learn
* SciPy
* XGBoost
* CatBoost

---

## Conclusion

This project demonstrates an end-to-end approach to tabular regression where **data understanding, feature representation, validation, and model diversity** were treated as important as model selection.

The final **55/45 Lasso + tuned XGBoost ensemble** achieved a **0.108536 mean 5-fold CV RMSE** and a **0.12774 Kaggle RMSLE**, placing **1,383rd out of 3,693 submissions**.

The project demonstrates practical experience with exploratory data analysis, missing-value treatment, feature engineering, categorical encoding, cross-validation, model comparison, hyperparameter tuning, and ensemble learning.
