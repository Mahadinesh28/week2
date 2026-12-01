import pandas as pd
import numpy as np

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

data = load_diabetes()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print("Dataset Shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_pred = linear_model.predict(X_test)

linear_rmse = np.sqrt(
    mean_squared_error(y_test, linear_pred)
)

linear_coefficients = pd.Series(
    linear_model.coef_,
    index=X.columns
)

print("\nLinear Regression")
print("5 Largest Coefficients:")

print(
    linear_coefficients
    .abs()
    .sort_values(ascending=False)
    .head(5)
)

ridge_model = Ridge(alpha=1.0)

ridge_model.fit(X_train, y_train)

ridge_pred = ridge_model.predict(X_test)

ridge_rmse = np.sqrt(
    mean_squared_error(y_test, ridge_pred)
)

lasso_model = Lasso(alpha=0.1)

lasso_model.fit(X_train, y_train)

lasso_pred = lasso_model.predict(X_test)

lasso_rmse = np.sqrt(
    mean_squared_error(y_test, lasso_pred)
)

comparison = pd.DataFrame({
    "Feature": X.columns,
    "Linear": linear_model.coef_,
    "Ridge": ridge_model.coef_,
    "Lasso": lasso_model.coef_
})

print("\nCoefficient Comparison:")
print(comparison.to_string(index=False))

zero_count = np.sum(lasso_model.coef_ == 0)

print("\nLasso Zero Coefficients:", zero_count)

results = pd.DataFrame({
    "Model": ["Linear Regression", "Ridge", "Lasso"],
    "Test RMSE": [
        linear_rmse,
        ridge_rmse,
        lasso_rmse
    ],
    "Zero Coefficients": [
        np.sum(linear_model.coef_ == 0),
        np.sum(ridge_model.coef_ == 0),
        zero_count
    ]
})

print("\nModel Comparison:")
print(results.to_string(index=False))

print("\nCoefficient Interpretation:")
print("1. A positive coefficient increases the predicted target.")
print("2. A negative coefficient decreases the predicted target.")
print("3. A larger absolute coefficient means a stronger")
print("   relationship, considering the feature scale.")

print("\nTask 1 Completed Successfully!")