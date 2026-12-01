import pandas as pd
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset Shape:", X.shape)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic", LogisticRegression(max_iter=5000))
])

cv_scores = cross_val_score(model, X, y, cv=5)

print("\nCross Validation Scores:")
print(cv_scores)

print("Mean Accuracy:", cv_scores.mean())
print("Standard Deviation:", cv_scores.std())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train_leak, X_test_leak, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

leak_model = LogisticRegression(max_iter=5000)
leak_model.fit(X_train_leak, y_train)

leak_predictions = leak_model.predict(X_test_leak)

leak_accuracy = accuracy_score(y_test, leak_predictions)

print("\nWrong Method - Data Leakage")
print("Accuracy:", leak_accuracy)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

correct_model = LogisticRegression(max_iter=5000)

correct_model.fit(X_train_scaled, y_train)

correct_predictions = correct_model.predict(X_test_scaled)

correct_accuracy = accuracy_score(y_test, correct_predictions)

print("\nCorrect Method - No Data Leakage")
print("Accuracy:", correct_accuracy)

print("\nAccuracy Comparison")
print("Leakage Accuracy:", leak_accuracy)
print("Correct Accuracy:", correct_accuracy)


print("\nSupervised Learning:")
print("1. Spam Detection")
print("2. House Price Prediction")

print("\nUnsupervised Learning:")
print("1. Customer Segmentation")
print("2. Anomaly Detection")

print("\nMachine Learning Workflow:")
print("1. Collect Data")
print("2. Clean Data")
print("3. Split Data")
print("4. Train Model")
print("5. Evaluate Model")
print("6. Improve Model")
print("7. Deploy Model")
