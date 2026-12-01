import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset Shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000)
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nBinary Logistic Regression")
print("Accuracy:", accuracy)

probabilities = model.predict_proba(X_test[:5])

print("\nProbability for First 5 Rows:")
print(pd.DataFrame(
    probabilities,
    columns=["Malignant (0)", "Benign (1)"]
))
predictions = model.predict(X_test[:5])

print("\nPrediction Comparison:")

for i in range(5):
    print("Row:", i + 1)
    print("Predict:", predictions[i])
    print("Predict Probability:", probabilities[i])
    print()
all_probabilities = model.predict_proba(X_test)[:, 1]
pred_05 = (all_probabilities >= 0.5).astype(int)

pred_03 = (all_probabilities >= 0.3).astype(int)

print("\nThreshold Comparison")

print("Positive predictions at 0.5:",
      np.sum(pred_05 == 1))

print("Positive predictions at 0.3:",
      np.sum(pred_03 == 1))

print("\nChanged Predictions:")
print("0.5 Threshold:", pred_05[:10])
print("0.3 Threshold:", pred_03[:10])

iris = load_iris()

X_iris = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

y_iris = iris.target

X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(
    X_iris, y_iris,
    test_size=0.20,
    random_state=42,
    stratify=y_iris
)

iris_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

iris_model.fit(X_train_i, y_train_i)

iris_probabilities = iris_model.predict_proba(X_test_i[:3])

probability_table = pd.DataFrame(
    iris_probabilities,
    columns=iris.target_names
)

print("\nMulti-Class Logistic Regression")
print("\nProbability Table for 3 Flowers:")
print(probability_table)

thresholds = np.arange(0.1, 1.0, 0.1)

positive_counts = []

for threshold in thresholds:

    predictions = (
        all_probabilities >= threshold
    ).astype(int)

    count = np.sum(predictions == 1)

    positive_counts.append(count)

plt.figure(figsize=(8, 5))

plt.plot(
    thresholds,
    positive_counts,
    marker='o'
)

plt.xlabel("Decision Threshold")
plt.ylabel("Number of Positive Predictions")
plt.title("Threshold vs Positive Predictions")

plt.grid(True)
plt.show()

print("\nWhy are probabilities useful?")
print("1. Probabilities show the confidence of a prediction.")
print("2. We can change the decision threshold.")
print("3. They help us make better decisions.")