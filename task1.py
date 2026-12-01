import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset Shape:", X.shape)

print("\nClass Balance:")
print(y.value_counts())

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDataset Split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

depths = [1, 3, 5, 10, None]

results = []

train_scores = []
val_scores = []

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_pred)

    val_pred = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, val_pred)

    train_scores.append(train_accuracy)
    val_scores.append(val_accuracy)

    results.append({
        "Depth": str(depth),
        "Train Accuracy": train_accuracy,
        "Validation Accuracy": val_accuracy
    })
df = pd.DataFrame(results)

print("\nAccuracy Results:")
print(df.to_string(index=False))

plt.figure(figsize=(9, 5))

plt.plot(
    range(len(depths)),
    train_scores,
    marker='o',
    label='Training Accuracy'
)

plt.plot(
    range(len(depths)),
    val_scores,
    marker='o',
    label='Validation Accuracy'
)

plt.xticks(range(len(depths)), [str(d) for d in depths])

plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Depth vs Accuracy")

plt.legend()
plt.grid(True)

overfit_index = None

for i in range(1, len(depths)):
    if (train_scores[i] > train_scores[i-1] and
            val_scores[i] < val_scores[i-1]):
        overfit_index = i
        break

if overfit_index is not None:
    plt.annotate(
        "Overfitting begins",
        xy=(overfit_index, val_scores[overfit_index]),
        xytext=(overfit_index - 1, val_scores[overfit_index] - 0.08),
        arrowprops=dict(arrowstyle="->")
    )

plt.show()

print("\nWhy do we need a separate test set?")
print("1. To evaluate the final model on unseen data.")
print("2. To check how well the model generalizes.")
print("3. To get an unbiased estimate of model performance.")