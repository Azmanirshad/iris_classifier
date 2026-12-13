from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Save outputs next to src/, whatever folder the script is run from
OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def main(test_size=0.2, random_state=42):
    OUTPUTS.mkdir(exist_ok=True)

    # Load dataset
    iris = load_iris()
    x = iris.data  # shape (150, 4)
    y = iris.target  # shape (150,)
    print(iris.feature_names, iris.target_names)

    # Split dataset
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    # Train a model
    model = DecisionTreeClassifier(random_state=random_state)
    model.fit(x_train, y_train)
    joblib.dump(model, OUTPUTS / "model.joblib")

    # Predict
    y_pred = model.predict(x_test)
    print("Predictions:", y_pred[:5])
    print("True labels:", y_test[:5])

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy:", accuracy)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Save confusion matrix heatmap
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.savefig(OUTPUTS / "confusion_matrix.png")
    plt.close()

    print("Confusion matrix saved to outputs/confusion_matrix.png")


if __name__ == "__main__":
    main()
