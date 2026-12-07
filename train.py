import pickle
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def train_and_save_model() -> None:
    iris = load_iris()

    feature_names = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
    X = pd.DataFrame(iris.data, columns=feature_names)
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Iris Model Test Accuracy: {acc:.4f}")

    artifact = {
        "model": model,
        "feature_names": feature_names,
        "target_names": iris.target_names.tolist(),
    }

    with open("model.pkl", "wb") as f:
        pickle.dump(artifact, f)

    print("Saved trained model artifact to model.pkl")


if __name__ == "__main__":
    train_and_save_model()