import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURE_COLS = [
    "tau1", "tau2", "tau3", "tau4",
    "p2", "p3", "p4",
    "g1", "g2", "g3", "g4",
    "tau_mean", "g_mean",
]


def main():
    # Load dataset
    df = pd.read_csv("Dataset63.csv")

    # Drop stab (data leakage) and p1 (exact negative sum of p2, p3, p4)
    df = df.drop(columns=["stab", "p1"])

    # Create the same summary features as in Week 2 and Week 3
    df["tau_mean"] = df[["tau1", "tau2", "tau3", "tau4"]].mean(axis=1)
    df["g_mean"] = df[["g1", "g2", "g3", "g4"]].mean(axis=1)

    # Encode target: stable = 0, unstable = 1
    y = df["stabf"].map({"stable": 0, "unstable": 1})
    X = df[FEATURE_COLS]

    # Split 80/20 with stratify so class ratio stays 36.2% / 63.8%
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build and train the final tuned RBF SVM pipeline
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42),
    )
    model.fit(X_train, y_train)

    # Check test metrics
    y_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"scikit-learn version: {sklearn.__version__}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Macro F1: {test_f1:.4f}")

    # Save trained pipeline
    joblib.dump(model, "model.joblib")
    print("Saved model to model.joblib")


if __name__ == "__main__":
    main()
