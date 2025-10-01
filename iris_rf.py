I’ll use the classic Iris dataset and build a Random Forest classifier. The code is runnable, well-commented, and I’ll explain each step below.

# iris_rf.py
# Requirements: scikit-learn, pandas, numpy
# Install: pip install scikit-learn pandas numpy

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

def main():
    # 1) Load data
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="species")

    # Quick peek
    print("First 5 rows of X:")
    print(X.head(), "\n")
    print("Target names:", iris.target_names, "\n")

    # 2) Train-test split (70% train, 30% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # 3) Optional scaling (not strictly necessary for tree-based models,
    # but useful to show preprocessing for other algorithms)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4) Model: Random Forest classifier
    clf = RandomForestClassifier(
        n_estimators=100,      # number of trees
        max_depth=None,        # let trees grow until pure or min samples
        random_state=42,
        n_jobs=-1              # use all CPU cores
    )

    # Fit model on training data
    clf.fit(X_train_scaled, y_train)

    # 5) Predict on test set
    y_pred = clf.predict(X_test_scaled)

    # 6) Evaluate
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}\n")

    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    print("Confusion Matrix (rows=true, cols=predicted):")
    print(confusion_matrix(y_test, y_pred), "\n")

    # 7) Feature importance (why model makes decisions)
    fi = pd.Series(clf.feature_importances_, index=X.columns)
    print("Feature importances (descending):")
    print(fi.sort_values(ascending=False))

if __name__ == "__main__":
    main()


Explanation — step by step (simple)

Dataset
We use the Iris dataset: 150 samples of iris flowers, 3 species (setosa, versicolor, virginica), and 4 features: sepal length, sepal width, petal length, petal width.

Train-test split
The data is split into training (70%) and testing (30%) sets so we can evaluate how well the model generalizes to unseen data. stratify=y keeps class proportions the same in train and test.

Preprocessing (scaling)
We standardize features (zero mean, unit variance) using StandardScaler. For tree-based models (Random Forest), scaling is optional, but it's a good habit and necessary for many other algorithms (SVM, KNN, logistic regression).

Model choice: Random Forest
A Random Forest is an ensemble of decision trees. It combines many trees to reduce overfitting and usually gives strong performance out of the box for tabular data. Key hyperparameters: number of trees (n_estimators) and tree depth (max_depth).

Training
The model learns patterns from the training set: which feature thresholds separate species.

Prediction and Evaluation

Accuracy: fraction of correct predictions on test set.

Classification Report: precision, recall, F1-score per class — more informative than accuracy when classes are imbalanced.

Confusion Matrix: shows per-class true vs predicted counts so you can see which classes are confused.

Feature Importance
Random Forest provides feature importances — which features the model used most to make decisions. For Iris, petal length/width usually dominate.

How to run

Save code as iris_rf.py.

Install dependencies: pip install scikit-learn pandas numpy.

Run: python iris_rf.py.

Next steps (if you want to extend)

Try different models (Logistic Regression, SVM, KNN) and compare metrics.

Use cross-validation (cross_val_score) for more robust evaluation.

Tune hyperparameters with GridSearchCV or RandomizedSearchCV.

Visualize decision boundaries or feature importance with plots.

If you want, I can:

convert this into a Jupyter notebook with plots,

show a version using logistic regression with step-by-step math intuition,

or make a short video script explaining the ML pipeline.


