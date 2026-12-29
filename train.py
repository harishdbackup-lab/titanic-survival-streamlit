from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error
from schema import NUMERIC, CATEGORICAL, FEATURES

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "titanic.csv")
X = df[FEATURES]
y = df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
preprocess = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), NUMERIC),
    ("categorical", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ]), CATEGORICAL)
])
model = Pipeline([
    ("preprocess", preprocess),
    ("model", DecisionTreeClassifier(max_depth=4, min_samples_leaf=15, random_state=42))
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy", accuracy_score(y_test, pred))
print("MSE", mean_squared_error(y_test, pred))
print("Confusion matrix", confusion_matrix(y_test, pred, labels=[0, 1]).tolist())
joblib.dump(model, ROOT / "model.joblib")
