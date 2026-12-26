import os
print(os.getcwd())
print(os.listdir())
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

import os
import pandas as pd

if os.path.exists("complaints.csv"):
    df = pd.read_csv("complaints.csv")
    print("CSV file mali gai")
else:
    print("CSV nathi, sample data banavu chu")
    df = pd.DataFrame({
        "category": ["Garbage", "Road", "Water", "Drainage", "Streetlight"] * 40,
        "area": ["Varachha", "Adajan", "Udhna", "Katargam", "Vesu"] * 40,
        "month": [1, 2, 3, 4, 5, 6, 7, 8] * 25,
        "days_pending": [10, 2, 15, 7, 3, 12, 1, 9] * 25,
        "priority": ["High", "Low", "High", "Medium", "Low", "High", "Low", "Medium"] * 25
    })
    df.to_csv("complaints.csv", index=False)

X = df[["category", "area", "month", "days_pending"]]
y = df["priority"]  # High / Medium / Low

categorical = ["category", "area"]
numerical = ["month", "days_pending"]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", StandardScaler(), numerical)
])

model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", RandomForestClassifier(random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# Save fitted pipeline
joblib.dump(model, "model.joblib")
print("Saved: model.joblib")