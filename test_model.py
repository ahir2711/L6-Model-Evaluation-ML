import pandas as pd
import joblib

# Load only trusted file
model = joblib.load("model.joblib")

# Expected schema
expected_columns = ["category", "area", "month", "days_pending"]

# Test data
test_data = pd.DataFrame([
    {"category": "Garbage", "area": "Varachha", "month": 7, "days_pending": 10},
    {"category": "Road", "area": "Adajan", "month": 8, "days_pending": 2},
    {"category": "Water", "area": "Udhna", "month": 6, "days_pending": 15},
])

# Validate schema
if list(test_data.columns) != expected_columns:
    raise ValueError(f"Schema mismatch! Expected {expected_columns}")

if test_data.isnull().any().any():
    raise ValueError("Null values found in test data")

# Test predictions
predictions = model.predict(test_data)

for i, pred in enumerate(predictions):
    print(f"Test {i+1}: {test_data.iloc[i].to_dict()} -> Priority: {pred}")

print("All tests passed successfully")