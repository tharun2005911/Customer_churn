import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import pickle

# ============================
# Load Dataset
# ============================
df = pd.read_csv("churn.csv")   # Change filename if needed

# ============================
# Data Preprocessing
# ============================

# Remove Customer ID (not useful for prediction)
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric and fill missing values
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)
df["TotalCharges"].fillna(0, inplace=True)

# Encode categorical columns
label_encoders = {}

for col in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ============================
# Split Features and Target
# ============================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# ============================
# Train-Test Split
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ============================
# Create and Train XGBoost Model
# ============================

model = xgb.XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6
)

model.fit(X_train, y_train)

# ============================
# Evaluate Model
# ============================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# ============================
# Save Model
# ============================

with open("churn_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save Feature Names
with open("feature_names.pkl", "wb") as f:
    pickle.dump(X.columns.tolist(), f)

# Save Label Encoders
with open("label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

print("✅ Model trained and saved successfully!")
print("Files created:")
print(" - churn_model.pkl")
print(" - feature_names.pkl")
print(" - label_encoders.pkl")