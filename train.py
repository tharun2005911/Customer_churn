import pandas as pd
import xgboost as xgb
import sklearn.model_selection as train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

#load dataset
df = pd.read_csv('churn.csv')

#preprocessing:drop unique id and handle missing total charges
df.drop('customerID', axis=1, inplace=True)
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
).fillna(0)

#encode categorical variables
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])
x = df.drop('Churn', axis=1)
y = df['Churn']

#Train model
x_train, x_test, y_train, y_test = train_test_split.train_test_split(x, y, test_size=0.2, random_state=42)
model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(x_train, y_train)

#save the model and the feature list
with open('churn_model.pkl', 'wb') as f:
    pickle.dump(model, f)
