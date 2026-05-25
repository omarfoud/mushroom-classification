import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

#print(train_df.head())
#print(train_df.columns)
#print(train_df.info())
#print(len(train_df))

for col in train_df.columns:
    if train_df[col].isnull().sum() > 10000:
        train_df = train_df.drop(col, axis=1)
        test_df = test_df.drop(col, axis=1)

for col in train_df.columns:
    if train_df[col].isnull().sum() > 0:
        mode_val = train_df[col].mode()[0]
        train_df[col] = train_df[col].fillna(mode_val)
        test_df[col] = test_df[col].fillna(mode_val)
print(train_df.isnull().sum())
print(test_df.isnull().sum())


train_df = train_df.drop("id", axis=1)
test_df = test_df.drop("id", axis=1)

X = train_df.drop("class", axis=1)
y = train_df["class"]


le = LabelEncoder()


y_encoded = le.fit_transform(y)
categorical_cols = X.select_dtypes(include=['object', 'category']).columns

X_encoded = pd.get_dummies(X, columns=categorical_cols)
test_encoded = pd.get_dummies(test_df, columns=categorical_cols)

train_cols = X_encoded.columns
test_cols = test_encoded.columns
missing_in_test = set(train_cols) - set(test_cols)
for c in missing_in_test:
    test_encoded[c] = 0

test_encoded = test_encoded[train_cols]

X_train, X_val, y_train, y_val = train_test_split(X_encoded, y_encoded, test_size=0.2, random_state=42)


rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')


rf.fit(X_train, y_train)

y_pred = rf.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_val, y_pred, target_names=['edible', 'poisonous']))


test_predictions = rf.predict(test_encoded)


test_predictions_labels = le.inverse_transform(test_predictions)


submission_df = pd.DataFrame({'id': test_df.index + 1, 'class': test_predictions_labels})

submission_df.to_csv("submission.csv", index=False)

print("\nSubmission saved to submission.csv")
