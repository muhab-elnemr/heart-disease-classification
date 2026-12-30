import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


df = pd.read_csv('cleveland1.csv', encoding='latin1')

# clean column names
df.columns = df.columns.str.strip()

df.columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'thalach', 'restecg', 'exang',
    'oldpeak', 'slope', 'ca', 'thal', 'target'
]

print("Columns:\n", df.columns)
print("\nFirst rows:\n", df.head())

# lw empty cell n7ot NAN
df.replace('', np.nan, inplace=True)
df = df.apply(pd.to_numeric, errors='coerce')

#na5od median
df['age'] = df['age'].replace(0, np.nan)
df['age'] = df['age'].fillna(df['age'].median())

#na5od median
df['trestbps'] = df['trestbps'].replace(0, np.nan)
df['trestbps'] = df['trestbps'].fillna(df['trestbps'].median())

#7otha b 0
df.loc[~df['sex'].isin([0, 1]), 'sex'] = np.nan
df['sex'] = df['sex'].fillna(df['sex'].mode()[0])

#na5od median
df['thal'] = df['thal'].fillna(df['thal'].median())
df['ca'] = df['ca'].fillna(df['ca'].median())

# convert target to numeric
df['target'] = pd.to_numeric(df['target'], errors='coerce')

# simplifying 0 and 1 to diseased and not diseased
df.loc[df['target'] > 0, 'target'] = 1

# nfr2 el missing 
df_known = df[df['target'].notna()]
df_unknown = df[df['target'].isna()]

# x hwa el inputs w y hwa el decision
X = df_known.drop('target', axis=1)
y = df_known['target']

# nfr2 el data 3shan el training w el decision
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#el big numbers mt2srsh 3la el arqam el so8yra
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# el models el b n-train beehom w na5od decision
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

tree_model = DecisionTreeClassifier(max_depth=5)
tree_model.fit(X_train, y_train)

#n3rfel fr2 ben el 2 models
log_pred = log_model.predict(X_test)

print("\n((((((())))))) Logistic Regression ((((((()))))))")
print("Accuracy:", accuracy_score(y_test, log_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, log_pred))
print("Classification Report:\n", classification_report(y_test, log_pred))

tree_pred = tree_model.predict(X_test)

print("\n(((((()))))))))) Decision Tree ((((((()))))))")
print("Accuracy:", accuracy_score(y_test, tree_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, tree_pred))
print("Classification Report:\n", classification_report(y_test, tree_pred))

#to predict
if not df_unknown.empty:
    X_unknown = df_unknown.drop('target', axis=1)

    X_unknown_scaled = scaler.transform(X_unknown)

    unknown_preds = log_model.predict(X_unknown_scaled)

    df_unknown['Predicted_Target'] = unknown_preds

    print("\n((((((()))))))Predicted Missing Diagnoses((((((()))))))")
    print(df_unknown[['Predicted_Target']])

    # dlw2ty b n-simulate as a full dataset
    df.loc[df['target'].isna(), 'target'] = unknown_preds

# 3shan n3rf n-predict
def predict_heart_disease(input_data):
    input_df = pd.DataFrame([input_data], columns=X.columns)

# 3shan n2dr n7ot sample
    if input_df.loc[0, 'age'] == 0:
        input_df.loc[0, 'age'] = df['age'].median()

    if input_df.loc[0, 'trestbps'] == 0:
        input_df.loc[0, 'trestbps'] = df['trestbps'].median()

    if input_df.loc[0, 'sex'] not in [0, 1]:
        input_df.loc[0, 'sex'] = df['sex'].mode()[0]

    input_scaled = scaler.transform(input_df)

    prediction = log_model.predict(input_scaled)

    return "Heart Diseased" if prediction[0] == 1 else "No Heart Disease"


sample = [55, 0, 1, 120, 180, 0, 150, 0, 0, 0.5, 1, 0, 3]
print("\nSample Prediction:", predict_heart_disease(sample))
