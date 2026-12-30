import pandas as pd #handling datasets we could use polar but for bigger datsets
import numpy as np #for mathematical operations 

from sklearn.model_selection import train_test_split # to split dataset
from sklearn.preprocessing import StandardScaler # to normalize values
from sklearn.linear_model import LogisticRegression # Model for Y/N prediction
from sklearn.tree import DecisionTreeClassifier # tree based decisions
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report # for evaluation


df = pd.read_csv('cleveland.csv', encoding='latin1')
# latin 3shan bn3dl f csv file

df.columns = df.columns.str.strip() # remove spaces

# rename 3shan t5ly csv file readable
df.columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'thalach', 'restecg', 'exang',
    'oldpeak', 'slope', 'ca', 'thal', 'target'
]
print("Columns after renaming:\n", df.columns)
print("\nFirst rows:\n", df.head())

# replace 0 with median
df['age'] = df['age'].replace(0, np.nan)
df['age'] = df['age'].fillna(df['age'].median())

# replace 0 with median
df['trestbps'] = df['trestbps'].replace(0, np.nan)
df['trestbps'] = df['trestbps'].fillna(df['trestbps'].median())

# only 0 or 1 in sex
df.loc[~df['sex'].isin([0, 1]), 'sex'] = np.nan
df['sex'] = df['sex'].fillna(df['sex'].mode()[0])

# put median if missing values
df['thal'] = df['thal'].fillna(df['thal'].median())
df['ca'] = df['ca'].fillna(df['ca'].median())

# 3shan n5ly 0 aw 1 
if df['target'].nunique() > 2:
    df['target'] = df['target'].map({0: 0, 1: 1, 2: 1, 3: 1, 4: 1})

# x hwa input w y hwa output
X = df.drop('target', axis=1)
y = df['target']

# 3shan n2sm data l train w real 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3shan el arqam el kbeera 
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# bnfr2 el disease w features
log_model = LogisticRegression()
log_model.fit(X_train, y_train)

# bn3ml decision
tree_model = DecisionTreeClassifier()
tree_model.fit(X_train, y_train)

#prediction
log_pred = log_model.predict(X_test)

print("\n((((((())))))) Logistic Regression ((((((()))))))")
print("Accuracy:", accuracy_score(y_test, log_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, log_pred))
print("Classification Report:\n", classification_report(y_test, log_pred))


# Decision Tree
tree_pred = tree_model.predict(X_test)

print("\n((((((())))))) Decision Tree ((((((()))))))")
print("Accuracy:", accuracy_score(y_test, tree_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, tree_pred))
print("Classification Report:\n", classification_report(y_test, tree_pred))


# 3shan n2dr n7ot sample
def predict_heart_disease(input_data):
    input_df = pd.DataFrame([input_data], columns=X.columns)

    if input_df.loc[0, 'age'] == 0:
        input_df.loc[0, 'age'] = int(df['age'].median())

    if input_df.loc[0, 'trestbps'] == 0:
        input_df.loc[0, 'trestbps'] = int(df['trestbps'].median())

    if input_df.loc[0, 'sex'] not in [0, 1]:
        input_df.loc[0, 'sex'] = df['sex'].mode()[0]

    input_scaled = scaler.transform(input_df)
    prediction = log_model.predict(input_scaled)

    return "Heart Diseased" if prediction[0] == 1 else "No Heart Disease"


sample = [55, 0, 1, 120, 180, 0, 150, 0, 0, 0.5, 1, 0, 3]
print("\nSample Prediction:", predict_heart_disease(sample))
