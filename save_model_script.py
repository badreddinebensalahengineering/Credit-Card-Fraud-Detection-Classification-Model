import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import joblib, os

df = pd.read_csv('creditcard.csv.zip')
df.drop_duplicates(inplace=True)
df['Amount_log'] = np.log1p(df['Amount'])
df['Hour'] = (df['Time'] // 3600) % 24
X = df.drop('Class', axis=1)
y = df['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train[['Time', 'Amount', 'Amount_log', 'Hour']] = scaler.fit_transform(X_train[['Time', 'Amount', 'Amount_log', 'Hour']])
X_test[['Time', 'Amount', 'Amount_log', 'Hour']] = scaler.transform(X_test[['Time', 'Amount', 'Amount_log', 'Hour']])

xgb = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, use_label_encoder=False, eval_metric='logloss', verbosity=0)
xgb.fit(X_train, y_train)

os.makedirs('predictor/ml_models', exist_ok=True)
joblib.dump(xgb, 'predictor/ml_models/xgboost_model.joblib')
joblib.dump(scaler, 'predictor/ml_models/scaler.joblib')
print('Saved predictor/ml_models/xgboost_model.joblib')
print('Saved predictor/ml_models/scaler.joblib')
