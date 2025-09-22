# training_and_save.py
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib, os

base = os.path.dirname(__file__)
train_csv = os.path.join(base, "salary_train.csv")
df = pd.read_csv(train_csv)

edu_map = {"Bachelors":0, "Masters":1, "PhD":2}
df['education_num'] = df['education'].map(edu_map)

features = ['min_salary','max_salary','age','experience','education_num']
X = df[features].fillna(0)
y = df['avg_salary'].fillna(df['avg_salary'].mean())

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

model_path = os.path.join(base, "salary_model.pkl")
joblib.dump({'model': model, 'features': features, 'edu_map': edu_map}, model_path)
print("Saved:", model_path)
