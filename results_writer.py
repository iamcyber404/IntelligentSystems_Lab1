import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from datetime import datetime

df = pd.read_csv("AirQualityUCI.csv", sep=';', decimal=',', encoding='latin1')
df = df.dropna(axis=1, how='all')
df = df.drop(columns=["Date", "Time"], errors='ignore')
df = df.apply(pd.to_numeric, errors='coerce')
df = df.dropna(subset=["CO(GT)"])
df = df.dropna(thresh=int(0.8 * len(df.columns)))

X = df.drop(columns=["CO(GT)"])
y = df["CO(GT)"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

y_train_cat = (y_train > y_train.median()).astype(int)
y_test_cat = (y_test > y_train.median()).astype(int)

clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train_cat)

y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test_cat, y_pred)

with open("results.txt", "w") as f:
    f.write(f"Run Date: {datetime.now()}\n")
    f.write(f"Accuracy: {accuracy:.2f}\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test_cat, y_pred))

print("Results saved to results.txt ✅")