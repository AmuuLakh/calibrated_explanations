import pandas as pd
from sklearn.model_selection import train_test_split

# load raw dataset
df = pd.read_csv("team_project/data/insurance.csv")
print("Raw shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# convert text columns to numbers (one-hot encoding)
df_clean = pd.get_dummies(df, columns=["sex", "smoker", "region"], drop_first=True, dtype=int)

# split features (X) and target (y)
X = df_clean.drop(columns=["charges"])
y = df_clean["charges"]

# 60% train, 20% cal, 20% test (fixed seed so everyone gets exact same rows)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# save splits inside team_project/data/
X_train.to_csv("team_project/data/X_train.csv", index=False)
y_train.to_csv("team_project/data/y_train.csv", index=False)
X_cal.to_csv("team_project/data/X_cal.csv", index=False)
y_cal.to_csv("team_project/data/y_cal.csv", index=False)
X_test.to_csv("team_project/data/X_test.csv", index=False)
y_test.to_csv("team_project/data/y_test.csv", index=False)

print("\nSaved splits:")