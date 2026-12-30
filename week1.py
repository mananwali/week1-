import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# ==========================================
# Assignment 1: Load dataset, print first 10 rows & basic stats
# ==========================================
# Replace "train.csv" with the exact filename of your downloaded Titanic CSV
df = pd.read_csv("train.csv")

print("--- First 10 Rows ---")
print(df.head(10))

print("\n--- Dataset Info ---")
df.info()

print("\n--- Summary Statistics ---")
print(df.describe())

print("\n--- Missing Values Before Cleaning ---")
print(df.isnull().sum())

# ==========================================
# Assignment 2 & Mini Project: Clean missing data
# ==========================================
# Fill numeric 'Age' with the median (handles outliers better than mean)
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill numeric 'Fare' with the mean (in case your version of the CSV has missing Fare)
if "Fare" in df.columns:
    df["Fare"] = df["Fare"].fillna(df["Fare"].mean())

# Fill categorical 'Embarked' with the most common value (mode)
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop 'Cabin' because it typically has too many missing values
if "Cabin" in df.columns:
    df = df.drop(columns=["Cabin"])

print("\n--- Missing Values After Cleaning ---")
print(df.isnull().sum())

# ==========================================
# Assignment 3 & Mini Project: Encode Sex & Embarked
# ==========================================
# 1. LabelEncoder for binary column 'Sex' (female -> 0, male -> 1)
label_encoder = LabelEncoder()
df["Sex"] = label_encoder.fit_transform(df["Sex"])

# 2. OneHotEncoder for multi-category column 'Embarked' (C, Q, S)
ohe = OneHotEncoder(sparse_output=False, drop=None)
embarked_encoded = ohe.fit_transform(df[["Embarked"]])
embarked_cols = ohe.get_feature_names_out(["Embarked"])

# Add the new one-hot columns back and drop the original 'Embarked' column
embarked_df = pd.DataFrame(embarked_encoded, columns=embarked_cols, index=df.index)
df = pd.concat([df.drop(columns=["Embarked"]), embarked_df], axis=1)

# ==========================================
# Mini Project: Visualize Age Distribution
# ==========================================
plt.figure(figsize=(8, 5))
sns.histplot(df["Age"], bins=30, kde=True, color="steelblue")
plt.title("Titanic Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("age_distribution.png")  # Saves the chart as an image
plt.show()

# ==========================================
# Mini Project: Save Cleaned Dataset to CSV
# ==========================================
df.to_csv("titanic_cleaned.csv", index=False)
print("\nDone! Saved cleaned dataset to 'titanic_cleaned.csv' and chart to 'age_distribution.png'.")