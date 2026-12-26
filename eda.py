
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("dataset/credit_data.csv")

# Basic information
print("Dataset Shape:", data.shape)

print("\nStatistical Summary:")
print(data.describe())

# Default distribution
print("\nDefault Distribution:")
print(data["default"].value_counts())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Income distribution
plt.figure(figsize=(8, 5))
sns.histplot(data["income"], bins=5, kde=True)
plt.title("Income Distribution")
plt.xlabel("Income")
plt.ylabel("Count")
plt.show()

# Default distribution chart
plt.figure(figsize=(7, 5))
sns.countplot(x="default", data=data)
plt.title("Credit Default Distribution")
plt.xlabel("Default (0 = No, 1 = Yes)")
plt.ylabel("Number of People")
plt.show()

# Income vs Loan Amount
plt.figure(figsize=(8, 5))
sns.scatterplot(
    x="income",
    y="loan_amount",
    hue="default",
    data=data
)
plt.title("Income vs Loan Amount")
plt.show()

print("\nEDA Completed Successfully!")
