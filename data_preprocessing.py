import pandas as pd

# Load dataset
data = pd.read_csv("dataset/credit_data.csv")

# Display first five rows
print("Credit Scoring Dataset:")
print(data.head())

# Check dataset information
print("\nDataset Information:")
print(data.info())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Dataset shape
print("\nDataset Shape:")
print(data.shape)
