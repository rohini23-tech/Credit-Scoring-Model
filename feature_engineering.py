
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/credit_data.csv")

# Create Debt-to-Income Ratio
data["debt_to_income"] = data["debt"] / data["income"]

# Display updated dataset
print("Updated Dataset:")
print(data.head())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Check data types
print("\nData Types:")
print(data.dtypes)

# Save updated dataset
data.to_csv("dataset/credit_data_processed.csv", index=False)

print("\nFeature Engineering Completed Successfully!")
