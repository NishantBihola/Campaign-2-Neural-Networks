# Script to preprocess the Breast Cancer dataset and save as data_refined.csv
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load the correct raw dataset for breast cancer
# The correct file is most likely named 'data.csv' or similar, not 'insurance.csv'
# based on the original Wisconsin dataset.
# Assuming the file is named 'data.csv' as per typical use cases for this dataset.
try:
    df = pd.read_csv('./data/data.csv') # Assuming this is the raw Breast Cancer file
except FileNotFoundError:
    print("Error: 'data.csv' not found. Please check the file path.")
    exit()

# Drop unnecessary columns
# The 'id' and 'Unnamed: 32' columns are common in this dataset.
if 'id' in df.columns:
    df = df.drop(columns=['id'])
if 'Unnamed: 32' in df.columns:
    df = df.drop(columns=['Unnamed: 32'])

# Encode categorical target 'diagnosis'
if 'diagnosis' in df.columns:
    df['diagnosis'] = LabelEncoder().fit_transform(df['diagnosis'])
else:
    print("Error: 'diagnosis' column not found. Is this the correct dataset?")
    exit()

# Scale numeric features. The 'diagnosis' column needs to be dropped for scaling.
features = df.drop(columns=['diagnosis'])
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)
scaled_df = pd.DataFrame(scaled_features, columns=features.columns)

# Add the 'diagnosis' target column back to the scaled DataFrame
scaled_df['diagnosis'] = df['diagnosis']

# Save the preprocessed dataset
scaled_df.to_csv('./data/data_refined.csv', index=False)
print("data_refined.csv created successfully!")