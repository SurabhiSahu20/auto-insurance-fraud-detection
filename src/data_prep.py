import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_and_clean_data(file_path):
    df = pd.read_csv(file_path)

    # 1. Handling Missing Values
    # In this dataset, '?' is often used for missing values. We'll replace it.
    df.replace('?', np.nan, inplace=True)
    
    # 2. Feature Engineering: 'Customer Tenure'
    # We calculate how long they were a customer before the incident
    df['policy_bind_date'] = pd.to_datetime(df['policy_bind_date'])
    df['incident_date'] = pd.to_datetime(df['incident_date'])
    df['customer_tenure_days'] = (df['incident_date'] - df['policy_bind_date']).dt.days

    # 3. Drop columns that don't help the model (IDs and Locations)
    # policy_number and insured_zip are unique to individuals and don't show fraud patterns
    cols_to_drop = ['policy_number', 'policy_bind_date', 'incident_date', 
                    'incident_location', 'insured_zip', '_csl'] 
    # Note: We drop any column containing '_csl' or similar ID-like strings
    df.drop([c for c in df.columns if any(z in c for z in cols_to_drop)], axis=1, inplace=True)

    # 4. Binary Encoding for Target
    # Convert 'Y'/'N' fraud_reported to 1 and 0
    df['fraud_reported'] = df['fraud_reported'].map({'Y': 1, 'N': 0})

    # 5. Encoding Categorical Data
    # XGBoost requires all inputs to be numbers.
    le = LabelEncoder()
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    return df

if __name__ == "__main__":
    # Once you put your file in the data folder, run this to test:
    # data = load_and_clean_data('data/insurance_claims.csv')
    # print(data.head())
    pass