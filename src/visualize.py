import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os
from data_prep import load_and_clean_data

def generate_insights():
    # Load data for labels and model for importance
    df = load_and_clean_data(os.path.join('data', 'insurance_claims.csv'))
    feature_names = df.drop('fraud_reported', axis=1).columns
    model = joblib.load('models/fraud_model.pkl')
    
    # Extract XGBoost Importance (from the ensemble)
    importances = model.named_estimators_['xgb'].feature_importances_
    feat_importances = pd.Series(importances, index=feature_names)
    
    plt.figure(figsize=(12, 8))
    feat_importances.nlargest(10).sort_values(ascending=True).plot(kind='barh', color='skyblue')
    plt.title('Top 10 Predictors of Fraudulent Claims')
    plt.xlabel('Importance Score')
    
    if not os.path.exists('visuals'): os.makedirs('visuals')
    plt.tight_layout()
    plt.savefig('visuals/feature_importance.png')
    print("Visual saved: visuals/feature_importance.png")

if __name__ == "__main__":
    generate_insights()