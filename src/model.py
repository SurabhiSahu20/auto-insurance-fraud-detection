import pandas as pd
import joblib  # For saving the model
import os
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from data_prep import load_and_clean_data, fit_and_transform_categorical # Importing our previous script

def train_ensemble(file_path):
    # 1. Load and Prep Data
    df = load_and_clean_data(file_path)
    X = df.drop('fraud_reported', axis=1)
    y = df['fraud_reported']

    # 2. Encode Categorical Data
    X_encoded, encoder, categorical_cols = fit_and_transform_categorical(X)
    
    # Save categorical encoder
    if not os.path.exists('models'):
        os.makedirs('models')
    encoder_data = {
        'encoder': encoder,
        'categorical_cols': categorical_cols
    }
    joblib.dump(encoder_data, 'models/categorical_encoder.pkl')

    # 3. Define Base Models
    # Optimized for smaller datasets (1000 rows)
    xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=-1, eval_metric='logloss', random_state=42)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, n_jobs=-1, random_state=42)

    # 4. Build the Ensemble
    ensemble = VotingClassifier(
        estimators=[('xgb', xgb), ('rf', rf)],
        voting='soft',
        weights=[2, 1]
    )

    # 5. Cross-Validation (The "Professional" Evaluation)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_val_score(ensemble, X_encoded, y, cv=skf, scoring='accuracy')
    
    print(f"Mean Accuracy across 5 folds: {cv_results.mean():.2%}")

    # 6. Final Training and Saving
    ensemble.fit(X_encoded, y)
    joblib.dump(ensemble, 'models/fraud_model.pkl')
    print("Model saved to models/fraud_model.pkl")

if __name__ == "__main__":
    train_ensemble('data/insurance_claims.csv')