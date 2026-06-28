import joblib
import os
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from data_prep import load_and_clean_data, fit_and_transform_categorical

def train_ensemble(file_path):
    print("\n--- [1/5] Loading Data ---")
    df = load_and_clean_data(file_path)
    print(f"Success: Loaded {df.shape[0]} rows and {df.shape[1] - 1} features.")

    print("\n--- [2/5] Creating Train/Test Split ---")
    # Split into 80% train and 20% test, stratified by fraud_reported target
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['fraud_reported'])
    
    # Save raw test split (for test_model.py)
    if not os.path.exists('data'): os.makedirs('data')
    test_df.to_csv(os.path.join('data', 'test_claims.csv'), index=False)
    print(f"Saved holdout test split ({test_df.shape[0]} rows) to 'data/test_claims.csv'")

    X_train = train_df.drop('fraud_reported', axis=1)
    y_train = train_df['fraud_reported']

    print("\n--- [3/5] Fitting and Saving Categorical Encoder ---")
    # Fit OrdinalEncoder on training features and save
    X_train_encoded, encoder, categorical_cols = fit_and_transform_categorical(X_train)
    if not os.path.exists('models'): os.makedirs('models')
    encoder_data = {
        'encoder': encoder,
        'categorical_cols': categorical_cols
    }
    joblib.dump(encoder_data, 'models/categorical_encoder.pkl')
    print("Success: Categorical encoder saved to 'models/categorical_encoder.pkl'")

    print("\n--- [4/5] Evaluating with Multi-Metric Cross-Validation ---")
    xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, 
                        eval_metric='logloss', n_jobs=-1, random_state=42)
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, n_jobs=-1, random_state=42)

    ensemble = VotingClassifier(estimators=[('xgb', xgb), ('rf', rf)], 
                                voting='soft', weights=[2, 1])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    metrics = {
        'accuracy': 'accuracy',
        'precision': make_scorer(precision_score),
        'recall': make_scorer(recall_score),
        'f1': make_scorer(f1_score)
    }
    
    results = cross_validate(ensemble, X_train_encoded, y_train, cv=skf, scoring=metrics)
    
    print(f"Mean Accuracy:  {results['test_accuracy'].mean():.2%}")
    print(f"Mean Precision: {results['test_precision'].mean():.2%}")
    print(f"Mean Recall:    {results['test_recall'].mean():.2%}")
    print(f"Mean F1-Score:  {results['test_f1'].mean():.2%}")

    print("\n--- [5/5] Finalizing and Saving Ensemble Model ---")
    ensemble.fit(X_train_encoded, y_train)
    joblib.dump(ensemble, 'models/fraud_model.pkl')
    print("Success: Model saved to 'models/fraud_model.pkl'")

if __name__ == "__main__":
    DATA_PATH = os.path.join('data', 'insurance_claims.csv')
    train_ensemble(DATA_PATH)