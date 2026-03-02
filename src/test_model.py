import joblib
import os
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from data_prep import load_and_clean_data 

def train_ensemble(file_path):
    print("\n--- [1/4] Loading and Preprocessing Data ---")
    df = load_and_clean_data(file_path)
    X = df.drop('fraud_reported', axis=1)
    y = df['fraud_reported']
    print(f"Success: Processed {df.shape[0]} rows and {X.shape[1]} features.")

    print("\n--- [2/4] Initializing Ensemble Model ---")
    # Soft-voting ensemble combining XGBoost and Random Forest
    xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, 
                        eval_metric='logloss', n_jobs=-1)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, n_jobs=-1, random_state=42)

    ensemble = VotingClassifier(estimators=[('xgb', xgb), ('rf', rf)], 
                                voting='soft', weights=[2, 1])

    print("\n--- [3/4] Evaluating with Multi-Metric Cross-Validation ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Define metrics for deep evaluation
    metrics = {
        'accuracy': 'accuracy',
        'precision': make_scorer(precision_score),
        'recall': make_scorer(recall_score),
        'f1': make_scorer(f1_score)
    }
    
    results = cross_validate(ensemble, X, y, cv=skf, scoring=metrics)
    
    print(f"Mean Accuracy:  {results['test_accuracy'].mean():.2%}")
    print(f"Mean Precision: {results['test_precision'].mean():.2%}")
    print(f"Mean Recall:    {results['test_recall'].mean():.2%}")
    print(f"Mean F1-Score:  {results['test_f1'].mean():.2%}")

    print("\n--- [4/4] Finalizing and Saving Model ---")
    if not os.path.exists('models'): os.makedirs('models')
    ensemble.fit(X, y)
    joblib.dump(ensemble, 'models/fraud_model.pkl')
    print("Success: Model saved to 'models/fraud_model.pkl'")

if __name__ == "__main__":
    DATA_PATH = os.path.join('data', 'insurance_claims.csv')
    train_ensemble(DATA_PATH)