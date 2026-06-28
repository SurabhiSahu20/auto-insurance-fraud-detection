import joblib
import os
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from data_prep import transform_categorical

def evaluate_model(test_data_path, encoder_path, model_path):
    print("\n--- [1/4] Loading Holdout Test Data ---")
    if not os.path.exists(test_data_path):
        raise FileNotFoundError(f"Holdout test data not found at '{test_data_path}'. Please run train_model.py first.")
    
    test_df = pd.read_csv(test_data_path)
    X_test = test_df.drop('fraud_reported', axis=1)
    y_test = test_df['fraud_reported']
    print(f"Success: Loaded {test_df.shape[0]} test samples.")

    print("\n--- [2/4] Loading and Applying Categorical Encoder ---")
    if not os.path.exists(encoder_path):
        raise FileNotFoundError(f"Encoder not found at '{encoder_path}'. Please run train_model.py first.")
    
    encoder_data = joblib.load(encoder_path)
    encoder = encoder_data['encoder']
    categorical_cols = encoder_data['categorical_cols']
    
    X_test_encoded = transform_categorical(X_test, encoder, categorical_cols)
    print("Success: Categorical features encoded consistently with training.")

    print("\n--- [3/4] Loading Trained Model and Running Inference ---")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at '{model_path}'. Please run train_model.py first.")
    
    model = joblib.load(model_path)
    y_pred = model.predict(X_test_encoded)
    print("Success: Inference completed.")

    print("\n--- [4/4] Model Evaluation Metrics ---")
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"Test Accuracy:  {acc:.2%}")
    print(f"Test Precision: {prec:.2%}")
    print(f"Test Recall:    {rec:.2%}")
    print(f"Test F1-Score:  {f1:.2%}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Fraud", "Fraud"]))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"True Negatives (Not Fraud predicted as Not Fraud): {cm[0][0]}")
    print(f"False Positives (Not Fraud predicted as Fraud):     {cm[0][1]}")
    print(f"False Negatives (Fraud predicted as Not Fraud):     {cm[1][0]}")
    print(f"True Positives (Fraud predicted as Fraud):          {cm[1][1]}")

if __name__ == "__main__":
    TEST_DATA_PATH = os.path.join('data', 'test_claims.csv')
    ENCODER_PATH = os.path.join('models', 'categorical_encoder.pkl')
    MODEL_PATH = os.path.join('models', 'fraud_model.pkl')
    evaluate_model(TEST_DATA_PATH, ENCODER_PATH, MODEL_PATH)