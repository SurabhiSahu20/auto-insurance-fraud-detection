# Auto Insurance Claim Fraud Detection 🚗🛡️

This project was developed as a research-based minor project for the 7th semester of the Computer Science and Engineering (CSE) degree at **NIT Raipur**. The objective is to design, evaluate, and prototype an end-to-end machine learning pipeline using an ensemble model to detect fraudulent insurance claims with high precision and reliability.

---

## 🌟 Key Features
- **Hybrid Voting Ensemble:** Combines the predictive power of **XGBoost** and **Random Forest** classifiers using a soft-voting strategy.
- **Robust Pipeline:** Modular scripts separating data cleaning, feature engineering, model training, evaluation, and visualization.
- **Robust Preprocessing:** Handles missing value imputation, automated categorical encoding (Ordinal Encoding), and date-based feature engineering (e.g., customer tenure).
- **Interpretability:** Built-in extraction and plotting of feature importances from the ensemble model.

---

## 🛠️ Tech Stack
- **Language:** Python 3.10+
- **Machine Learning:** `xgboost`, `scikit-learn`
- **Data Engineering:** `pandas`, `numpy`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`

---

## 📂 Project Structure

```text
auto-insurance-fraud-detection/
├── data/                       # Contains raw and holdout test CSV data
│   ├── insurance_claims.csv    # Raw dataset (1,000 samples)
│   └── test_claims.csv         # Generated holdout test split (200 samples)
├── models/                     # Saved binary artifacts (.pkl)
│   ├── categorical_encoder.pkl # Pre-trained categorical encoder
│   └── fraud_model.pkl         # Trained ensemble voting model
├── src/                        # Pipeline source code
│   ├── data_prep.py            # Missing values, feature engineering & encoding
│   ├── model.py                # Core model pipeline definition
│   ├── train_model.py          # Ensembled training & cross-validation
│   ├── test_model.py           # Model inference and test set evaluation
│   └── visualize.py            # Feature importance plotting script
├── visuals/                    # Generated performance & feature plots
│   └── feature_importance.png  # Horizontal bar chart of top predictors
├── requirements.txt            # Project dependencies
└── README.md                   # Project documentation
```

---

## 🚀 Setup and Installation

Follow these steps to set up the virtual environment and run the project locally.

### 1. Clone the Repository
```bash
git clone https://github.com/SurabhiSahu20/auto-insurance-fraud-detection.git
cd auto-insurance-fraud-detection
```

### 2. Set Up Virtual Environment
Initialize a clean Python virtual environment to manage dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
Install all required packages listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## ⚙️ Running the Pipeline

You can run each stage of the pipeline independently using the commands below:

### A. Train the Model
Train the ensemble classifier and evaluate using 5-Fold Stratified Cross-Validation:
```bash
python src/train_model.py
```
*This command generates the holdout dataset `data/test_claims.csv`, fits/saves the categorical encoder to `models/categorical_encoder.pkl`, and saves the finalized classifier to `models/fraud_model.pkl`.*

### B. Evaluate on Holdout Data
Run model inference on the unseen holdout test set to get classification metrics:
```bash
python src/test_model.py
```

### C. Generate Visualizations
Create a feature importance plot showing the top predictors of fraudulent claims:
```bash
python src/visualize.py
```

---

## 📊 Model Performance & Metrics

The ensemble voting classifier (weighted 2:1 XGBoost vs. Random Forest) was evaluated using stratified cross-validation and a 20% unseen holdout test set.

### 1. 5-Fold Cross-Validation (Training Phase)
- **Mean Accuracy:** 81.00%
- **Mean Precision:** 63.32%
- **Mean Recall:** 56.62%
- **Mean F1-Score:** 59.64%

### 2. Test Set Evaluation (Holdout Phase)
- **Test Accuracy:** 79.50%
- **Test Precision:** 59.09%
- **Test Recall:** 53.06%
- **Test F1-Score:** 55.91%

#### Confusion Matrix:
| Predicted \ Actual | Not Fraud (Actual) | Fraud (Actual) |
|---|---|---|
| **Not Fraud (Predicted)** | 133 (True Negatives) | 23 (False Negatives) |
| **Fraud (Predicted)** | 18 (False Positives) | 26 (True Positives) |

---

## 🔍 Feature Importance

The top 10 predictors derived from the XGBoost component of the ensemble are saved in the `visuals/` directory. Customer tenure, vehicle demographics, and policy details show the strongest correlations with fraudulent claims:

![Top 10 Predictors of Fraudulent Claims](visuals/feature_importance.png)
