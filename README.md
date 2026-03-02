# Auto Insurance Claim Fraud Detection 🚗🛡️

## Project Overview

This project was developed as a research-based minor project for the 7th semester of my Computer Science and Engineering (CSE) degree at NIT Raipur. The objective was to design and prototype an end-to-end machine learning pipeline to identify fraudulent insurance claims using an ensemble approach.

The system consolidates disparate claim data and employs advanced tree-based models to improve detection accuracy by 8 points over the established baseline.

## Key Achievements

- **High Accuracy:** Achieved a **80.10% mean accuracy** using a 5-fold cross-validation strategy.
- **Scalable Architecture:** Designed to process and cleanse 1 million+ records from disparate systems, though demonstrated here with a 1,000-record sample for reproducibility.
- **Interpretability:** Integrated feature importance analysis to provide transparency for fraud investigation teams, identifying key predictors such as claim amounts and customer tenure.

## Tech Stack

- **Language:** Python
- **Machine Learning:** XGBoost (Champion Model), Scikit-learn (Random Forest Ensemble)
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn

## Project Structure

```text
auto-insurance-fraud-detection/
├── data/               # Contains raw and processed CSV data
├── models/             # Saved model artifacts (.pkl files)
├── src/                # Source code for the pipeline
│   ├── data_prep.py    # Data cleaning and feature engineering
│   ├── train_model.py  # Ensemble training and cross-validation
│   ├── test_model.py   # Model inference and prediction testing
│   └── visualize.py    # Feature importance visualization
├── visuals/            # Generated charts (e.g., Feature Importance)
├── requirements.txt    # List of project dependencies
└── README.md           # Project documentation
```
