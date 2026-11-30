<<<<<<< HEAD

# FraudGuard AI — Credit Card Fraud Detection Platform

A modern, production-grade fintech machine learning dashboard built with Streamlit and Scikit-Learn for high-throughput credit card fraud detection, real-time risk scoring, and model telemetry.

## Features & Highlights
- **Executive FinTech Dashboard:** Key performance metrics, extreme class imbalance visualization (99.827% legitimate vs 0.173% fraud), transaction amount distribution, and simulated real-time activity stream.
- **Interactive Single Transaction Analyzer:** Choose from verified benchmark scenarios (high-risk international transfers, compromised cards, micro-probing, or routine retail payments) or pick random dataset rows with 1-click analysis. No need to manually type 28 PCA features.
- **Dynamic Risk Gauge:** Visual radial gauge with color-coded risk tiers (Low, Medium, Critical) and decision threshold sensitivity indicators.
- **Ground Truth Viva Validator:** Concealed benchmark label revealed after prediction to verify accuracy without data leakage during college presentations and internal vivas.
- **Batch CSV Processing:** Drag-and-drop batch upload, schema validation, downloadable sample benchmark test files, real-time batch statistics, and downloadable CSV prediction reports with probability scores.
- **Model Performance & Analytics:** Confusion matrix with Type I and Type II error breakdowns, interactive ROC and Precision-Recall curves, top feature importance rankings (V14, V4, V10, V12, V17), and side-by-side benchmark comparison against Logistic Regression.
- **Architecture & Viva Defense Guide:** In-depth technical explanations covering imbalanced learning, stratified data leakage prevention, PR-AUC vs ROC-AUC, and PCA anonymization.

## Project Structure
```text
credit_card_prediction/
├── app.py                             # Redesigned Streamlit fintech application
├── train_model.py                     # Model training & evaluation pipeline
├── requirements.txt                   # Project dependencies
├── README.md                          # Comprehensive project documentation
├── data/
│   └── creditcard.csv                 # 284,807 transaction benchmark dataset
├── artifacts/
│   ├── fraud_detection_model.joblib   # Trained Random Forest classifier bundle
│   ├── logistic_regression_baseline.joblib # Baseline model pipeline
│   ├── metrics.json                   # Held-out 20% test metrics
│   ├── curve_data.json                # Test ROC/PR curve points & feature importances
│   ├── sample_cases.json              # Curated benchmark transaction scenarios
│   └── sample_batch_test.csv          # Ready-to-test CSV for batch demonstration
└── notebooks/
    └── project_walkthrough.ipynb      # Guided exploratory data analysis
```

## Setup & Running the Application

### 1. Activate Virtual Environment
```bash
# Windows
.venv\Scripts\activate
```

### 2. Install Dependencies (if not already installed)
```bash
pip install -r requirements.txt
```

### 3. (Optional) Retrain Model Pipeline
```bash
python train_model.py
```
*Note: Trained models and evaluation metrics are already pre-computed and stored in `artifacts/`.*

### 4. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

## Demonstration Guide for College Internal Viva
1. **Executive Overview:** Walk through the 0.173% fraud rate (1 in 578 transactions) and explain why standard accuracy fails.
2. **Single Prediction:** Select a pre-loaded fraud case (e.g. *Case #1: High-Confidence Fraud Alert ($316.06)*) and click **Analyze Transaction Now**. Show the radial risk score gauge and expand the **Ground Truth Verification** card to demonstrate that the model correctly identified the fraud without prior label access.
3. **Batch Prediction:** Click **Load Bundled Sample Data for Instant Testing** to immediately score 30 mixed transactions. Filter by *Flagged Fraud Only* and download the results CSV.
4. **Model Performance:** Open the confusion matrix and highlight the 89.7% Precision and 79.6% Recall. Explain the Precision-Recall curve and show the top predictive features (`V14`, `V4`, `V10`).
5. **Architecture & Viva Guide:** Use the built-in viva guide tab to answer questions on data leakage, class weighting vs oversampling, and PCA privacy preservation.

## Limitations
- This is an educational prototype, not a production banking system.
- It does not connect to a bank, card network, or payment gateway.
- PCA features are anonymized and cannot be interpreted as ordinary customer details.
- The model's performance depends on the supplied dataset and may not generalize to new real-world transaction streams.
=======
# Credit_card_Fraud_detection
>>>>>>> ebfdb3dddae584720f26ae020009f48b54a15fce
