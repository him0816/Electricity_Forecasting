# Electricity Demand Forecasting (India)

This project implements a deep learning pipeline to forecast monthly state-wise electricity demand in India. It uses a **Hybrid LSTM** model that combines historical demand sequences with exogenous seasonal features (Month).

## Key Features
- **Hybrid Architecture:** LSTM + Exogenous Input (Month) for better seasonality capture.
- **Log-Transformation:** Optimized for Relative Error (MAPE), handling scale disparities between states.
- **Reproducible Pipeline:** Config-driven (`src/config.py`) and modular (`src/main.py`).
- **Explainable AI:** SHAP analysis included to visualize feature importance.

## Performance
- **WAPE:** ~6.24%
- **MAPE:** ~16.35%
- **Accuracy:** ~94%

## Project Structure
```
.
├── src/
│   ├── config.py           # Central configuration
│   ├── main.py             # Pipeline orchestrator
│   ├── models.py           # PyTorch model definitions
│   ├── preprocessing.py    # Data loading and processing
│   ├── train_hybrid.py     # Training script
│   ├── evaluate.py         # Evaluation and plotting
│   └── explainability.py   # SHAP analysis
├── requirements.txt        # Dependencies
└── README.md
```

## Quick Start

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Pipeline:**
    ```bash
    python src/main.py
    ```
    This will:
    - Load and preprocess the data.
    - Train the Hybrid LSTM model.
    - Evaluate on the test set and generate metrics.

3.  **Run SHAP Analysis:**
    ```bash
    python src/explainability.py
    ```

## Data
The model expects a CSV file at `data/india_monthly_electricity.csv` with columns: `Date`, `State`, `Value`, `Category`, `Subcategory`, `Variable`.

## License
[MIT](LICENSE)
