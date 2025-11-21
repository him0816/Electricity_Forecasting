import torch
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import os
from models import HybridLSTMModel
from config import Config

def predict_wrapper(data_flattened):
    """
    Wrapper for SHAP.
    Input: Flattened numpy array (Samples, Sequence_Length + Exog_Size)
    Output: Model Predictions (Samples, 1)
    """
    # Reshape back to tensors
    # Data: [Lag1, Lag2, ..., Lag12, Month]
    seq_len = Config.SEQUENCE_LENGTH
    exog_size = Config.EXOG_SIZE
    
    X_seq = data_flattened[:, :seq_len].reshape(-1, seq_len, Config.INPUT_SIZE)
    X_exog = data_flattened[:, seq_len:].reshape(-1, exog_size)
    
    # Convert to Tensor
    X_seq_tensor = torch.from_numpy(X_seq).float()
    X_exog_tensor = torch.from_numpy(X_exog).float()
    
    # Load Model (Global for efficiency in wrapper, or pass as arg if using class)
    # Ideally, model should be loaded once outside.
    # We'll assume 'model' is available in the global scope or closure.
    with torch.no_grad():
        preds = model(X_seq_tensor, X_exog_tensor).numpy()
    
    return preds.flatten()

def run_shap_analysis():
    print("Loading data and model for SHAP...")
    data_dir = Config.PROCESSED_DATA_DIR
    
    # Load Data
    X_test = torch.load(os.path.join(data_dir, 'test_X.pt')).numpy()
    exog_test = torch.load(os.path.join(data_dir, 'test_exog.pt')).numpy()
    
    # Flatten for SHAP: Combine Sequence and Exog
    # X_test: (Samples, 12, 1) -> (Samples, 12)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    # Combine: (Samples, 13)
    data_test = np.hstack([X_test_flat, exog_test])
    
    # Load Model
    global model
    model = HybridLSTMModel(
        input_size=Config.INPUT_SIZE,
        hidden_size=Config.HIDDEN_SIZE,
        num_layers=Config.NUM_LAYERS,
        output_size=Config.OUTPUT_SIZE,
        exog_size=Config.EXOG_SIZE
    )
    model.load_state_dict(torch.load(os.path.join(Config.MODEL_DIR, 'hybrid_lstm_best.pth')))
    model.eval()
    
    # Initialize SHAP KernelExplainer
    # Use a background dataset (e.g., first 50 samples or K-means summary)
    # KernelExplainer is slow, so we use a small background and explain a subset.
    background = shap.kmeans(data_test, 10) 
    explainer = shap.KernelExplainer(predict_wrapper, background)
    
    # Explain a subset of test data (e.g., 50 samples)
    print("Calculating SHAP values (this may take a moment)...")
    shap_values = explainer.shap_values(data_test[:50])
    
    # Feature Names
    feature_names = [f'Lag_{i+1}' for i in range(Config.SEQUENCE_LENGTH)] + ['Month']
    
    # Summary Plot
    plt.figure()
    shap.summary_plot(shap_values, data_test[:50], feature_names=feature_names, show=False)
    plt.title('SHAP Feature Importance (Hybrid LSTM)')
    plt.tight_layout()
    plt.savefig('shap_summary_plot.png')
    print("SHAP summary plot saved to shap_summary_plot.png")
    
    # Bar Plot
    plt.figure()
    shap.summary_plot(shap_values, data_test[:50], feature_names=feature_names, plot_type="bar", show=False)
    plt.title('SHAP Feature Importance Bar (Hybrid LSTM)')
    plt.tight_layout()
    plt.savefig('shap_bar_plot.png')
    print("SHAP bar plot saved to shap_bar_plot.png")

if __name__ == "__main__":
    try:
        run_shap_analysis()
    except Exception as e:
        print(f"Error during SHAP analysis: {e}")
