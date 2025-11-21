import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from preprocessing import load_and_process_data, save_processed_data
from train_hybrid import load_data, train_model
from evaluate import evaluate_models
from models import HybridLSTMModel
from config import Config
from torch.utils.data import DataLoader, TensorDataset
import torch

def run_pipeline():
    print("========================================")
    print("   ELECTRICITY FORECASTING PIPELINE     ")
    print("========================================")
    
    # 1. Preprocessing
    print("\n[Step 1] Preprocessing Data...")
    X, y, X_exog, dates, scaler = load_and_process_data()
    save_processed_data(X, y, X_exog, dates, scaler)
    
    # 2. Training
    print("\n[Step 2] Training Hybrid Model...")
    X_train, y_train, exog_train, X_val, y_val, exog_val = load_data()
    
    train_dataset = TensorDataset(X_train, exog_train, y_train)
    val_dataset = TensorDataset(X_val, exog_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    model = HybridLSTMModel(
        input_size=Config.INPUT_SIZE,
        hidden_size=Config.HIDDEN_SIZE,
        num_layers=Config.NUM_LAYERS,
        output_size=Config.OUTPUT_SIZE,
        exog_size=Config.EXOG_SIZE
    )
    
    train_model(model, train_loader, val_loader)
    
    # 3. Evaluation
    print("\n[Step 3] Evaluating Model...")
    evaluate_models()
    
    print("\nPipeline Completed Successfully!")

if __name__ == "__main__":
    run_pipeline()
