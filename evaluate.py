import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os
from models import HybridLSTMModel
from config import Config

def plot_lift_chart(y_true, predictions_dict, save_path='lift_chart.png'):
    """
    Generates a Decile Lift Chart.
    """
    df = pd.DataFrame({'Actual': y_true.flatten()})
    df['Decile'] = pd.qcut(df['Actual'], 10, labels=False, duplicates='drop')
    decile_stats = df.groupby('Decile')['Actual'].mean().reset_index()
    
    plt.figure(figsize=(10, 6))
    plt.plot(decile_stats['Decile'], decile_stats['Actual'], label='Actual', color='black', linewidth=2, marker='o')
    
    for name, y_pred in predictions_dict.items():
        df[name] = y_pred.flatten()
        model_stats = df.groupby('Decile')[name].mean().reset_index()
        plt.plot(model_stats['Decile'], model_stats[name], label=name, marker='x')
        
    plt.title('Lift Chart (Decile Analysis)')
    plt.xlabel('Decile (Low to High Demand)')
    plt.ylabel('Average Electricity Generation (GWh)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(range(10), [f'{i+1}0%' for i in range(10)])
    plt.savefig(save_path)
    print(f"Lift chart saved to {save_path}")

def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # Handle division by zero for MAPE
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    # SMAPE
    smape = 100/len(y_true) * np.sum(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))
    
    # WAPE
    wape = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100
    
    return mae, rmse, mape, smape, wape

def evaluate_models():
    print("Loading data and models...")
    data_dir = Config.PROCESSED_DATA_DIR
    
    # Load Data
    X_test = torch.load(os.path.join(data_dir, 'test_X.pt'))
    y_test = torch.load(os.path.join(data_dir, 'test_y.pt'))
    exog_test = torch.load(os.path.join(data_dir, 'test_exog.pt'))
    scaler = joblib.load(os.path.join(data_dir, 'scaler.pkl'))
    
    # Load Hybrid Model
    hybrid_model = HybridLSTMModel(
        input_size=Config.INPUT_SIZE,
        hidden_size=Config.HIDDEN_SIZE,
        num_layers=Config.NUM_LAYERS,
        output_size=Config.OUTPUT_SIZE,
        exog_size=Config.EXOG_SIZE
    )
    hybrid_model.load_state_dict(torch.load(os.path.join(Config.MODEL_DIR, 'hybrid_lstm_best.pth')))
    hybrid_model.eval()
    
    # Predictions
    with torch.no_grad():
        hybrid_pred = hybrid_model(X_test, exog_test).numpy()
        y_true = y_test.numpy().reshape(-1, 1)
    
    # Inverse Transform
    if Config.USE_LOG_TRANSFORM:
        hybrid_pred_inv = np.expm1(scaler.inverse_transform(hybrid_pred))
        y_true_inv = np.expm1(scaler.inverse_transform(y_true))
    else:
        hybrid_pred_inv = scaler.inverse_transform(hybrid_pred)
        y_true_inv = scaler.inverse_transform(y_true)
        
    # Random Baseline
    random_pred_inv = np.random.permutation(y_true_inv)
    
    # Metrics
    hybrid_mae, hybrid_rmse, hybrid_mape, hybrid_smape, hybrid_wape = calculate_metrics(y_true_inv, hybrid_pred_inv)
    rand_mae, rand_rmse, rand_mape, rand_smape, rand_wape = calculate_metrics(y_true_inv, random_pred_inv)
    
    print("\nEvaluation Results:")
    print(f"{'Model':<15} {'MAE':<10} {'RMSE':<10} {'MAPE (%)':<15} {'SMAPE (%)':<15} {'WAPE (%)':<15}")
    print("-" * 85)
    print(f"{'Hybrid LSTM':<15} {hybrid_mae:.2f} {hybrid_rmse:.2f} {hybrid_mape:.2f} {hybrid_smape:.2f} {hybrid_wape:.2f}")
    print(f"{'Random':<15} {rand_mae:.2f} {rand_rmse:.2f} {rand_mape:.2f} {rand_smape:.2f} {rand_wape:.2f}")
    
    # Lift Chart
    predictions = {
        'Hybrid LSTM': hybrid_pred_inv,
        'Random': random_pred_inv
    }
    plot_lift_chart(y_true_inv, predictions)

if __name__ == "__main__":
    try:
        evaluate_models()
    except Exception as e:
        print(f"Error during evaluation: {e}")
