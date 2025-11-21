import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
import os
import joblib
from config import Config

def load_and_process_data():
    """
    Loads the dataset, filters, and creates sequences based on Config.
    """
    print("!!! STARTING PREPROCESSING !!!")
    print(f"Loading data from {Config.DATA_PATH}...")
    df = pd.read_csv(Config.DATA_PATH)

    # Filter for Total Generation (Specific to this dataset, could be generalized later)
    mask = (df['Category'] == 'Electricity generation') & \
           (df['Subcategory'] == 'Total') & \
           (df['Variable'] == 'Total Generation')
    
    df_gen = df[mask].copy()
    
    if df_gen.empty:
        raise ValueError("No data found for 'Total Generation'. Check filter criteria.")

    # Select relevant columns
    df_gen = df_gen[[Config.DATE_COLUMN, Config.STATE_COLUMN, Config.TARGET_COLUMN]]
    df_gen[Config.DATE_COLUMN] = pd.to_datetime(df_gen[Config.DATE_COLUMN])
    df_gen = df_gen.sort_values([Config.STATE_COLUMN, Config.DATE_COLUMN])

    states = df_gen[Config.STATE_COLUMN].unique()
    print(f"Found {len(states)} states.")

    all_sequences = []
    all_targets = []
    all_exogenous = []
    all_dates = []

    scaler = MinMaxScaler()
    
    # Log Transform
    if Config.USE_LOG_TRANSFORM:
        print("Applying Log Transformation (np.log1p)...")
        df_gen[Config.TARGET_COLUMN] = np.log1p(df_gen[Config.TARGET_COLUMN])
    
    # Global Scaling
    df_gen[Config.TARGET_COLUMN] = scaler.fit_transform(df_gen[[Config.TARGET_COLUMN]])

    for state in states:
        state_df = df_gen[df_gen[Config.STATE_COLUMN] == state]
        values = state_df[Config.TARGET_COLUMN].values
        
        if len(values) < Config.SEQUENCE_LENGTH + 1:
            continue
            
        # Create sequences
        for i in range(len(values) - Config.SEQUENCE_LENGTH):
            seq = values[i:i+Config.SEQUENCE_LENGTH]
            target = values[i+Config.SEQUENCE_LENGTH]
            all_sequences.append(seq)
            all_targets.append(target)
            
            # Exogenous (Month)
            target_date = state_df.iloc[i+Config.SEQUENCE_LENGTH][Config.DATE_COLUMN]
            month = target_date.month
            norm_month = (month - 1) / 11.0
            all_exogenous.append([norm_month])
            
            all_dates.append(target_date)

    X = np.array(all_sequences)
    y = np.array(all_targets)
    X_exog = np.array(all_exogenous)
    dates = np.array(all_dates)
    
    # Reshape X: (Samples, Time Steps, Features)
    X = X.reshape((X.shape[0], X.shape[1], Config.INPUT_SIZE))

    print(f"Processed data shape: X={X.shape}, X_exog={X_exog.shape}, y={y.shape}")
    return X, y, X_exog, dates, scaler

def save_processed_data(X, y, X_exog, dates, scaler):
    os.makedirs(Config.PROCESSED_DATA_DIR, exist_ok=True)
    
    dates = pd.to_datetime(dates)
    
    # Time-Based Split using Config dates
    train_mask = dates < pd.Timestamp(Config.TRAIN_END_DATE)
    val_mask = (dates >= pd.Timestamp(Config.TRAIN_END_DATE)) & (dates < pd.Timestamp(Config.VAL_END_DATE))
    test_mask = dates >= pd.Timestamp(Config.VAL_END_DATE)
    
    X_train, y_train, exog_train = X[train_mask], y[train_mask], X_exog[train_mask]
    X_val, y_val, exog_val = X[val_mask], y[val_mask], X_exog[val_mask]
    X_test, y_test, exog_test = X[test_mask], y[test_mask], X_exog[test_mask]
    
    print(f"Split Stats:")
    print(f"Train: {len(X_train)} samples")
    print(f"Val:   {len(X_val)} samples")
    print(f"Test:  {len(X_test)} samples")

    # Save Tensors
    torch.save(torch.from_numpy(X_train).float(), os.path.join(Config.PROCESSED_DATA_DIR, 'train_X.pt'))
    torch.save(torch.from_numpy(y_train).float(), os.path.join(Config.PROCESSED_DATA_DIR, 'train_y.pt'))
    torch.save(torch.from_numpy(exog_train).float(), os.path.join(Config.PROCESSED_DATA_DIR, 'train_exog.pt'))
    
    torch.save(torch.from_numpy(X_val).float(), os.path.join(Config.PROCESSED_DATA_DIR, 'val_X.pt'))
    torch.save(torch.from_numpy(y_val).float(), os.path.join(Config.PROCESSED_DATA_DIR, 'val_y.pt'))
    torch.save(torch.from_numpy(exog_val).float(), os.path.join(Config.PROCESSED_DATA_DIR, 'val_exog.pt'))
    
    torch.save(torch.from_numpy(X_test).float(), os.path.join(Config.PROCESSED_DATA_DIR, 'test_X.pt'))
    torch.save(torch.from_numpy(y_test).float(), os.path.join(Config.PROCESSED_DATA_DIR, 'test_y.pt'))
    torch.save(torch.from_numpy(exog_test).float(), os.path.join(Config.PROCESSED_DATA_DIR, 'test_exog.pt'))
    
    joblib.dump(scaler, os.path.join(Config.PROCESSED_DATA_DIR, 'scaler.pkl'))
    print(f"Data saved to {Config.PROCESSED_DATA_DIR}")

if __name__ == "__main__":
    try:
        X, y, X_exog, dates, scaler = load_and_process_data()
        save_processed_data(X, y, X_exog, dates, scaler)
    except Exception as e:
        print(f"Error: {e}")
