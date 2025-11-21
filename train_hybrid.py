import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
from models import HybridLSTMModel
from config import Config

def load_data():
    data_dir = Config.PROCESSED_DATA_DIR
    X_train = torch.load(os.path.join(data_dir, 'train_X.pt'))
    y_train = torch.load(os.path.join(data_dir, 'train_y.pt'))
    exog_train = torch.load(os.path.join(data_dir, 'train_exog.pt'))
    
    X_val = torch.load(os.path.join(data_dir, 'val_X.pt'))
    y_val = torch.load(os.path.join(data_dir, 'val_y.pt'))
    exog_val = torch.load(os.path.join(data_dir, 'val_exog.pt'))
    
    return X_train, y_train, exog_train, X_val, y_val, exog_val

def train_model(model, train_loader, val_loader):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    print(f"Starting training for {Config.NUM_EPOCHS} epochs...")
    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        train_loss = 0.0
        for X_batch, exog_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch, exog_batch)
            loss = criterion(outputs.squeeze(), y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, exog_batch, y_batch in val_loader:
                outputs = model(X_batch, exog_batch)
                loss = criterion(outputs.squeeze(), y_batch)
                val_loss += loss.item() * X_batch.size(0)
        
        val_loss /= len(val_loader.dataset)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{Config.NUM_EPOCHS}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(Config.MODEL_DIR, 'hybrid_lstm_best.pth'))
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= Config.PATIENCE:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    print(f"Training complete. Best Val Loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    os.makedirs(Config.MODEL_DIR, exist_ok=True)
    
    try:
        X_train, y_train, exog_train, X_val, y_val, exog_val = load_data()
        print(f"Loaded data: Train X: {X_train.shape}, Exog: {exog_train.shape}")
        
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
        
    except Exception as e:
        print(f"An error occurred: {e}")
