import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
from models import LSTMModel

def load_data(data_dir='data/processed'):
    X_train = torch.load(os.path.join(data_dir, 'train_X.pt'))
    y_train = torch.load(os.path.join(data_dir, 'train_y.pt'))
    X_val = torch.load(os.path.join(data_dir, 'val_X.pt'))
    y_val = torch.load(os.path.join(data_dir, 'val_y.pt'))
    return X_train, y_train, X_val, y_val

def train_model(model, train_loader, val_loader, num_epochs=100, learning_rate=0.001, patience=10):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                loss = criterion(outputs.squeeze(), y_batch)
                val_loss += loss.item() * X_batch.size(0)
        
        val_loss /= len(val_loader.dataset)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'models/lstm_best.pth')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    print(f"Training complete. Best Val Loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    os.makedirs('models', exist_ok=True)
    
    try:
        X_train, y_train, X_val, y_val = load_data()
        print(f"Loaded data: Train X shape: {X_train.shape}, Val X shape: {X_val.shape}")
        
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        # Hyperparameters
        input_size = 1
        hidden_size = 50
        num_layers = 2
        output_size = 1
        
        model = LSTMModel(input_size, hidden_size, num_layers, output_size)
        
        train_model(model, train_loader, val_loader)
        
    except Exception as e:
        print(f"An error occurred: {e}")
