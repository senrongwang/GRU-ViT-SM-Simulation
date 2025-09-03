# gru_train.py
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import config
from data_utils import load_and_preprocess_data, PixelWiseSequenceDataset, EarlyStopping
from gru_model import GRUModel


def train_gru(sequence_length=10, lead_time=3, save_path='gru_model.pth'):
    features, _, targets_nonan, train_idx, val_idx, _, _ = load_and_preprocess_data()

    # Reshape for PixelWiseSequenceDataset: (T, C, H, W) -> (H*W, T, C)
    T, C, H, W = features.shape
    features_pixelwise = features.transpose(0, 2, 3, 1).reshape(T, H * W, C).transpose(1, 0, 2)
    targets_pixelwise = targets_nonan.squeeze(1).transpose(0, 2, 1).reshape(T, H * W).T
    targets_pixelwise = np.expand_dims(targets_pixelwise, axis=-1)

    train_features = features_pixelwise[:, train_idx, :]
    train_targets = targets_pixelwise[:, train_idx, :]
    val_features = features_pixelwise[:, val_idx, :]
    val_targets = targets_pixelwise[:, val_idx, :]

    train_dataset = PixelWiseSequenceDataset(train_features, train_targets, sequence_length, lead_time)
    val_dataset = PixelWiseSequenceDataset(val_features, val_targets, sequence_length, lead_time)

    train_loader = DataLoader(train_dataset, batch_size=100000, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=100000, shuffle=False)

    model = GRUModel(input_dim=C, hidden_dim=64, num_layers=2, output_dim=1, dropout_prob=0.2).to(config.DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    early_stopping = EarlyStopping(patience=10, verbose=True, path=save_path)

    num_epochs = 50
    # --- 4. 训练循环 ---
    print("开始训练...")
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for seq, target in progress_bar:
            seq, target = seq.to(DEVICE), target.to(DEVICE)

            optimizer.zero_grad()
            output = model(seq)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})

        avg_train_loss = total_loss / len(train_loader)

        # --- 验证循环 ---
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for seq, target in val_loader:
                seq, target = seq.to(DEVICE), target.to(DEVICE)
                output = model(seq)
                loss = criterion(output, target)
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)

        print(f"Epoch {epoch+1}/{EPOCHS} -> Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    torch.save(model.state_dict(), save_path)
    print(f"GRU Model training complete and saved to {save_path}")


if __name__ == '__main__':
    train_gru()
