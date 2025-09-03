# cnn_train.py
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from cnn_model import CNNModel
from data_utils import load_and_preprocess_data, EarlyStopping
import config


def train_cnn(save_path='cnn_model.pt'):
    # 加载和预处理数据
    features, _, targets_nonan, train_idx, val_idx, _, _ = load_and_preprocess_data()

    train_features = torch.from_numpy(features[train_idx]).float()
    train_targets = torch.from_numpy(targets_nonan[train_idx]).float()
    val_features = torch.from_numpy(features[val_idx]).float()
    val_targets = torch.from_numpy(targets_nonan[val_idx]).float()

    # 目标从 (B, 1, H, W) -> (B, 1)，预测整个图像的平均值
    train_targets_mean = torch.nanmean(train_targets, dim=[2, 3])
    val_targets_mean = torch.nanmean(val_targets, dim=[2, 3])

    train_dataset = TensorDataset(train_features, train_targets_mean)
    val_dataset = TensorDataset(val_features, val_targets_mean)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    print(f"Using device: {config.DEVICE}")
    model = CNNModel(input_channels=config.TOTAL_CHANNELS, num_classes=1).to(config.DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    early_stopping = EarlyStopping(patience=10, verbose=True, path=save_path)

    num_epochs = 50
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")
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

        print(f"Epoch {epoch + 1}/{num_epochs} -> Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    torch.save(model.state_dict(), save_path)
    print(f"CNN Model training complete and saved to {save_path}")


if __name__ == '__main__':
    train_cnn()
