# cnn_test.py
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import r2_score
from tqdm.auto import tqdm
from cnn_model import CNNModel
from data_utils import load_and_preprocess_data
import config


def test_cnn(model_path='cnn_model.pth'):
    features, targets, _, _, _, test_idx, target_scaler = load_and_preprocess_data()

    test_features = torch.from_numpy(features[test_idx]).float()
    test_targets_nan = torch.from_numpy(targets[test_idx]).float()

    # 计算用于评估的真实目标均值
    test_targets_mean = torch.nanmean(test_targets_nan, dim=[2, 3])

    test_dataset = TensorDataset(test_features, test_targets_mean)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    model = CNNModel(input_channels=config.TOTAL_CHANNELS, num_classes=1).to(config.DEVICE)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    all_preds_scaled = []
    all_targets_scaled = []
    with torch.no_grad():
        for features_batch, targets_batch in tqdm(test_loader, desc="Testing CNN"):
            features_batch = features_batch.to(config.DEVICE)
            outputs = model(features_batch)
            all_preds_scaled.append(outputs.cpu().numpy())
            all_targets_scaled.append(targets_batch.cpu().numpy())

    all_preds_scaled = np.concatenate(all_preds_scaled).flatten()
    all_targets_scaled = np.concatenate(all_targets_scaled).flatten()

    # 过滤掉 NaN 目标
    valid_indices = ~np.isnan(all_targets_scaled)

    # 反归一化
    preds_rescaled = target_scaler.inverse_transform(all_preds_scaled[valid_indices].reshape(-1, 1)).flatten()
    targets_rescaled = target_scaler.inverse_transform(all_targets_scaled[valid_indices].reshape(-1, 1)).flatten()

    r2 = r2_score(targets_rescaled, preds_rescaled)
    print(f"CNN Model R^2 on Test Set: {r2:.4f}")


if __name__ == '__main__':
    test_cnn()