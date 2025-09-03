# gru_test.py
import torch
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import r2_score
from tqdm.auto import tqdm
from gru_model import GRUModel
from data_utils import load_and_preprocess_data, PixelWiseSequenceDataset
import config


def test_gru(model_path='gru_model.pth', sequence_length=10, lead_time=3):
    """
    加载测试数据集并评估已训练的 GRU 模型。

    Args:
        model_path (str): 已训练模型的路径。
        sequence_length (int): 输入序列的时间步长。
        lead_time (int): 从输入序列结束到目标时间的提前期。
    """
    # 1. 加载并预处理数据
    # 我们需要原始的带NaN的目标(targets)来进行准确的R2评估
    features, targets, _, _, _, test_idx, target_scaler = load_and_preprocess_data()

    # 2. 准备数据格式以适应 PixelWiseSequenceDataset
    # (T, C, H, W) -> (H*W, T, C)
    T, C, H, W = features.shape
    features_pixelwise = features.transpose(0, 2, 3, 1).reshape(T, H * W, C).transpose(1, 0, 2)
    # 目标也需要同样的处理
    targets_pixelwise = targets.squeeze(1).transpose(0, 2, 1).reshape(T, H * W).T
    targets_pixelwise = np.expand_dims(targets_pixelwise, axis=-1)

    # 3. 使用测试索引选择数据
    test_features = features_pixelwise[:, test_idx, :]
    test_targets = targets_pixelwise[:, test_idx, :]

    # 4. 创建数据集和数据加载器
    test_dataset = PixelWiseSequenceDataset(test_features, test_targets, sequence_length, lead_time)
    test_loader = DataLoader(test_dataset, batch_size=100000, shuffle=False, num_workers=2)

    print(f"Using device: {config.DEVICE}")

    # 5. 加载模型
    model = GRUModel(
        input_dim=C,
        hidden_dim=64,
        num_layers=2,
        output_dim=1,
        dropout_prob=0.2
    ).to(config.DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    model.eval()

    # 6. 执行评估
    all_preds_scaled = []
    all_targets_scaled = []
    with torch.no_grad():
        for seq, target in tqdm(test_loader, desc="Testing GRU"):
            seq = seq.to(config.DEVICE)
            output = model(seq)
            all_preds_scaled.append(output.cpu().numpy())
            all_targets_scaled.append(target.cpu().numpy())

    # 7. 处理结果
    all_preds_scaled = np.concatenate(all_preds_scaled).flatten()
    all_targets_scaled = np.concatenate(all_targets_scaled).flatten()

    # 过滤掉原始目标中的 NaN 值，这是评估真实性能的关键
    valid_indices = ~np.isnan(all_targets_scaled)

    if np.sum(valid_indices) == 0:
        print("警告: 测试集中没有有效的目标值可用于评估。")
        return

    # 仅对有效值进行反归一化
    preds_rescaled = target_scaler.inverse_transform(all_preds_scaled[valid_indices].reshape(-1, 1)).flatten()
    targets_rescaled = target_scaler.inverse_transform(all_targets_scaled[valid_indices].reshape(-1, 1)).flatten()

    # 计算 R^2 分数
    r2 = r2_score(targets_rescaled, preds_rescaled)
    print(f"GRU Model R^2 on Test Set: {r2:.4f}")


if __name__ == '__main__':
    test_gru(model_path='gru_model.pth')