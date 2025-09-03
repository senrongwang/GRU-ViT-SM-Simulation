# data_utils_raster.py
import numpy as np
import rasterio
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from tqdm.auto import tqdm
from pyproj import Proj, transform as pyproj_transform
import os
import config  # 引入配置文件


def load_raster(path, num_expected_bands=None):
    """将栅格文件加载为 numpy 数组。"""
    if not os.path.exists(path):
        print(f"错误: 文件未找到 {path}")
        return None, None, None
    try:
        with rasterio.open(path) as src:
            data = src.read().astype(np.float32)
            nodata = src.nodata
            if nodata is not None:
                data[data == nodata] = np.nan
            print(f"已加载 {os.path.basename(path)} -> 形状: {data.shape}")
            if num_expected_bands and data.shape[0] != num_expected_bands:
                print(
                    f"警告: 在 {os.path.basename(path)} 中期望 {num_expected_bands} 个波段, 实际找到 {data.shape[0]} 个。")
            if data.ndim == 2:
                data = data[np.newaxis, ...]
            return data, src.transform, src.crs
    except Exception as e:
        print(f"加载 {path} 时发生意外错误: {e}")
        return None, None, None


def pad_data(data, padded_h, padded_w, pad_value=np.nan):
    """填充数据 (C, H, W) 或 (H, W) 的空间维度 (H, W)。"""
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    C, H, W = data.shape
    pad_h = padded_h - H
    pad_w = padded_w - W
    if pad_h < 0 or pad_w < 0:
        raise ValueError(f"填充尺寸 ({padded_h}, {padded_w}) 小于原始尺寸 ({H}, {W}).")
    padding_config = ((0, 0), (0, pad_h), (0, pad_w))
    padded_data = np.pad(data, padding_config, mode='constant', constant_values=pad_value)
    return padded_data


def load_and_preprocess_data():
    """执行完整的数据加载和预处理流程。"""
    print("\n--- 开始加载和预处理数据 ---")
    pet_data, raster_transform, raster_crs = load_raster(config.pet_path, config.NUM_TIMESTEPS)
    ndvi_data, _, _ = load_raster(config.ndvi_path, config.NUM_TIMESTEPS)
    pre_data, _, _ = load_raster(config.pre_path, config.NUM_TIMESTEPS)
    sm_target, _, _ = load_raster(config.sm_path, config.NUM_TIMESTEPS)
    landcover_data, _, _ = load_raster(config.landcover_path, 1)
    dsa_data, _, _ = load_raster(config.dsa_path, 3)

    if any(d is None for d in [pet_data, ndvi_data, pre_data, sm_target, landcover_data, dsa_data]):
        raise RuntimeError("一个或多个数据文件加载失败，请检查路径和文件。")

    print("\n生成经纬度坐标网格...")
    if raster_transform is None or raster_crs is None:
        raise ValueError("无法从TIF文件中获取地理参考信息，无法生成经纬度坐标。")
    cols, rows = np.meshgrid(np.arange(config.ORIG_IMG_W), np.arange(config.ORIG_IMG_H))
    x_coords = raster_transform.a * cols + raster_transform.b * rows + raster_transform.c
    y_coords = raster_transform.d * cols + raster_transform.e * rows + raster_transform.f
    in_proj = Proj(str(raster_crs))
    out_proj = Proj('epsg:4326')
    lon_grid, lat_grid = pyproj_transform(in_proj, out_proj, x_coords, y_coords, always_xy=True)
    lon_data = lon_grid.astype(np.float32)[np.newaxis, ...]
    lat_data = lat_grid.astype(np.float32)[np.newaxis, ...]

    print("\n准备并堆叠特征...")
    landcover_expanded = np.repeat(landcover_data[np.newaxis, ...], config.NUM_TIMESTEPS, axis=0)
    dsa_expanded = np.repeat(dsa_data[np.newaxis, ...], config.NUM_TIMESTEPS, axis=0)
    lon_expanded = np.repeat(lon_data[np.newaxis, ...], config.NUM_TIMESTEPS, axis=0)
    lat_expanded = np.repeat(lat_data[np.newaxis, ...], config.NUM_TIMESTEPS, axis=0)

    time_encoding = np.linspace(0, 1, config.NUM_TIMESTEPS, dtype=np.float32)[:, np.newaxis, np.newaxis, np.newaxis]
    time_encoding_expanded = np.broadcast_to(time_encoding,
                                             (config.NUM_TIMESTEPS, 1, config.ORIG_IMG_H, config.ORIG_IMG_W))

    dynamic_inputs = np.concatenate([
        pet_data[:, np.newaxis, ...], ndvi_data[:, np.newaxis, ...], pre_data[:, np.newaxis, ...],
        sm_target[:, np.newaxis, ...], time_encoding_expanded
    ], axis=1)

    static_inputs = np.concatenate([
        landcover_expanded, dsa_expanded, lon_expanded, lat_expanded
    ], axis=1)

    print("\n填充数据...")
    dynamic_padded = np.full((config.NUM_TIMESTEPS, config.NUM_DYNAMIC_CHANNELS, config.PADDED_H, config.PADDED_W),
                             np.nan, dtype=np.float32)
    static_padded = np.full((config.NUM_TIMESTEPS, config.NUM_STATIC_CHANNELS, config.PADDED_H, config.PADDED_W),
                            np.nan, dtype=np.float32)
    target_padded = np.full((config.NUM_TIMESTEPS, 1, config.PADDED_H, config.PADDED_W), np.nan, dtype=np.float32)

    for t in tqdm(range(config.NUM_TIMESTEPS), desc="Padding Data"):
        dynamic_padded[t] = pad_data(dynamic_inputs[t], config.PADDED_H, config.PADDED_W)
        static_padded[t] = pad_data(static_inputs[t], config.PADDED_H, config.PADDED_W)
        target_padded[t] = pad_data(sm_target[t], config.PADDED_H, config.PADDED_W)

    # 划分数据集
    num_train = int(config.NUM_TIMESTEPS * config.TRAIN_RATIO)
    num_val = int(config.NUM_TIMESTEPS * config.VAL_RATIO)
    indices = np.arange(config.NUM_TIMESTEPS)
    train_indices = indices[:num_train]
    val_indices = indices[num_train:num_train + num_val]
    test_indices = indices[num_train + num_val:]

    print("\n归一化数据...")
    dynamic_scalers = [StandardScaler() for _ in range(config.NUM_DYNAMIC_CHANNELS)]
    dynamic_scaled = np.zeros_like(dynamic_padded)
    for i in range(config.NUM_DYNAMIC_CHANNELS):
        data_to_fit = dynamic_padded[train_indices, i, :, :].reshape(-1, 1)
        filtered_data = data_to_fit[~np.isnan(data_to_fit)]
        if filtered_data.size > 0:
            dynamic_scalers[i].fit(filtered_data.reshape(-1, 1))
            valid_mask = ~np.isnan(dynamic_padded[:, i, ...])
            flat_data = dynamic_padded[:, i, ...][valid_mask].reshape(-1, 1)
            dynamic_scaled[:, i, ...][valid_mask] = dynamic_scalers[i].transform(flat_data).flatten()

    static_scalers = [StandardScaler() for _ in range(config.NUM_STATIC_CHANNELS)]
    static_scaled = np.zeros_like(static_padded)
    for i in range(config.NUM_STATIC_CHANNELS):
        data_to_fit = static_padded[train_indices, i, :, :].reshape(-1, 1)
        filtered_data = data_to_fit[~np.isnan(data_to_fit)]
        if filtered_data.size > 0:
            static_scalers[i].fit(filtered_data.reshape(-1, 1))
            valid_mask = ~np.isnan(static_padded[:, i, ...])
            flat_data = static_padded[:, i, ...][valid_mask].reshape(-1, 1)
            static_scaled[:, i, ...][valid_mask] = static_scalers[i].transform(flat_data).flatten()

    target_scaler = MinMaxScaler()
    data_to_fit_target = target_padded[train_indices].reshape(-1, 1)
    filtered_target_data = data_to_fit_target[~np.isnan(data_to_fit_target)]
    target_scaled = np.full_like(target_padded, np.nan)
    if filtered_target_data.size > 0:
        target_scaler.fit(filtered_target_data.reshape(-1, 1))
        valid_mask = ~np.isnan(target_padded)
        target_scaled[valid_mask] = target_scaler.transform(target_padded[valid_mask].reshape(-1, 1)).flatten()

    all_features_scaled = np.concatenate([dynamic_scaled, static_scaled], axis=1)
    all_features_scaled = np.nan_to_num(all_features_scaled, nan=0.0)  # 使用 0 填充 NaN
    target_scaled_nonan = np.nan_to_num(target_scaled, nan=0.0)  # 仅用于训练

    print("数据处理完成。")
    return all_features_scaled, target_scaled, target_scaled_nonan, train_indices, val_indices, test_indices, target_scaler


# 沿用之前的自定义 Dataset/DataGenerator 类，以支持 GRU 和 ViT
from torch.utils.data import Dataset


class PixelWiseSequenceDataset(Dataset):
    def __init__(self, features, targets, sequence_length, lead_time=1):
        self.features = features
        self.targets = targets
        self.sequence_length = sequence_length
        self.lead_time = lead_time
        self.num_pixels, self.num_timesteps, self.num_features = features.shape
        self.num_time_windows = self.num_timesteps - self.sequence_length - self.lead_time + 1
        if self.num_time_windows < 1:
            raise ValueError("sequence_length + lead_time is too large for the number of timesteps.")

    def __len__(self):
        return self.num_pixels * self.num_time_windows

    def __getitem__(self, idx):
        pixel_idx = idx // self.num_time_windows
        time_window_idx = idx % self.num_time_windows
        start_time = time_window_idx
        end_time = time_window_idx + self.sequence_length
        target_time = end_time - 1 + self.lead_time

        feature_seq = self.features[pixel_idx, start_time:end_time, :]
        target_val = self.targets[pixel_idx, target_time, :]
        # 确保返回的是 Torch Tensors
        return torch.from_numpy(feature_seq).float(), torch.from_numpy(target_val).float()


class SpatioTemporalDataGenerator(Dataset):
    def __init__(self, features, targets, num_timesteps_in, num_timesteps_out, lead_time):
        self.features = features
        self.targets = targets
        self.num_timesteps_in = num_timesteps_in
        self.num_timesteps_out = num_timesteps_out
        self.lead_time = lead_time
        self.total_timesteps = features.shape[0]
        self.num_samples = self.total_timesteps - (num_timesteps_in + lead_time + num_timesteps_out) + 1

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        start_idx = idx
        end_idx_in = start_idx + self.num_timesteps_in
        start_idx_out = end_idx_in + self.lead_time
        end_idx_out = start_idx_out + self.num_timesteps_out

        X = self.features[start_idx:end_idx_in]
        y = self.targets[start_idx_out:end_idx_out]

        return torch.from_numpy(X).float(), torch.from_numpy(y).float()


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""

    def __init__(self, patience=10, verbose=False, delta=0, path='checkpoint.pt'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss
