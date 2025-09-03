# Dataloader_GRU_ViT_model.py

import os
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from pyproj import Proj, transform as pyproj_transform
from tqdm.auto import tqdm
import config


# --- Helper Functions for Data Loading ---

def load_raster(path, num_expected_bands=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Error: File not found {path}")
    with rasterio.open(path) as src:
        data = src.read().astype(np.float32)
        nodata = src.nodata
        if nodata is not None:
            data[data == nodata] = np.nan
        if data.ndim == 2:
            data = data[np.newaxis, ...]
        return data, src.transform, src.crs


def pad_data(data, padded_h, padded_w):
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    C, H, W = data.shape
    pad_h = padded_h - H
    pad_w = padded_w - W
    if pad_h < 0 or pad_w < 0:
        raise ValueError(f"Padding dimensions must be >= original dimensions.")
    padding_config = ((0, 0), (0, pad_h), (0, pad_w))
    return np.pad(data, padding_config, mode='reflect')


def create_patch_samples(indices_set, targets, full_dims, crop_size, seq_len, stride):
    samples = []
    T, C, H, W = full_dims
    orig_H, orig_W = config.ORIG_IMG_H, config.ORIG_IMG_W

    for t in tqdm(indices_set, desc="Scanning Timesteps"):
        if t + seq_len >= T:
            continue
        target_t = t + seq_len
        for r in range(0, orig_H - crop_size + 1, stride):
            for c in range(0, orig_W - crop_size + 1, stride):
                center_r, center_c = r + crop_size // 2, c + crop_size // 2
                if not np.isnan(targets[target_t, 0, center_r, center_c]):
                    samples.append((t, r, c))
    print(f"Created {len(samples)} valid patch samples.")
    return samples


# --- PyTorch Dataset Class ---

class Patch2Patch_SequenceDataset(Dataset):
    def __init__(self, features, targets, target_mask, sample_coords, crop_size, seq_len, lead_time=1):
        self.features = features
        self.targets = targets
        self.target_mask = target_mask
        self.crop_size = crop_size
        self.seq_len = seq_len
        self.lead_time = lead_time
        self.valid_coords = []

        num_timesteps = self.features.shape[0]
        for t, r, c in sample_coords:
            target_t = (t + self.seq_len - 1) + self.lead_time
            if target_t < num_timesteps:
                self.valid_coords.append((t, r, c))

    def __len__(self):
        return len(self.valid_coords)

    def __getitem__(self, idx):
        t, r, c = self.valid_coords[idx]
        feature_patch_seq = self.features[t:t + self.seq_len, :, r:r + self.crop_size, c:c + self.crop_size]
        target_t = (t + self.seq_len - 1) + self.lead_time
        target_patch = self.targets[target_t, :, r:r + self.crop_size, c:c + self.crop_size]
        mask_patch = self.target_mask[target_t, :, r:r + self.crop_size, c:c + self.crop_size]
        return (torch.from_numpy(feature_patch_seq).float(),
                torch.from_numpy(target_patch).float(),
                torch.from_numpy(mask_patch).bool(),
                idx)


# --- Main Data Preparation Pipeline ---

def prepare_data():
    print("--- Starting Data Loading and Preprocessing ---")
    # Load all raster data
    pet_data, transform, crs = load_raster(config.PET_PATH, config.NUM_TIMESTEPS)
    ndvi_data, _, _ = load_raster(config.NDVI_PATH, config.NUM_TIMESTEPS)
    pre_data, _, _ = load_raster(config.PRE_PATH, config.NUM_TIMESTEPS)
    lai_data, _, _ = load_raster(config.LAI_PATH, config.NUM_TIMESTEPS)
    sm_target, _, _ = load_raster(config.SM_PATH, config.NUM_TIMESTEPS)
    landcover_data, _, _ = load_raster(config.LANDCOVER_PATH, 1)
    dsa_data, _, _ = load_raster(config.DSA_PATH, 3)

    # Generate coordinate grids
    cols, rows = np.meshgrid(np.arange(config.ORIG_IMG_W), np.arange(config.ORIG_IMG_H))
    x_coords, y_coords = rasterio.transform.xy(transform, rows, cols)
    in_proj, out_proj = Proj(crs), Proj('epsg:4326')
    lon_grid, lat_grid = pyproj_transform(in_proj, out_proj, np.array(x_coords), np.array(y_coords), always_xy=True)
    lon_data = lon_grid.astype(np.float32)[np.newaxis, ...]
    lat_data = lat_grid.astype(np.float32)[np.newaxis, ...]

    # Stack features
    time_encoding = np.broadcast_to(
        np.linspace(0, 1, config.NUM_TIMESTEPS, dtype=np.float32)[:, np.newaxis, np.newaxis, np.newaxis],
        (config.NUM_TIMESTEPS, 1, config.ORIG_IMG_H, config.ORIG_IMG_W))
    dynamic_inputs = np.stack([pet_data, ndvi_data, pre_data, lai_data, sm_target], axis=1)  # T, C, H, W
    dynamic_inputs_with_time = np.concatenate([dynamic_inputs, time_encoding[:, :, :, :]], axis=1)

    static_inputs = np.concatenate([
        np.repeat(landcover_data[np.newaxis, ...], config.NUM_TIMESTEPS, axis=0),
        np.repeat(dsa_data[np.newaxis, ...], config.NUM_TIMESTEPS, axis=0),
        np.repeat(lon_data[np.newaxis, ...], config.NUM_TIMESTEPS, axis=0),
        np.repeat(lat_data[np.newaxis, ...], config.NUM_TIMESTEPS, axis=0)
    ], axis=1)

    # Handle NaNs by filling with channel-wise mean
    for data in [dynamic_inputs_with_time, static_inputs]:
        for i in range(data.shape[1]):
            channel_data = data[:, i, :, :]
            if np.isnan(channel_data).any():
                channel_mean = np.nanmean(channel_data)
                data[:, i, :, :][np.isnan(channel_data)] = channel_mean

    # Pad data
    padded_shape = (config.NUM_TIMESTEPS, config.PADDED_H, config.PADDED_W)
    dynamic_padded = np.array([pad_data(d, config.PADDED_H, config.PADDED_W) for d in dynamic_inputs_with_time])
    static_padded = np.array([pad_data(s, config.PADDED_H, config.PADDED_W) for s in static_inputs])
    target_padded = np.array([pad_data(t, config.PADDED_H, config.PADDED_W) for t in sm_target])

    # Split indices
    num_train = int(config.NUM_TIMESTEPS * config.TRAIN_RATIO)
    num_val = int(config.NUM_TIMESTEPS * config.VAL_RATIO)
    indices = np.arange(config.NUM_TIMESTEPS)
    train_indices = indices[:num_train]
    val_indices = indices[num_train:num_train + num_val]
    test_indices = indices[num_train + num_val:]

    # Scale data
    dynamic_scalers = [StandardScaler() for _ in range(config.NUM_DYNAMIC_CHANNELS)]
    dynamic_scaled = np.zeros_like(dynamic_padded)
    for i in range(config.NUM_DYNAMIC_CHANNELS):
        data_to_fit = dynamic_padded[train_indices, i, ...].reshape(-1, 1)
        dynamic_scalers[i].fit(data_to_fit)
        dynamic_scaled[:, i, ...] = dynamic_scalers[i].transform(dynamic_padded[:, i, ...].reshape(-1, 1)).reshape(
            padded_shape)

    static_scalers = [StandardScaler() for _ in range(config.NUM_STATIC_CHANNELS)]
    static_scaled = np.zeros_like(static_padded)
    for i in range(config.NUM_STATIC_CHANNELS):
        data_to_fit = static_padded[train_indices, i, ...].reshape(-1, 1)
        static_scalers[i].fit(data_to_fit)
        static_scaled[:, i, ...] = static_scalers[i].transform(static_padded[:, i, ...].reshape(-1, 1)).reshape(
            padded_shape)

    target_scaler = MinMaxScaler()
    target_scaled = np.full_like(target_padded, np.nan)
    data_to_fit_target = target_padded[train_indices].reshape(-1, 1)
    target_scaler.fit(data_to_fit_target)
    valid_mask = ~np.isnan(target_padded)
    target_scaled[valid_mask] = target_scaler.transform(target_padded[valid_mask].reshape(-1, 1)).flatten()

    all_features_scaled = np.concatenate([dynamic_scaled, static_scaled], axis=1).astype(np.float32)
    target_scaled = target_scaled.astype(np.float32)

    print("--- Data loading and preprocessing complete. ---")

    return all_features_scaled, target_scaled, target_padded, target_scaler, train_indices, val_indices, test_indices
