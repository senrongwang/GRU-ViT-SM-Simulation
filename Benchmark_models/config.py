# config.py
import torch
import math
import os

# ==============================================================================
# --- 1. 配置参数 ---
# ==============================================================================

# 数据目录
data_dir = './' # 假设数据在当前目录, 请根据您的实际情况修改

# 文件路径
pet_path = os.path.join(data_dir, 'PET_1721.tif')
ndvi_path = os.path.join(data_dir, 'MODIS_NDVI_1721.tif')
sm_path = os.path.join(data_dir, 'SMAP_Daily_Mean_Moisture_2017_2021_9km.tif') # 目标变量
landcover_path = os.path.join(data_dir, 'Landcover_2019_9km.tif')
dsa_path = os.path.join(data_dir, 'DEM_Slope_Aspect_9km.tif')
pre_path = os.path.join(data_dir, 'CHIRPS_Precip_1721_9km.tif')

# 图像和时间维度
ORIG_IMG_H, ORIG_IMG_W = 130, 170
NUM_TIMESTEPS = 1826

# 计算填充尺寸
PATCH_SIZE = 16 # 为ViT设置
PADDED_H = math.ceil(ORIG_IMG_H / PATCH_SIZE) * PATCH_SIZE
PADDED_W = math.ceil(ORIG_IMG_W / PATCH_SIZE) * PATCH_SIZE

# 通道数定义
# 动态: PET, NDVI, Precip, TimeEncoding, Prev_SM (注意: 您的代码中将SM作为动态特征之一)
NUM_DYNAMIC_CHANNELS = 5
# 静态: Landcover, DEM, Slope, Aspect, Lon, Lat
NUM_STATIC_CHANNELS = 6
TOTAL_CHANNELS = NUM_DYNAMIC_CHANNELS + NUM_STATIC_CHANNELS

# 训练划分比例
TRAIN_RATIO = 0.65
VAL_RATIO = 0.175

# 设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"使用的设备: {DEVICE}")
print(f"原始图像尺寸: ({ORIG_IMG_H}, {ORIG_IMG_W})")
print(f"填充后图像尺寸: ({PADDED_H}, {PADDED_W})")