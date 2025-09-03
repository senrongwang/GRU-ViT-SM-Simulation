import torch
import math

# --- 1. Data and Path Configuration ---
DATA_DIR = '/content/drive/MyDrive/GEE_Exports_1721'
PET_PATH = f'{DATA_DIR}/PET_1721.tif'
NDVI_PATH = f'{DATA_DIR}/MODIS_NDVI_1721.tif'
SM_PATH = f'{DATA_DIR}/SMAP_Daily_Mean_Moisture_2017_2021_9km.tif'
LANDCOVER_PATH = f'{DATA_DIR}/Landcover_2019_9km.tif'
DSA_PATH = f'{DATA_DIR}/DEM_Slope_Aspect_9km.tif'
PRE_PATH = f'{DATA_DIR}/CHIRPS_Precip_1721_9km.tif'
LAI_PATH = f'{DATA_DIR}/SMAP_Daily_Mean_LAI_2017_2021_9km.tif'
MODEL_SAVE_PATH = '/content/drive/MyDrive/model/p2p_vit_gru_checkpoint_lt1.pt'

# --- 2. Image and Time Dimensions ---
ORIG_IMG_H, ORIG_IMG_W = 130, 170
NUM_TIMESTEPS = 1826

# --- 3. Model and Patch Configuration ---
PATCH_SIZE = 16  # ViT patch size
PADDED_H = math.ceil(ORIG_IMG_H / PATCH_SIZE) * PATCH_SIZE
PADDED_W = math.ceil(ORIG_IMG_W / PATCH_SIZE) * PATCH_SIZE

# Data channels
NUM_DYNAMIC_CHANNELS = 6  # Dynamic: PET, NDVI, Precip, TimeEncoding, LAI, SM (as feature)
NUM_STATIC_CHANNELS = 6   # Static: Landcover, DEM, Slope, Aspect, Lon, Lat
TOTAL_CHANNELS = NUM_DYNAMIC_CHANNELS + NUM_STATIC_CHANNELS

# --- 4. Training Configuration ---
TRAIN_RATIO = 0.65
VAL_RATIO = 0.175
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 5. Model Hyperparameters ---
CROP_SIZE = 32
VIT_PATCH_SIZE = 16
SEQ_LENGTH = 5
STRIDE = int(CROP_SIZE / 2)
LEAD_TIME = 1

EMBED_DIM = 128
DECODER_DIM = 128
NUM_HEADS = 4
NUM_LAYERS_VIT = 2
GRU_HIDDEN_DIM = 64
GRU_NUM_LAYERS = 2

# --- 6. Training Hyperparameters ---
LEARNING_RATE = 1e-4
BATCH_SIZE = 512
EPOCHS = 100
PATIENCE = 10
WEIGHT_DECAY = 1e-4