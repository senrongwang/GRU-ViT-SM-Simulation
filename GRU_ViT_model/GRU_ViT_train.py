# GRU_ViT_train.py

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm.auto import tqdm
import config
import utils
from model import Patch2Patch_ViT_GRU_Model
from Dataloader_GRU_ViT_model import prepare_data, create_patch_samples, Patch2Patch_SequenceDataset


def run_training():
    """Main function to run the training and validation process."""
    # 1. Load and process data
    all_features, target_scaled, target_padded, target_scaler, train_idx, val_idx, _ = prepare_data()

    # 2. Create datasets and dataloaders
    targets_nonan = np.nan_to_num(target_scaled)
    target_mask = ~np.isnan(target_padded)

    train_coords = create_patch_samples(train_idx, target_padded, all_features.shape, config.CROP_SIZE,
                                        config.SEQ_LENGTH, config.STRIDE)
    val_coords = create_patch_samples(val_idx, target_padded, all_features.shape, config.CROP_SIZE, config.SEQ_LENGTH,
                                      config.STRIDE)

    train_dataset = Patch2Patch_SequenceDataset(all_features, targets_nonan, target_mask, train_coords,
                                                config.CROP_SIZE, config.SEQ_LENGTH, config.LEAD_TIME)
    val_dataset = Patch2Patch_SequenceDataset(all_features, targets_nonan, target_mask, val_coords, config.CROP_SIZE,
                                              config.SEQ_LENGTH, config.LEAD_TIME)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # 3. Initialize model and training components
    model = Patch2Patch_ViT_GRU_Model(
        crop_size=(config.CROP_SIZE, config.CROP_SIZE), vit_patch_size=config.VIT_PATCH_SIZE,
        in_channels=config.TOTAL_CHANNELS,
        embed_dim=config.EMBED_DIM, num_heads=config.NUM_HEADS, num_layers_vit=config.NUM_LAYERS_VIT,
        gru_hidden_dim=config.GRU_HIDDEN_DIM, gru_num_layers=config.GRU_NUM_LAYERS, decoder_embed_dim=config.DECODER_DIM
    ).to(config.DEVICE)

    criterion = utils.masked_mse_loss
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5, verbose=True)
    early_stopping = utils.EarlyStopping(patience=config.PATIENCE, verbose=True, path=config.MODEL_SAVE_PATH)

    print(f"Starting training on {config.DEVICE}...")

    # 4. Training loop
    for epoch in range(config.EPOCHS):
        model.train()
        total_train_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.EPOCHS} [Train]")

        for feature_seq, target_patch, mask_patch, _ in progress_bar:
            feature_seq, target_patch, mask_patch = feature_seq.to(config.DEVICE), target_patch.to(
                config.DEVICE), mask_patch.to(config.DEVICE)

            optimizer.zero_grad()
            output_patch, _ = model(feature_seq)
            loss = criterion(output_patch, target_patch, mask_patch)

            if loss > 0:
                loss.backward()
                optimizer.step()

            total_train_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})

        avg_train_loss = total_train_loss / len(train_loader)

        # Validation loop
        model.eval()
        total_val_loss = 0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for feature_seq, target_patch, mask_patch, _ in tqdm(val_loader,
                                                                 desc=f"Epoch {epoch + 1}/{config.EPOCHS} [Val]"):
                feature_seq, target_patch, mask_patch = feature_seq.to(config.DEVICE), target_patch.to(
                    config.DEVICE), mask_patch.to(config.DEVICE)
                output_patch, _ = model(feature_seq)
                loss = criterion(output_patch, target_patch, mask_patch)
                total_val_loss += loss.item()

                if mask_patch.any():
                    val_preds.append(torch.masked_select(output_patch, mask_patch).cpu().numpy())
                    val_targets.append(torch.masked_select(target_patch, mask_patch).cpu().numpy())

        avg_val_loss = total_val_loss / len(val_loader)

        # Calculate validation metrics
        val_r2 = 0.0
        if val_preds:
            preds_unscaled = target_scaler.inverse_transform(np.concatenate(val_preds).reshape(-1, 1))
            targets_unscaled = target_scaler.inverse_transform(np.concatenate(val_targets).reshape(-1, 1))
            val_metrics = utils.calculate_metrics(targets_unscaled, preds_unscaled)
            val_r2 = val_metrics['r_squared']

        print(
            f"Epoch {epoch + 1}/{config.EPOCHS} -> Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Val R²: {val_r2:.4f}")

        scheduler.step(avg_val_loss)
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            break

    print("Training finished.")


if __name__ == '__main__':
    run_training()