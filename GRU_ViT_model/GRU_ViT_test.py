# GRU_ViT_test.py

import torch
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader
import numpy as np
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from scipy.stats import linregress

import config
import utils
from model import Patch2Patch_ViT_GRU_Model
from Dataloader_GRU_ViT_model import prepare_data, create_patch_samples, Patch2Patch_SequenceDataset


def run_testing():
    """Main function to run the model evaluation on the test set."""
    # 1. Load and process data
    all_features, target_scaled, target_padded, target_scaler, _, _, test_idx = prepare_data()

    # 2. Create test dataset and dataloader
    targets_nonan = np.nan_to_num(target_scaled)
    target_mask = ~np.isnan(target_padded)

    test_coords = create_patch_samples(test_idx, target_padded, all_features.shape, config.CROP_SIZE, config.SEQ_LENGTH,
                                       config.STRIDE)
    test_dataset = Patch2Patch_SequenceDataset(all_features, targets_nonan, target_mask, test_coords, config.CROP_SIZE,
                                               config.SEQ_LENGTH, config.LEAD_TIME)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2)

    # 3. Initialize and load trained model
    model = Patch2Patch_ViT_GRU_Model(
        crop_size=(config.CROP_SIZE, config.CROP_SIZE), vit_patch_size=config.VIT_PATCH_SIZE,
        in_channels=config.TOTAL_CHANNELS,
        embed_dim=config.EMBED_DIM, num_heads=config.NUM_HEADS, num_layers_vit=config.NUM_LAYERS_VIT,
        gru_hidden_dim=config.GRU_HIDDEN_DIM, gru_num_layers=config.GRU_NUM_LAYERS, decoder_embed_dim=config.DECODER_DIM
    ).to(config.DEVICE)

    try:
        model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE))
        print("Trained model weights loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model file not found at {config.MODEL_SAVE_PATH}. Please run training first.")
        return

    model.eval()

    # 4. Run inference on the test set
    test_preds_masked, test_targets_masked = [], []
    with torch.no_grad():
        for feature_seq, target_patch, mask_patch, _ in tqdm(test_loader, desc="Testing Model"):
            feature_seq, mask_patch = feature_seq.to(config.DEVICE), mask_patch.to(config.DEVICE)
            output_patch, _ = model(feature_seq)

            if mask_patch.any():
                test_preds_masked.append(torch.masked_select(output_patch, mask_patch).cpu().numpy())
                test_targets_masked.append(torch.masked_select(target_patch, mask_patch).cpu().numpy())

    # 5. Calculate and display final metrics
    if test_preds_masked:
        preds_scaled = np.concatenate(test_preds_masked).reshape(-1, 1)
        targets_scaled = np.concatenate(test_targets_masked).reshape(-1, 1)

        preds_unscaled = target_scaler.inverse_transform(preds_scaled)
        targets_unscaled = target_scaler.inverse_transform(targets_scaled)

        print("\n--- Final Test Results ---")
        metrics = utils.calculate_metrics(targets_unscaled, preds_unscaled)
        for key, value in metrics.items():
            print(f"{key.upper()}: {value:.4f}")

        # 6. Generate and save scatter plot
        plot_evaluation(targets_unscaled, preds_unscaled)
    else:
        print("No valid test data for evaluation.")


def plot_evaluation(y_true, y_pred):
    """Generates a density scatter plot of observed vs. predicted values."""
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()

    slope, intercept, r_value, _, _ = linregress(y_true_flat, y_pred_flat)
    r_squared = r_value ** 2
    rmse = np.sqrt(mean_squared_error(y_true_flat, y_pred_flat))

    plt.figure(figsize=(8, 7))
    plt.scatter(y_true_flat, y_pred_flat, s=8, alpha=0.5, label='Data points')

    lims = [min(plt.xlim()[0], plt.ylim()[0]), max(plt.xlim()[1], plt.ylim()[1])]
    plt.plot(lims, lims, 'k-', zorder=2, label='1:1 Line')
    plt.plot(np.array(lims), slope * np.array(lims) + intercept, 'r-', zorder=3, label='Regression Line')

    stats_text = (f"y = {slope:.2f}x + {intercept:.3f}\n"
                  f"$R^2$ = {r_squared:.3f}\n"
                  f"RMSE = {rmse:.4f}")
    plt.text(0.95, 0.05, stats_text, transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5))

    plt.xlabel("Observed SM", fontsize=14)
    plt.ylabel("Predicted SM", fontsize=14)
    plt.title("Model Performance on Test Set", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig("evaluation_scatter_plot.png", dpi=300)
    print("\nEvaluation scatter plot saved as 'evaluation_scatter_plot.png'")


if __name__ == '__main__':
    run_testing()