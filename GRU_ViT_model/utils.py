# utils.py

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def masked_mse_loss(pred, target, mask):
    """Computes the Mean Squared Error on masked regions."""
    mask = mask.bool()
    pred_masked = torch.masked_select(pred, mask)
    target_masked = torch.masked_select(target, mask)
    if target_masked.numel() == 0:
        return torch.tensor(0.0, device=pred.device)
    return F.mse_loss(pred_masked, target_masked)

def calculate_metrics(y_true, y_pred):
    """Calculates and returns a set of regression evaluation metrics."""
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if y_true.size < 2:
        return {'r_squared': 0, 'rmse': 0, 'mse': 0, 'mae': 0, 'bias': 0}

    r = np.corrcoef(y_true, y_pred)[0, 1]
    r_squared = r**2
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    bias = np.mean(y_pred - y_true)

    return {'r_squared': r_squared, 'rmse': rmse, 'mse': mse, 'mae': mae, 'bias': bias}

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