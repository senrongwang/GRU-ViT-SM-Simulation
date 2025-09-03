# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class Patch2Patch_ViT_GRU_Model(nn.Module):
    def __init__(self, crop_size, vit_patch_size, in_channels, embed_dim,
                 num_heads, num_layers_vit, gru_hidden_dim, gru_num_layers,
                 decoder_embed_dim):
        super(Patch2Patch_ViT_GRU_Model, self).__init__()

        # --- 1. ViT Spatial Feature Extractor ---
        num_patches = (crop_size[0] // vit_patch_size) * (crop_size[1] // vit_patch_size)
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=vit_patch_size, stride=vit_patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim))
        vit_encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(vit_encoder_layer, num_layers=num_layers_vit)
        self.feature_extractor = nn.Linear(embed_dim * num_patches, embed_dim)
        self.ln_1 = nn.LayerNorm(embed_dim)

        # --- 2. GRU + Attention ---
        self.gru = nn.GRU(input_size=embed_dim, hidden_size=gru_hidden_dim, num_layers=gru_num_layers, batch_first=True)
        self.attention_proj = nn.Linear(gru_hidden_dim, gru_hidden_dim)
        self.attention_context_vector = nn.Parameter(torch.randn(gru_hidden_dim, 1))

        # --- 3. Image Decoder ---
        H_p, W_p = crop_size[0] // vit_patch_size, crop_size[1] // vit_patch_size
        self.decoder_input_proj = nn.Linear(gru_hidden_dim, decoder_embed_dim * H_p * W_p)
        self.decoder_head = nn.Sequential(
            nn.Unflatten(1, (decoder_embed_dim, H_p, W_p)),
            nn.ConvTranspose2d(decoder_embed_dim, 256, kernel_size=4, stride=4),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=3, padding=1)
        )

    def forward(self, x):
        B, S, C, H, W = x.shape
        seq_features = []
        for t in range(S):
            img_t = x[:, t, :, :, :]
            patches = self.patch_embed(img_t).flatten(2).transpose(1, 2)
            patches = patches + self.pos_embed
            transformer_out = self.transformer_encoder(patches)
            feature_vector_t = self.ln_1(self.feature_extractor(transformer_out.flatten(1)))
            seq_features.append(feature_vector_t)

        seq_features_tensor = torch.stack(seq_features, dim=1)
        gru_out, _ = self.gru(seq_features_tensor)
        u = torch.tanh(self.attention_proj(gru_out))
        scores = u @ self.attention_context_vector
        attention_weights = F.softmax(scores, dim=1)
        context_vector = torch.sum(attention_weights * gru_out, dim=1)

        decoder_input = self.decoder_input_proj(context_vector)
        prediction_map = self.decoder_head(decoder_input)

        return prediction_map, attention_weights
