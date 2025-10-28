import torch
import torch.nn as nn
import torch.nn.functional as F 
from utils import add_mask_posembed
from config import config
import torch.nn.init as init
 


class MAE(nn.Module):
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            init.constant_(m.bias, 0)
            init.constant_(m.weight, 1.0)

    def __init__(self, embed_dim, num_heads, Dropout_rato,
                 decoder_dim, decoder_numhead, decoder_numlayers,
                 encoder_num_layers, img_size, channel_num):
        super().__init__()

        # Encoder: Use nn.TransformerEncoderLayer and Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim,  # Assuming MLP hidden=embed_dim; adjust if different
            dropout=Dropout_rato,
            activation="gelu",
            batch_first=True,
            norm_first=True  # Pre-norm like modern ViTs
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=encoder_num_layers)

        # Rest unchanged
        self.decoder_numhead = decoder_numhead
        self.decoder_numlayers = decoder_numlayers
        self.embed_dim = embed_dim
        self.img_size = img_size
        self.channel_num = channel_num

        # Masked positional embedding module (assuming from utils)
        self.add_mask_posembed = add_mask_posembed(embed_dim)

        # Patches
        self.patch_size = config["patch_size"]
        self.grid_size = img_size // self.patch_size
        self.num_patches = self.grid_size * self.grid_size

        # Final projection
        self.final_proj = nn.Linear(self.embed_dim, self.patch_size * self.patch_size * self.channel_num)

        # Decoder (unchanged)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.embed_dim, nhead=self.decoder_numhead,
            dropout=0.1, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=self.decoder_numlayers)

        self.apply(self._init_weights)

    def forward(self, x, unshuffel_idx, pos_embed):
        # Encoder: Single call, no loop!
        x = self.encoder(x)  # Input (B, L, D), output same

        # Masked + positional embedding
        full_embeded = self.add_mask_posembed(x, unshuffel_idx, pos_embed)

        # Decoder
        output_decode = self.decoder(full_embeded, full_embeded)

        # Project back to pixels
        output_final = self.final_proj(output_decode)
        return output_final