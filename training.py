import torch
import torch.nn as nn
import os
from torch.optim.lr_scheduler import ReduceLROnPlateau
from config import config


def save_full_model(model, path="checkpoints/mae_full.pth"):
    """Save the full model.state_dict() (recommended for exact resume)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Full model saved to {path}")

def save_encoder(model, path="checkpoints/encoder.pth"):
    """
    Save encoder-only state dict using canonical keys that match model.state_dict(),
    i.e. keys that start with 'encoder.'.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = model.state_dict()  # use state_dict so keys match model naming exactly

    # Keep only encoderrelated keys (keys starting with 'encoder.')
    encoder_sd = {k: v.detach().cpu() for k, v in sd.items() if k.startswith("encoder.")}

    torch.save(encoder_sd, path)
    print(f"Encoder-only state (keys: {len(encoder_sd)}) saved to {path}")



class MAE_train:
    def __init__(self,
                 model,
                 optimizer,
                 train_loader,
                 patchify,
                 pos_embed,           # positional embedding tensor (1, N+1, D)
                 random_mask_fn,      # function random_mask(x, mask_ratio) -> (x_masked, mask, id_restore)
                 mask_posembed_module,# add_mask_posembed instance (nn.Module)
                 device='cuda',
                 epochs=50,
                 mask_ratio=0.75,
                 scheduler=None):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.device = device
        self.epochs = epochs
        self.mask_ratio = mask_ratio
        self.loss_fn = nn.MSELoss()
        self.patchify = patchify
        self.pos_embed = pos_embed         # tensor, not callable
        self.random_mask = random_mask_fn
        self.mask_posembed = mask_posembed_module.to(device)
        self.scheduler = scheduler

    def train(self):
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0.0

            for imgs, _ in self.train_loader:
                imgs = imgs.to(self.device)

                # 1) patchify -> embeddings for encoder input
                patches_embed = self.patchify(imgs)  # (B, N+1, D)

                # 2) build pixel target patches for loss (flattened pixels)
                B, C, H, W = imgs.shape
                p = config["patch_size"]
                grid = H // p
                patches_pixels = imgs.unfold(2, p, p).unfold(3, p, p) \
                                  .permute(0,2,3,1,4,5).contiguous() \
                                  .view(B, grid*grid, C*p*p)           # (B, N, patch_dim)
                cls_pixels = torch.zeros(B, 1, C*p*p, device=self.device)
                patches_pixels = torch.cat([cls_pixels, patches_pixels], dim=1)  # (B, N+1, patch_dim)

                # 3) positional embedding (expand to batch)
                pos_embed_batch = self.pos_embed.expand(B, -1, -1).to(self.device)  # (B, N+1, D)

                # 4) add pos to patch embeddings (this is what random_mask expects)
                patches_with_pos = patches_embed + pos_embed_batch

                # 5) random mask (function)
                x_masked, mask, unshuffle_idx = self.random_mask(patches_with_pos, mask_ratio=self.mask_ratio)
                # mask: (B, N+1) with 0=keep, 1=masked (ensure semantics)

                # 6) add mask tokens & positional embeddings for decoder
                full_embeded = self.mask_posembed(x_masked, unshuffle_idx, pos_embed_batch)

                # 7) forward through model (encoder+decoder inside)
                preds = self.model(full_embeded, unshuffle_idx, pos_embed_batch)
                # preds should be (B, N+1, patch_dim)

                # 8) compute loss only on masked patches
                # mask is (B, N+1)  convert to bool and expand
                mask_bool = mask.to(self.device).unsqueeze(-1)  # (B, N+1, 1)
                # ensure cls not used in loss
                mask_bool[:, 0, :] = 0

                preds_masked = preds * mask_bool
                target_masked = patches_pixels.to(self.device) * mask_bool

                loss = self.loss_fn(preds_masked, target_masked)

                if torch.isnan(loss):
                    print("NaN detected at batch loss!")
                    break


                # 9) backward / step
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()



            current_lr = self.optimizer.param_groups[0]['lr']
            avg_loss = total_loss / len(self.train_loader)
            print(f"Epoch [{epoch+1}/{self.epochs}] - Train Loss: {avg_loss:.6f})| LR: {current_lr:.6f}")



            # scheduler step
            if self.scheduler is not None:
                try:
                    self.scheduler.step(avg_loss)
                except TypeError:
                    self.scheduler.step(metrics=avg_loss)

            # save every 10 epochs (overwrite single files)
            if (epoch + 1) % 5 == 0:
                save_full_model(self.model)
                save_encoder(self.model)

        # save final
        save_full_model(self.model)
        save_encoder(self.model)
        print("Training complete.")
