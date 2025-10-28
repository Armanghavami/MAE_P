
from PIL import Image 
import torchvision.transforms as T
import torch.nn as nn
import torch
 

# making the imgs into patches and then to a embeding using torch.Linear 

class Patchify_embed(nn.Module):
    def __init__(self, patch_size=2,channels = 1,embed_dim = 768, add_cls_token = True):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.channels = channels
        self.add_cls_token = add_cls_token

        self.prej = nn.Linear(patch_size*patch_size*channels,embed_dim)

        if self.add_cls_token:
        # learnable class token
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))



    def forward(self, imgs):
        """
        imgs: (B, 3, H, W)
        return: (B, N, P*P*3)
        """
        B, C, H, W = imgs.shape
        P = self.patch_size
        assert H % P == 0 and W % P == 0, "Image size must be divisible by patch size."

        patches = imgs.reshape(B, C, H // P, P, W // P, P)
        patches = patches.permute(0, 2, 4, 3, 5, 1)  # (B, H/P, W/P, P, P, C)

        patches = patches.reshape(B, (H // P) * (W // P), P * P * C)  # (B, N,P*P*C) ,(B,B,D)

        # 16*16*3 = 768 can be bigger or smaller / embeding using a simple linear layer 
        patches_embed  = self.prej(patches)


        if self.add_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
            patches_embed = torch.cat([cls_tokens, patches_embed], dim=1)  # (B, N+1, D)



        return patches_embed



