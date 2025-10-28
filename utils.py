import torch
import numpy as np 
import torch.nn as nn 


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        # grid size is the number of patches h and w 

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb




def random_mask(x, mask_ratio):
    """
    Input:
        x: (B, L, D) - Input tensor including CLS token at index 0
        mask_ratio: Fraction of patches to mask

    Outputs:
        x_masked: (B, L_masked, D) - Masked input tensor including CLS
        mask: (B, L) - Binary mask (0=keep, 1=masked), CLS=0
        id_restore: (B, L-1) - Indices to restore original order of non-CLS tokens
    """
    B, L, D = x.size()
    assert L >= 2, "Expect at least CLS + 1 patch"
    
    cls, tokens = x[:, :1, :], x[:, 1:, :]  # separate CLS
    B, N, D = tokens.shape

    keep_len = int(N * (1 - mask_ratio))
    keep_len = max(keep_len, 1)  # ensure at least 1 patch

    # random shuffle over patches only
    noise = torch.rand(B, N, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    ids_keep = ids_shuffle[:, :keep_len]

    # mask for patches only
    mask_patches = torch.ones(B, N, dtype=torch.long, device=x.device)
    mask_patches.scatter_(1, ids_keep, 0)
    mask = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=x.device), mask_patches], dim=1)

    # gather kept tokens
    x_masked_tokens = torch.gather(tokens, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
    x_masked = torch.cat([cls, x_masked_tokens], dim=1)

    return x_masked, mask, ids_restore


class add_mask_posembed(nn.Module):
    def __init__(self, embeding_dim):   
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embeding_dim))

    def forward(self, x, idx_unshuffle, pos_embed):
        device = x.device
        idx_unshuffle = idx_unshuffle.to(device)
        pos_embed = pos_embed.to(device)

        B, L_keep_plus1, D = x.shape
        cls_token = x[:, :1, :]        # CLS
        un_masked = x[:, 1:, :]        # patch tokens

        N_patches = idx_unshuffle.shape[1]
        keep_len = un_masked.size(1)
        L_mask = N_patches - keep_len
        if L_mask < 0:
            raise ValueError(f"L_mask negative: N_patches={N_patches}, keep_len={keep_len}")

        masked_tokens = self.mask_token.expand(B, L_mask, D).to(device)


        # concatenate unmasked + masked tokens
        x_full = torch.cat([un_masked, masked_tokens], dim=1)  # (B, N_patches, D)

        # unshuffle to restore original order
        idx = idx_unshuffle.clone()
        idx = torch.clamp(idx, 0, x_full.size(1)-1)
        x_full_sorted = torch.gather(x_full, dim=1,
                                     index=idx.unsqueeze(-1).expand(-1, -1, D))  # (B, N_patches, D)

        # prepend CLS
        x_full_sorted_addcls = torch.cat([cls_token, x_full_sorted], dim=1)  # (B, N_patches+1, D)

        # align pos_embed length
        if pos_embed.size(1) != x_full_sorted_addcls.size(1):
            pos_embed = pos_embed[:, : x_full_sorted_addcls.size(1), :].to(device)

        x_full_sorted_addcls_posembed = x_full_sorted_addcls + pos_embed
        return x_full_sorted_addcls_posembed


'''
class  add_mask_posembed(nn.Module):
        

    def __init__(self,embeding_dim):   
        super().__init__()

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embeding_dim))  # D = embedding size

            

    def forward(self, x , idx_unshuffle, pos_embed):


        B, L_keep, D = x.shape
        L_full = idx_unshuffle.shape[1]

        # Create mask tokens for missing patches
        L_mask = L_full - L_keep

        cls = x[:,:1,:]
        un_masked = x[:,1:,:]

        masked_tokens = self.mask_token.expand(B, L_mask, D)   # to make it learnable 
        #masked_token = torch.zeros(B,L_mask,D)
            

        #x_full = torch.cat([un_masked, masked_tokens], dim=1)  # B, L, D # B,L,D but not sorted 
        #x_full_sorted = torch.gather(x_full,dim=1,index=idx_unshuffle.unsqueeze(-1).expand(-1, -1, D)) # idx_unshuffle =  B,L but we need B,L,D ,.expand(-1, -1, D)
        #x_full_sorted_addcls = torch.cat([cls,x_full_sorted],dim=1)
        #x_full_sorted_addcls_posembed = x_full_sorted_addcls + pos_embed


        cls_token = x[:,:1,:]
        un_masked = x[:,1:,:]
        masked_tokens = self.mask_token.expand(B, L_full - L_keep, D)
        x_full = torch.cat([un_masked, masked_tokens], dim=1)

        # Clip indices to avoid out-of-bounds
        idx_unshuffle_clip = idx_unshuffle.clone()
        idx_unshuffle_clip[idx_unshuffle_clip >= L_full-1] = L_full-2

        x_full_sorted = torch.gather(
            x_full,
            dim=1,
            index=idx_unshuffle_clip.unsqueeze(-1).expand(-1,-1,D)
        )
        x_full_sorted_addcls_posembed = torch.cat([cls_token, x_full_sorted], dim=1) + pos_embed


        return x_full_sorted_addcls_posembed
    
'''