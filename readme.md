# Masked Autoencoder (MAE)

## Project overview

I built a small MAE (Masked Autoencoder) using a Vision Transformer (ViT) backbone, adapted for 32×32 images (CIFAR10). The code base includes:

- a patch embedding / `patchify` module  
- a masking pipeline (random masking + mask tokens)  
- a transformer encoder (ViT blocks)  
- a lightweight decoder that reconstructs masked patches  
- a `ViT_Classifier` wrapper for downstream finetuning

I also put together a training harness (`MAE_train`) with logging, checkpointing, and some debugging tools that helped catch problems early.

---

## Goals

- **Self-supervised representation learning:** pretrain by reconstructing masked patches so the encoder learns features that transfer.  
- **Small-image adaptation:** tune patch size, depth and embedding size to suit 32×32 data and limited compute.

---

## Architecture

**Model:** `MAE_ViT` (encoder + decoder + optional classifier head)

- **Patchify:** `Conv2d(in_channels=3, out_channels=embed_dim, kernel=patch_size, stride=patch_size)`  
- **Positional embedding:** learnable tokens of shape `(1, N+1, embed_dim)` where `N = (img_size/patch_size)**2` (+1 for CLS if used)  
- **Encoder:** stack of transformer `Block`s followed by layer norm  
- **Masking:** random mask generation, mask tokens are learnable  
- **Decoder:** smaller transformer stack + linear head that maps back to patch pixels; loss is MSE computed only on masked patches

Workflow:

1. Patchify image → patches  
2. Add positional embeddings → `patches_with_pos`  
3. Randomly mask → encoder sees only visible patches  
4. Encoder output + mask tokens → decoder predicts masked patches  
5. Compute masked MSE between predicted and original patch pixels

---

## Key files

- `models.py` — `PatchShuffle`, `MAE_Encoder`, `MAE_Decoder`, `MAE_ViT`, `ViT_Classifier`  
- `training.py` — `MAE_train` class: training loop, checkpointing, scheduler, debug helpers  
- `main.py` — CLI/entrypoint: build model, dataloaders, optimizer, run training  
- `config.py` — central config dict for model / optimizer / data params  
- `utils.py` — helpers (`random_indexes`, `take_indexes`, checkpoint tools)  
- `checkpoints/` — saved models (I found and fixed a corrupted checkpoint during debugging)

---

## Important configuration (example)

```python
config = {
    # Data and patching
    "img_size": 32,
    "img_channels": 3,
    "patch_size": 4,       # 4x4 patches → 8x8 grid = 64 patches

    # Embedding and model dimensions
    "embed_dim": 128,
    "decoder_dim": 128,
    "channel_num": 3,

    # Encoder
    "encoder_num_layers": 8,
    "encoder_num_heads": 4,

    # Decoder
    "decoder_numlayers": 4,
    "decoder_numhead": 4,

    # Optimization and training
    "batch_size": 128,
    "learning_rate": 1e-3,   # reasonable default while debugging
    "epochs_num": 100,

    # Misc
    "mask_ratio": 0.75
}

```

---


## Experiments, results and expected improvements

### Baseline

* With a smaller model i observed classification accuracy around **~30%** on CIFAR-10 when training only a shallow encoder and finetuning a classifier.

### Changes tried

* Increased encoder layers `4 to 8`
* Switched `patch_size` to `4` for faster training and balanced patch count
* Pretrained with MAE objective (reconstruction) then finetuned classifier head
* Increased training time (more epochs, e.g. 50–100)


### Typical gains (empirical / expected)

* Increasing encoder depth from 4 to 8 often made **+20–30%** absolute accuracy improvement when combined with proper pretraining and fine-tuning.
* Increasing `embed_dim` gives richer features and can add **+5–10%** if the model is properly regularized and trained long enough.

### Example experiment result (after stabilizing training)

* **MAE pretrain** (50 epochs) on CIFAR-sized images with `embed_dim=128`, `encoder_layers=8`
* **Finetune** classifier head for 50 epochs

Accuracy: **60%** 

## Result reflection

Given limited compute, reaching ~60% accuracy is solid. With more compute I’d increase embedding size, depth and training time; that will likely push accuracy significantly higher, for example i wanted to set the embed_dim to 256 and increase the layers of my transformers to 12-16 but due to the lack of computational power i could not.


##  Future work and improvements

* **Larger pretraining datasets**: pretrain on CIFAR-100 or larger custom datasets to increase representation quality.
* **Stronger augmentations**: RandAugment, MixUp, and CutMix for improved finetuning accuracy.
* **EMA / weight averaging**: To stabilize checkpoints and improve final downstream accuracy.
* **Automated hyperparameter sweep**: grid search for `embed_dim`, `lr`, `weight_decay`, `mask_ratio`, and depth.

---

