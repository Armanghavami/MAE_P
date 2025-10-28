config = {
    # Data and patching
    "img_size": 32,            # CIFAR-10 image size
    "img_channels": 3,         # RGB images
    "patch_size": 4,           # 4x4 patches → 64 patches total
    "grid_size": 8,            # 32 / 4 = 8 patches per dimension

    # Embedding and model dimensions
    "embed_dim": 128,          # embedding dimension for encoder
    "decoder_dim": 128,        # same as encoder for simplicity
    "channel_num": 3,          # output channels for reconstruction

    # Encoder
    "encoder_num_layers": 8,
    "encoder_num_heads": 4,
    "encoder_dropout": 0.1,

    # Decoder
    "decoder_numlayers": 4,
    "decoder_numhead": 4,

    # Optimization and training
    "batch_size": 128,
    "learning_rate": 1e-3,     # a bit lower for stable training
    "epochs_num": 100,          # 50+ usually needed for MAE to learn
    "lr_factor": 0.5,       # how much to reduce LR by when plateau
    "lr_patience": 3,        # how many epochs to wait before reducing LR

    # Hardware / misc
    "mask_ratio": 0.75         # 75% patches masked like in MAE paper
}
