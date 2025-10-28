
from data import Patchify_embed 
from utils import get_2d_sincos_pos_embed , random_mask , add_mask_posembed
import torch
from model import MAE
import torch.nn as nn 
from config import config
from training import MAE_train
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau



device = "cuda" if torch.cuda.is_available() else "cpu"

# Dataset transforms (normalize + tensor)
transform = transforms.Compose([
    transforms.ToTensor(),  # convert to (C,H,W) and normalize to [0,1]
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # normalize per channel
])


train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True,num_workers=8 )#num_workers=2


# Model
model = MAE(config["embed_dim"],
            config["encoder_num_heads"],
            config["encoder_dropout"],
            config["decoder_dim"],
            config["decoder_numhead"],
            config["decoder_numlayers"],
            config["encoder_num_layers"],
            config["img_size"],
            config["channel_num"])

model = model.to(device)

checkpoint_path = "checkpoints/mae_full.pth"
try:
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"Loaded full model weights from {checkpoint_path}")
except FileNotFoundError:
    print(f"No checkpoint found at {checkpoint_path}, starting fresh.")



# Optimizer
optimizer = torch.optim.SGD(model.parameters(), lr=config['learning_rate'], momentum=0.9, weight_decay=1e-4, nesterov=True)






patchify = Patchify_embed(
    patch_size = config["patch_size"],
    channels = config["img_channels"],
    embed_dim = config["embed_dim"],
    add_cls_token = True).to(device)

pos_embed = torch.from_numpy(get_2d_sincos_pos_embed(config["embed_dim"], config["grid_size"], cls_token=True)).float().unsqueeze(0).to(device)
mask_posembed = add_mask_posembed(config["embed_dim"]).to(device)

scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

trainer = MAE_train(
    model=model,
    optimizer=optimizer,
    train_loader=train_loader,
    patchify=patchify,
    pos_embed=pos_embed,
    random_mask_fn=random_mask,
    mask_posembed_module=mask_posembed,
    device=device,
    epochs=config['epochs_num'],
    mask_ratio=0.75,
    scheduler=scheduler
)
trainer.train()
