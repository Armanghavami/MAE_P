import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import MAE
from data import Patchify_embed
from utils import get_2d_sincos_pos_embed
from config import config

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Dataset
image_size = config["img_size"]
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
])

train_dataset = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

# Build MAE model instance (same signature you used)
mae_model = MAE(config["embed_dim"],
                config["encoder_num_heads"],
                config["encoder_dropout"],
                config["decoder_dim"],
                config["decoder_numhead"],
                config["decoder_numlayers"],
                config["encoder_num_layers"],
                config["img_size"],
                config["channel_num"])

# Load encoder checkpoint (smart mapping)
encoder_path = "checkpoints/encoder.pth"
encoder_state = torch.load(encoder_path, map_location=device)

# Detect if keys already contain the encoder prefix
sample_key = next(iter(encoder_state.keys()))
if sample_key.startswith("encoder.") or sample_key.startswith("encoder"):
    print("Checkpoint keys already have encoder prefix. Loading directly.")
    load_state = encoder_state
else:
    print("Prepending 'encoder.' to checkpoint keys for loading.")
    load_state = {f"encoder.{k}": v for k, v in encoder_state.items()}

# Load into model (non-strict to tolerate any unrelated/missing keys)
missing, unexpected = mae_model.load_state_dict(load_state, strict=False)
print("Loaded encoder checkpoint (strict=False).")
print(f"Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
if len(missing) > 0:
    print("Example missing keys:", missing[:10])
if len(unexpected) > 0:
    print("Example unexpected keys:", unexpected[:10])

mae_model.to(device)
mae_model.eval()

# Freeze the encoder properly
if hasattr(mae_model, "encoder"):
    encoder_module = mae_model.encoder
else:
    # fallback: try common names or raise
    raise RuntimeError("MAE has no attribute 'encoder' — inspect model class for the encoder attribute name")

for p in encoder_module.parameters():
    p.requires_grad = False

# Patchify + Positional Embedding
patchify = Patchify_embed(config["patch_size"], config["img_channels"], config["embed_dim"], True).to(device)
pos_embed = torch.from_numpy(get_2d_sincos_pos_embed(config["embed_dim"], config["grid_size"], cls_token=True)).float().unsqueeze(0).to(device)

# Linear classifier
input_dim = (config["grid_size"]**2) * config["embed_dim"]  # flatten patches excluding cls token
class LinearClassifier(nn.Module):
    def __init__(self, input_dim=input_dim, num_classes=10, hidden_dim1=256, hidden_dim2=128, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.fc_out = nn.Linear(hidden_dim2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.leaky_relu(self.fc1(x))
        x = F.leaky_relu(self.fc2(x))
        x = self.fc_out(x)
        return x

classifier = LinearClassifier().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)  # smaller LR is safer

# Helper to prepare tokens for encoder: add cls token if missing and add pos embedding
def prepare_tokens(patches, pos_embed, device):
    """
    patches: (B, N or N+1, D) output of patchify
    pos_embed: (1, N+1, D)
    returns tokens shaped (B, N+1, D)
    """
    B = patches.shape[0]
    D = patches.shape[-1]
    expected_len = pos_embed.shape[1]  # N+1

    # If patches don't include cls token, add zero cls
    if patches.shape[1] == expected_len - 1:
        cls = torch.zeros(B, 1, D, device=device)
        patches = torch.cat([cls, patches], dim=1)
    elif patches.shape[1] != expected_len:
        raise RuntimeError(f"patches length {patches.shape[1]} doesn't match expected pos_embed length {expected_len}")

    pos_b = pos_embed.expand(B, -1, -1).to(device)
    tokens = patches.to(device) + pos_b
    return tokens

# Training linear classifier
num_epochs = 10
for epoch in range(num_epochs):
    classifier.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        with torch.no_grad():
            patches = patchify(imgs)                # expected (B, N or N+1, D)
            tokens = prepare_tokens(patches, pos_embed, device)  # (B, N+1, D)

            # Run encoder **once** (TransformerEncoder expects (B, L, D))
            x = encoder_module(tokens)   # (B, N+1, D)

            # embeddings: skip cls token and flatten patches
            embeddings = x[:, 1:, :].flatten(1)  # (B, N*D)

        outputs = classifier(embeddings)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Acc: {100*correct/total:.2f}%")

# Test
classifier.eval()
correct = 0
total = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        patches = patchify(imgs)
        tokens = prepare_tokens(patches, pos_embed, device)
        x = encoder_module(tokens)
        embeddings = x[:, 1:, :].flatten(1)
        outputs = classifier(embeddings)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

print(f"Test Accuracy: {100*correct/total:.2f}%")


# fix the test set 