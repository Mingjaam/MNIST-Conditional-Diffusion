# diffusion_project/train.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
import math
import os
import time

# --- 설정 ---
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
DATASET = "MNIST"
BATCH_SIZE = 128
LR = 2e-4
EPOCHS = 20
IMG_SIZE = 28
T = 200
SAVE_DIR = "diffusion_project/checkpoints"
LOG_FILE = "diffusion_project/training_log.txt"
os.makedirs(SAVE_DIR, exist_ok=True)

# --- 베타 스케줄 (선형) ---
betas = torch.linspace(1e-4, 0.02, T).to(device)
alphas = 1.0 - betas
alpha_cumprod = torch.cumprod(alphas, dim=0)

def q_sample(x0, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x0)
    a_bar = alpha_cumprod[t].reshape(-1, 1, 1, 1)
    return torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise, noise

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb

def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.GroupNorm(8, out_ch),
        nn.SiLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.GroupNorm(8, out_ch),
        nn.SiLU()
    )

class ConditionalUNet(nn.Module):
    def __init__(self, dim=64, channels=1, time_dim=128, num_classes=10):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.label_emb = nn.Embedding(num_classes, time_dim)
        
        self.inc = conv_block(channels, dim)
        self.down1 = conv_block(dim, dim*2)
        self.down2 = conv_block(dim*2, dim*4)
        self.up1 = conv_block(dim*4 + dim*2, dim*2)
        self.up2 = conv_block(dim*2 + dim, dim)
        self.pool = nn.AvgPool2d(2)
        self.up_sample = nn.Upsample(scale_factor=2, mode='nearest')
        self.out = nn.Conv2d(dim, channels, 1)
        self.time_fc = nn.Linear(time_dim, dim*4)

    def forward(self, x, t, labels):
        t_emb = self.time_mlp(t)
        l_emb = self.label_emb(labels)
        emb = t_emb + l_emb  # Condition by adding label embedding to time embedding
        
        t_proj = self.time_fc(emb)

        x1 = self.inc(x)
        x2 = self.down1(self.pool(x1))
        x3 = self.down2(self.pool(x2))

        b, c, h, w = x3.shape
        x3 = x3 + t_proj.view(b, -1, 1, 1)

        u1 = self.up_sample(x3)
        u1 = torch.cat([u1, x2], dim=1)
        u1 = self.up1(u1)

        u2 = self.up_sample(u1)
        u2 = torch.cat([u2, x1], dim=1)
        u2 = self.up2(u2)

        return self.out(u2)

# 데이터 로드
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

model = ConditionalUNet().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

with open(LOG_FILE, "w") as f:
    f.write(f"Diffusion Training Started on {device}\n")

start_time = time.time()
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch, (img, labels) in enumerate(loader):
        img, labels = img.to(device), labels.to(device)
        t = torch.randint(0, T, (img.size(0),), device=device).long()
        xt, noise = q_sample(img, t)
        
        pred_noise = model(xt, t, labels)
        loss = F.mse_loss(pred_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    log_msg = f"Epoch {epoch}, Loss: {avg_loss:.4f}, Time: {time.time() - start_time:.2f}s"
    with open(LOG_FILE, "a") as f:
        f.write(log_msg + "\n")
    
    # 에폭 끝에 샘플 저장 및 체크포인트
    if epoch % 2 == 0:
        torch.save(model.state_dict(), f"{SAVE_DIR}/model_epoch_{epoch}.pt")

with open(LOG_FILE, "a") as f:
    f.write("Training Complete.\n")
