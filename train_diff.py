# train_diffusion_conditional.py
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
DATASET = "FashionMNIST"    # 민재님이 좋아하시는 패션 데이터로 진행할게요!
BATCH_SIZE = 128
LR = 2e-4
EPOCHS = 20                 # 디퓨전은 학습이 좀 더 필요해서 20회로 설정
IMG_SIZE = 28
T = 200                     # 타임스텝
SAVE_DIR = "./diffusion_project/checkpoints"
LOG_FILE = "./diffusion_project/diffusion_log.txt"
os.makedirs(SAVE_DIR, exist_ok=True)

# --- 베타 스케줄 (선형) ---
beta_start = 1e-4
beta_end = 0.02
betas = torch.linspace(beta_start, beta_end, T).to(device)
alphas = 1.0 - betas
alpha_cumprod = torch.cumprod(alphas, dim=0)

# --- Forward Diffusion (x0 -> xt) ---
def q_sample(x0, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x0)
    a_bar = alpha_cumprod[t].reshape(-1, 1, 1, 1)
    return torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise, noise

# --- Time & Label Embedding ---
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        half = self.dim // 2
        emb = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb

# --- Conditional UNet ---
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
    def __init__(self, dim=64, channels=1, time_dim=256, num_classes=10):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        # 클래스 정보를 위한 임베딩 추가
        self.label_emb = nn.Embedding(num_classes, time_dim)

        self.inc = conv_block(channels, dim)
        self.down1 = conv_block(dim, dim*2)
        self.down2 = conv_block(dim*2, dim*4)
        
        self.up1 = conv_block(dim*4 + dim*2, dim*2)
        self.up2 = conv_block(dim*2 + dim, dim)
        
        self.pool = nn.AvgPool2d(2)
        self.up_sample = nn.Upsample(scale_factor=2, mode='nearest')
        self.out = nn.Conv2d(dim, channels, 1)

        self.time_label_to_bottleneck = nn.Linear(time_dim, dim*4)

    def forward(self, x, t, y):
        # t_emb와 y_emb를 결합하여 조건 부여
        t_emb = self.time_mlp(t)
        y_emb = self.label_emb(y)
        condition = t_emb + y_emb  # 융합

        x1 = self.inc(x)
        x2 = self.down1(self.pool(x1))
        x3 = self.down2(self.pool(x2))

        # Bottleneck에 조건 주입
        t_proj = self.time_label_to_bottleneck(condition)
        x3 = x3 + t_proj.view(x3.size(0), -1, 1, 1)

        u1 = self.up_sample(x3)
        u1 = torch.cat([u1, x2], dim=1)
        u1 = self.up1(u1)

        u2 = self.up_sample(u1)
        u2 = torch.cat([u2, x1], dim=1)
        u2 = self.up2(u2)

        return self.out(u2)

# --- 데이터 준비 ---
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

# --- 학습 루프 ---
model = ConditionalUNet().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
mse = nn.MSELoss()

with open(LOG_FILE, "w") as f:
    f.write(f"Diffusion Training Started on {device}\n")

start_time = time.time()
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    for i, (img, labels) in enumerate(loader):
        img, labels = img.to(device), labels.to(device)
        t = torch.randint(0, T, (img.size(0),), device=device).long()
        
        xt, noise = q_sample(img, t)
        pred_noise = model(xt, t, labels)
        
        loss = mse(pred_noise, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        
    avg_loss = epoch_loss / len(loader)
    log_msg = f"Epoch {epoch} | Loss: {avg_loss:.6f} | Time: {time.time() - start_time:.2f}s"
    with open(LOG_FILE, "a") as f:
        f.write(log_msg + "\n")
    
    # 5에포크마다 체크포인트 저장
    if epoch % 5 == 0 or epoch == EPOCHS - 1:
        torch.save(model.state_dict(), f"{SAVE_DIR}/diffusion_v1_epoch_{epoch}.pt")

with open(LOG_FILE, "a") as f:
    f.write("Training Complete.\n")
