import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, utils
import math
import numpy as np
import time

# ------------------------------------------------------------
# 1. Model Structure (Conditional UNet)
# ------------------------------------------------------------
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
        emb = t_emb + l_emb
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

# ------------------------------------------------------------
# 2. Diffusion Parameters
# ------------------------------------------------------------
T = 200
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1.0 - betas
alpha_cumprod = torch.cumprod(alphas, dim=0)

# ------------------------------------------------------------
# 3. Helper Functions
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    model = ConditionalUNet()
    # 최신 체크포인트 로드
    model.load_state_dict(torch.load("diffusion_project/checkpoints/model_epoch_18.pt", map_location="cpu"))
    model.eval()
    return model

@st.cache_data
def get_original_samples(digit, num_samples=4):
    transform = transforms.Compose([transforms.Resize(28), transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    indices = np.where(dataset.targets == digit)[0]
    selected_indices = indices[:num_samples]
    samples = torch.stack([dataset[i][0] for i in selected_indices])
    grid = utils.make_grid(samples, nrow=4, pad_value=1)
    # Denormalize
    grid = (grid.clamp(-1, 1) + 1) / 2
    return grid.permute(1, 2, 0).numpy()

# ------------------------------------------------------------
# 4. Streamlit UI
# ------------------------------------------------------------
st.set_page_config(page_title="Conditional Diffusion Analysis", page_icon="🔬", layout="wide")

st.title("MNIST Image Generation Analysis using Conditional Diffusion")
st.markdown("""
이 대시보드는 **DDPM(Denoising Diffusion Probabilistic Models)** 기반의 조건부 생성 모델을 분석합니다.
노이즈로부터 단계적으로 이미지를 복원하는 과정을 거치며, 특정 숫자를 조건으로 입력받아 생성합니다.
""")

model = load_model()
device = torch.device("cpu") # Sampling on CPU for stability in Streamlit

# Sidebar
st.sidebar.header("Parameters")
digit = st.sidebar.selectbox("Target Digit (0-9)", list(range(10)))
num_images = st.sidebar.slider("Number of Samples", 1, 16, 4)
sampling_button = st.sidebar.button("✨ Generate Samples")

col1, col2 = st.columns(2)

# Original Samples
with col1:
    st.subheader(f"Ground Truth: Digit {digit}")
    original_grid = get_original_samples(digit, num_images)
    st.image(original_grid, use_container_width=True)
    st.caption("MNIST Dataset 원본 데이터")

# Generated Samples
with col2:
    st.subheader(f"Diffusion Generated: Digit {digit}")
    
    if sampling_button:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Sampling process
        with torch.no_grad():
            x = torch.randn(num_images, 1, 28, 28, device=device)
            labels = torch.full((num_images,), digit, device=device, dtype=torch.long)
            
            for t_step in reversed(range(T)):
                t_batch = torch.full((num_images,), t_step, device=device, dtype=torch.long)
                pred_noise = model(x, t_batch, labels)
                
                beta_t = betas[t_step]
                a_t = alphas[t_step]
                a_bar = alpha_cumprod[t_step]
                
                coef1 = 1 / math.sqrt(a_t)
                coef2 = (1 - a_t) / math.sqrt(1 - a_bar)
                x = coef1 * (x - coef2 * pred_noise)
                
                if t_step > 0:
                    noise = torch.randn_like(x)
                    sigma = math.sqrt(beta_t)
                    x = x + sigma * noise
                
                # Update progress
                if t_step % 20 == 0:
                    progress = (T - t_step) / T
                    progress_bar.progress(progress)
                    status_text.text(f"Denoising Step: {T - t_step}/{T}")
            
            progress_bar.progress(1.0)
            status_text.text("Generation Complete")
            
            # Denormalize and Display
            x = (x.clamp(-1, 1) + 1) / 2
            gen_grid = utils.make_grid(x, nrow=4, pad_value=1)
            st.image(gen_grid.permute(1, 2, 0).numpy(), use_container_width=True)
            st.caption(f"T={T} 단계를 거쳐 복원된 생성 이미지")
    else:
        st.info("사이드바의 'Generate Samples' 버튼을 눌러 생성을 시작하세요.")

st.divider()
st.markdown("### Model Specifications")
st.info(f"""
- **Architecture**: Sinusoidal Time Embedding + Conditional U-Net
- **Time Steps (T)**: {T}
- **Beta Schedule**: Linear (1e-4 to 0.02)
- **Training Epochs**: 20
""")

st.caption("Analysis Tool | Researcher: Kim Min-jae")
