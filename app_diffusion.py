import streamlit as st
import torch
import torch.nn as nn
import math
from torchvision import datasets, transforms, utils
import numpy as np

# --- 모델 구조 (학습된 모델과 동일) ---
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

# --- 설정 및 로드 ---
T = 200
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1.0 - betas
alpha_cumprod = torch.cumprod(alphas, dim=0)

@st.cache_resource
def load_model():
    model = ConditionalUNet()
    # 가장 마지막 에포크인 18(또는 저장된 마지막 파일) 로드
    model.load_state_dict(torch.load("diffusion_project/checkpoints/model_epoch_18.pt", map_location="cpu"))
    model.eval()
    return model

@st.cache_data
def get_original_samples(target_idx, num_samples=4):
    ds = datasets.MNIST(root="./data", train=False, download=True, transform=transforms.ToTensor())
    indices = np.where(ds.targets == target_idx)[0][:num_samples]
    samples = torch.stack([ds[i][0] for i in indices])
    grid = utils.make_grid(samples, nrow=4, pad_value=1)
    return grid.permute(1,2,0).numpy()

# --- UI ---
st.set_page_config(page_title="Diffusion Generation Analysis", page_icon="🔬", layout="wide")
st.title("Conditional Diffusion Image Generation (MNIST)")
st.markdown("""
이 시스템은 Denoising Diffusion Probabilistic Models(DDPM)의 원리를 기반으로 하며, 특정 숫자 클래스를 조건으로 입력받아 이미지를 생성합니다.
""")

model = load_model()

st.sidebar.header("Generation Control")
digit = st.sidebar.selectbox("Target Digit (0-9)", list(range(10)))
num_samples = st.sidebar.slider("Number of Samples", 1, 16, 4)

col1, col2 = st.columns(2)

with col1:
    st.subheader(f"Ground Truth: Digit {digit}")
    orig = get_original_samples(digit, num_samples)
    st.image(orig, use_container_width=True)
    st.caption("MNIST Test Dataset 원본 이미지")

with col2:
    st.subheader(f"CVAE Generated: Digit {digit}")
    if st.button("✨ Generate Samples"):
        with st.spinner("Denoising process in progress..."):
            x = torch.randn(num_samples, 1, 28, 28)
            # 역과정 샘플링 루프
            for t_step in reversed(range(T)):
                t_batch = torch.full((num_samples,), t_step, dtype=torch.long)
                with torch.no_grad():
                    pred_noise = model(x, t_batch, torch.full((num_samples,), digit, dtype=torch.long))
                
                beta_t = betas[t_step]
                a_t = alphas[t_step]
                a_bar = alpha_cumprod[t_step]
                
                coef1 = 1 / math.sqrt(a_t)
                coef2 = (1 - a_t) / math.sqrt(1 - a_bar)
                x = coef1 * (x - coef2 * pred_noise)
                if t_step > 0:
                    x += math.sqrt(beta_t) * torch.randn_like(x)
            
            x = (x.clamp(-1, 1) + 1) / 2
            gen_grid = utils.make_grid(x, nrow=4, pad_value=1)
            st.image(gen_grid.permute(1,2,0).numpy(), use_container_width=True)
            st.success("샘플링이 완료되었습니다.")

st.divider()
st.markdown("### Model Analysis")
st.info(f"- **Timesteps (T)**: {T} \\n- **Architecture**: Sinusoidal Time Embedding + Conditional U-Net")

st.caption("Diffusion Project | Analysis Tool | Researcher: Kim Min-jae")
