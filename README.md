# MNIST Conditional Diffusion Generator

Denoising Diffusion Probabilistic Models(DDPM)의 핵심 원리를 활용하여 MNIST 숫자 이미지를 생성하는 프로젝트입니다. 본 프로젝트는 타임스텝 임베딩과 클래스 레이블 임베딩을 결합한 Conditional U-Net 아키텍처를 사용하여 특정 숫자를 지정하여 생성할 수 있는 기능을 제공합니다.

## 프로젝트 개요
본 실험은 가우시안 노이즈로부터 데이터를 복원하는 역과정(Reverse Process)을 학습함으로써 정교한 이미지 생성을 목표로 합니다.

- **Forward Process**: 원본 데이터에 단계적으로 노이즈를 추가하여 완전한 가우시안 노이즈 상태로 전환
- **Reverse Process**: 학습된 모델을 통해 각 단계에서 추가된 노이즈를 예측하고 제거하여 원본 데이터를 복원
- **Conditioning**: Sinusoidal 타임 임베딩과 레이블 임베딩을 더해 모델이 특정 클래스의 특징을 반영하도록 설계

## 주요 기능
- **Conditional Generation**: 0부터 9까지의 숫자 중 원하는 클래스를 선택하여 이미지 생성 가능
- **Interactive Dashboard**: Streamlit을 활용하여 원본 데이터(Ground Truth)와 생성된 데이터를 실시간으로 비교 분석 가능
- **MPS 가속 지원**: Apple Silicon(M1/M2/M3) 환경에서 MPS(Metal Performance Shaders)를 통한 고속 학습 및 추론 지원

## 기술 스택
- **Framework**: PyTorch
- **Visualization**: Streamlit, Matplotlib
- **Dataset**: MNIST

## 실행 방법

### 패키지 설치
```bash
pip install torch torchvision streamlit numpy
```

### 웹 대시보드 실행
```bash
streamlit run app_diffusion.py
```

## 프로젝트 구조
- `app_diffusion.py`: Streamlit 기반의 생성 및 분석용 웹 대시보드
- `train.py`: Conditional Diffusion 모델 학습 스크립트
- `checkpoints/`: 에폭별 모델 가중치 저장 폴더

## 제작
- 김민재 (Kim Min-jae)
