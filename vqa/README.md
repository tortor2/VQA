VQA 기반 지능형 CAPTCHA 시스템

본 프로젝트는 **Moondream2(경량 Vision-Language Model)**를 활용하여, 이미지의 내용을 이해하고 질문에 답하는 방식의 차세대 인증 시스템입니다. 단순히 사물을 찾는 기존 방식을 넘어, 자연어 처리를 통한 유연한 정답 검증과 선별적 보안 노출로 **보안성**과 **사용자 편의성(UX)**을 동시에 잡았습니다.

---

## 🛠️ 주요 특징 (Tech Stack)

* **Backend:** FastAPI (Python)
* **AI Engine:** `Moondream2` (VLM) - 온프레미스 GPU(RTX 3060) 최적화
* **Verification:** AI 추론 결과 + 키워드 매칭 기반 유연한 검증
* **Optimization:** 서버 기동 시 사전 추론(Pre-Caching)을 통한 응답 속도 극대화

---

## 📋 사전 요구 사항 (Requirements)

* **OS:** Windows / Linux / macOS
* **Python:** 3.9 이상 권장
* **Hardware:** **NVIDIA GPU (VRAM 4GB 이상)** 권장 (3060 그래픽카드 최적화)
* **CUDA:** 설치 권장

---

## ⚙️ 설치 및 실행 방법

### 1. 가상환경 생성 및 활성화
```bash
python -m venv .venv
# Windows (PowerShell)
& .venv\\Scripts\\Activate.ps1

필수 라이브러리

pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
pip install fastapi uvicorn requests pillow transformers einops accelerate


서버 실행

python server.py



브라우저 주소창에 http://localhost:8000 입력 후 접속