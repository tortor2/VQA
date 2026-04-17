import uuid
import random
import re
import os
from contextlib import asynccontextmanager
from io import BytesIO

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# ──────────────────────────────────────────────
# 1. 챌린지 설정 (로컬 이미지 경로 사용)
# ──────────────────────────────────────────────
# 'static/images/' 폴더 안에 해당 파일들이 있어야 합니다.
CHALLENGES = [
    {
        "path": "static/images/dog.jpg",
        "question_ko": "이 동물은 무엇인가요?",
        "question_en": "What animal is in this image?",
        "keywords": ["dog", "labrador", "개", "강아지", "리트리버"],
    },
    {
        "path": "static/images/cat.jpg",
        "question_ko": "이 동물은 무엇인가요?",
        "question_en": "What animal is in this image?",
        "keywords": ["cat", "고양이"],
    },
    {
        "path": "static/images/apple.jpg",
        "question_ko": "이것은 어떤 과일인가요?",
        "question_en": "What fruit is this?",
        "keywords": ["apple", "사과"],
    }
]

model = None
tokenizer = None
pool: list[dict] = []   # AI가 미리 답해놓은 데이터 저장소
sessions: dict[str, int] = {}

# ──────────────────────────────────────────────
# 2. 핵심 로직 함수
# ──────────────────────────────────────────────

def is_correct(user_ans: str, model_ans: str, keywords: list[str]) -> bool:
    """사용자 답변이 AI 답변이나 키워드에 포함되는지 검증"""
    u = user_ans.lower().strip()
    m = model_ans.lower()
    
    # 1. AI 답변의 단어들이 사용자 답변에 포함되는지 (유연한 매칭)
    for word in re.findall(r"\w+", m):
        if len(word) > 2 and word in u:
            return True
            
    # 2. 수동 지정 키워드 포함 여부
    for kw in keywords:
        if kw.lower() in u:
            return True
    return False

# ──────────────────────────────────────────────
# 3. 서버 시작 시 실행되는 로직 (모델 로드 및 사전 추론)
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer, pool

    print("\n" + "="*50)
    print("[1/2] Moondream2 모델 로딩 중 (3060 GPU 사용)...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 모델 로드
    model = AutoModelForCausalLM.from_pretrained(
        "vikhyatk/moondream2",
        revision="2024-08-26",
        trust_remote_code=True,
    ).to(device)
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(
        "vikhyatk/moondream2",
        revision="2024-08-26",
        trust_remote_code=True,
    )
    print(f"      ✅ 모델 로드 완료 (장치: {device})")

    print("\n[2/2] 로컬 이미지 사전 추론(Pre-Caching) 시작...")
    
    for c in CHALLENGES:
        if not os.path.exists(c["path"]):
            print(f"   ❌ 파일 없음: {c['path']} (건너뜀)")
            continue
            
        try:
            img = Image.open(c["path"]).convert("RGB")
            with torch.no_grad():
                # 이미지 인코딩 및 질문 답변 생성
                enc = model.encode_image(img)
                ans = model.answer_question(enc, c["question_en"], tokenizer)
            
            pool.append({
                "path": c["path"],
                "question_ko": c["question_ko"],
                "model_answer": ans,
                "keywords": c["keywords"],
            })
            print(f"   ✅ 준비 완료: {c['path']} -> AI 답변: {ans}")
        except Exception as e:
            print(f"   ❌ 오류 발생: {c['path']} ({e})")

    print(f"\n🚀 총 {len(pool)}개의 챌린지가 활성화되었습니다.")
    print("="*50 + "\n")
    
    yield
    print("서버를 종료합니다.")

# ──────────────────────────────────────────────
# 4. FastAPI 앱 설정 및 엔드포인트
# ──────────────────────────────────────────────

app = FastAPI(lifespan=lifespan)

# CORS 설정 (프론트엔드 통신 허용)
app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"], 
    allow_methods=["*"], 
    allow_headers=["*"]
)

# 정적 파일 경로 연결 (이미지 및 HTML)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def root():
    """메인 페이지 반환"""
    return FileResponse("static/index.html")

@app.get("/api/challenge")
def get_challenge():
    """사용자에게 랜덤 챌린지 이미지와 세션 ID 제공"""
    if not pool:
        raise HTTPException(503, "사용 가능한 챌린지가 없습니다.")
    
    idx = random.randrange(len(pool))
    sid = str(uuid.uuid4())
    sessions[sid] = idx
    
    c = pool[idx]
    # 프론트엔드에서 접근 가능한 URL로 변환하여 전달
    return {
        "session_id": sid, 
        "image_url": f"/{c['path']}", 
        "question": c["question_ko"]
    }

class VerifyReq(BaseModel):
    session_id: str
    answer: str

@app.post("/api/verify")
def verify(req: VerifyReq):
    """사용자 답변 검증"""
    idx = sessions.pop(req.session_id, None)
    if idx is None:
        raise HTTPException(400, "세션이 만료되었거나 유효하지 않습니다.")
        
    c = pool[idx]
    is_ok = is_correct(req.answer, c["model_answer"], c["keywords"])
    
    return {
        "correct": is_ok, 
        "message": "인증 성공!" if is_ok else "정답이 아닙니다. 다시 시도하세요."
    }

if __name__ == "__main__":
    import uvicorn
    # 서버 실행 (uvicorn server:app --reload 대신 직접 실행 가능)
    uvicorn.run(app, host="0.0.0.0", port=8000)