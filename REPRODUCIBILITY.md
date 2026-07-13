# Reproducibility

깨끗한 환경에서 이 저장소를 그대로 재현하기 위한 기준 문서.

## 1. 환경

- Python 3.9 (Dockerfile 기준: `python:3.9-slim`)
- Conda 환경 이름 예시: `agent`

```bash
conda create -n agent python=3.9 -y
conda activate agent
pip install -r requirements.txt
```

### 결정적 설치 (버전 고정)

현재 `requirements.txt`는 대부분 `>=` 범위 지정이라 설치 시점에 따라 버전이 달라진다. 재현 재실행에는 정확 버전을 고정한 잠금 파일을 쓴다.

```bash
# 동작하는 환경에서 한 번 생성해 커밋
pip freeze > requirements.lock
# 재현 설치
pip install -r requirements.lock
```

## 2. 환경변수

```bash
cp .env.example .env
# 최소한 아래는 반드시 변경
#   JWT_SECRET_KEY  (기본값은 dev용, 운영/공유 금지)
```

## 3. 실행

```bash
# 더미 모드 (모델 없이 전체 파이프라인 동작 — 재현 확인용 기본 경로)
PIPELINE_DUMMY=true uvicorn app.api.main:app --host 0.0.0.0 --port 8000

# 부분 실제 (실제 VAD + 더미 VLM/Agent)
PIPELINE_DUMMY_VLM=true PIPELINE_DUMMY_AGENT=true uvicorn app.api.main:app --port 8000

# 전체 실제 모델 (아래 4번 모델 경로 설정 필요)
uvicorn app.api.main:app --port 8000
```

스모크 테스트: `pytest tests/test_api_smoke.py`

## 4. 모델 경로 (하드코딩 → 환경변수)

실제 모델 모드에서 쓰는 GGUF 경로가 소스 여러 곳에 절대경로로 박혀 있다(`/data/DJ/...`, `/home/...`). 다른 머신에서 그대로 실행되지 않으므로 환경변수로 지정한다. `.env`에 다음을 설정:

```bash
VISION_MODEL_PATH=/path/to/Qwen2.5-VL-7B-Instruct-q4_k_m.gguf
MM_PROJ_PATH=/path/to/Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf
TEXT_MODEL_PATH=/path/to/Qwen3-8B-Q4_K_M.gguf
```

절대경로가 남아 있는 위치 (환경변수/설정으로 옮길 대상):

- `configs/config.yaml` — text/vision 모델 경로 3곳
- `src/utils/config.py` — 탐색 경로 목록
- `src/agent/base.py` — `VISION_MODEL_PATH` 등 기본값
- `src/vlm/analyzer.py`, `src/vlm/analyzer_lightweight.py`, `src/vlm/adaptive_analyzer.py` — 기본 모델 경로
- `app/e2e_system.py` — VLM 기본 경로 폴백

## 5. 결정성 (시드)

전역 시드가 설정돼 있지 않아 실행마다 결과가 달라질 수 있다(예: `app/e2e_system.py`의 폴백 스코어가 `np.random` 사용). 재현이 필요하면 진입점에서 아래를 호출한다.

```python
import os, random, numpy as np, torch
def seed_everything(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
```

## 6. GPU

`GPU_ID` 환경변수로 지정한다(기본 0). 특정 머신의 GPU 인덱스를 코드/CLI 기본값으로 두지 않는다.
