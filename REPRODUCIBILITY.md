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

아래 명령은 저장소 루트에서 실행한다. Uvicorn의 `--env-file .env`로 앱을 가져오기 전에 DB, 인증, 파이프라인 설정을 읽는다. 개별 더미 설정(`PIPELINE_DUMMY_VAD`, `PIPELINE_DUMMY_VLM`, `PIPELINE_DUMMY_AGENT`)은 전체 설정(`PIPELINE_DUMMY`)보다 우선한다. 아래 예시는 개별 설정을 주석 처리한 기본 템플릿을 기준으로 한다.

## 3. 실행

```bash
# 더미 모드 (모델 없이 전체 파이프라인 동작 — 재현 확인용 기본 경로)
PIPELINE_DUMMY=true uvicorn app.api.main:app --env-file .env --host 0.0.0.0 --port 8000

# 부분 실제 (실제 VAD + 더미 VLM/Agent)
PIPELINE_DUMMY_VAD=false PIPELINE_DUMMY_VLM=true PIPELINE_DUMMY_AGENT=true uvicorn app.api.main:app --env-file .env --port 8000

# 전체 실제 모델 (4절의 모델 파일 및 로더 기본 경로를 준비한 뒤 실행)
PIPELINE_DUMMY=false uvicorn app.api.main:app --env-file .env --port 8000
```

스모크 테스트: `pytest tests/test_api_smoke.py`

## 4. 모델 경로

`src/utils/config.py`는 저장소 루트의 `.env`를 읽는다. 이 모듈의 경로 조회 함수를 호출하는 코드에서는 다음 키를 사용한다.

```dotenv
VLM_MODEL_PATH=/path/to/vision-model.gguf
VLM_MMPROJ_PATH=/path/to/vision-projector.gguf
AGENT_TEXT_MODEL_PATH=/path/to/text-model.gguf
```

FastAPI 카메라 파이프라인은 실제 VLM을 만들 때 모델 경로 인자를 생략하므로 `src/vlm/analyzer.py`의 기본 경로를 사용한다. 로컬 Agent도 `src/agent/base.py`의 기본값 또는 호출자가 전달한 `llm` 설정을 사용한다. 실제 모델 모드에서는 해당 로더가 기대하는 위치에 모델 파일을 준비한다. 위 환경변수 세 개만 설정해도 이들 기본 경로가 바뀌는 것은 아니다.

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

위 FastAPI 실행에서 사용할 GPU 번호는 `GPU_ID`로 지정한다(기본 0).
