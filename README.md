# 표면 검사 랩

KolektorSDD 데이터로 학습한 HOG·밝기 특징 기반 정상/불량 분류 교육용 웹앱입니다. 특정 제품의 품질을 보증하거나 실제 제조 판정을 대체하지 않습니다.

## 로컬 실행 (Windows 11 / VS Code / Python 3.13)

프로젝트 루트에서 PowerShell을 열고 가상환경을 만든 뒤 의존성을 설치합니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

KolektorSDD 원본은 `data\KolektorSDD\kosXX`에 둡니다. 데이터는 읽기 전용으로 사용하며 `.gitignore`와 Vercel 설정에서 원본 폴더와 학습용 목록을 제외합니다.

### 학습 명령

```powershell
python -m scripts.prepare_data
python -m scripts.train_model
python -m scripts.build_demo_samples
```

준비 스크립트는 쌍 누락·중복·디코딩 오류를 확인하고 `artifacts\labels.csv` 및 `artifacts\splits.json`을 생성합니다. 학습은 고정 시드로 `kosXX` 그룹을 나누고, 학습 데이터로만 스케일러를 적합하며, 검증 데이터에서 임계값을 선택한 후 시험 데이터를 평가합니다. 모델과 전처리 규격은 `models\`에, 평가 결과와 오분류 사례는 로컬 전용 `artifacts\`에 저장됩니다. UI의 점수는 보정된 실제 불량 확률이 아닙니다.

이미 준비된 산출물을 보호하기 위해 생성 파일이 있으면 스크립트가 덮어쓰지 않습니다. 재생성을 의도한 경우에만 각 명령에 `--force`를 추가하세요. 카메라는 localhost 또는 HTTPS 환경에서 사용할 수 있습니다.

### 앱 실행 명령

```powershell
python -m uvicorn main:app --reload
```

브라우저에서 `http://127.0.0.1:8000`을 엽니다.

## 기능 및 데이터 처리

- 사진 업로드, 고정 순서 시험 샘플, PC·스마트폰 카메라 입력을 동일 전처리와 모델로 검사합니다.
- 이미지 업로드 크기는 Vercel 기본 함수 요청 한도보다 작게 4 MiB로 제한합니다.
- 시험 샘플은 시험 분할에서 라벨별 사전순으로 선정하며, 모델이 맞힌 결과만 골라 넣지 않습니다. 배포에는 소수의 JPG 샘플만 포함하고 마스크는 포함하지 않습니다.
- Gemini 초안은 사용자가 입력한 API 키와 검사 결과·제품명·메모만 사용합니다. 키는 브라우저 저장소에 기록되지 않고, 요청 헤더로만 전송되어 서버에서 로그나 파일에 저장하지 않습니다. 텍스트만 담은 `generateContent` 요청을 사용하며 원본 사진은 Gemini로 보내지 않습니다. 키를 지우면 브라우저 입력값을 비웁니다.
- Gemini 오류는 실패로 표시하며 연습용 초안으로 자동 대체하지 않습니다. 키 없는 연습용 초안은 AI 생성물과 별도로 표시됩니다.
- 무료 Gemini 티어의 입력은 Google 제품 개선에 사용될 수 있습니다. 무료 티어 사용자는 민감하거나 기밀인 제품 정보·메모를 제출하지 마세요. 프로젝트별 요청 한도는 AI Studio에서 확인하세요.
- 보고서는 수정·검토 확인 후 Word `.docx`로 내려받습니다. 사진, API 키, 사용자 입력은 서버 파일에 저장하지 않습니다.

## GitHub 및 Vercel 배포

1. GitHub에 새 저장소를 만들고 프로젝트 코드를 올립니다. `data\`, `artifacts\`, `.venv\`, `.env`는 `.gitignore`로 제외되어야 합니다. `models\model.joblib`, `models\preprocessing.json`, `vision_app\demo_samples.json`, `public\samples\`만 모델 및 소수 데모 샘플로 배포합니다.
2. Vercel에서 **Add New → Project**를 선택해 GitHub 저장소를 연결하고 배포합니다. `.python-version`은 Python 3.13을 지정하며 `main.py`의 FastAPI `app`을 함수 진입점으로 사용합니다. `public\`의 정적 파일은 CDN에서 제공됩니다.
3. 배포 후 `/api/health`에서 `model_ready: true`인지 확인합니다. 모델 산출물이 저장소의 `models\`에 있어야 합니다.
4. 카메라 기능은 배포된 HTTPS 주소에서 확인합니다. Vercel 무료 요청 본문 크기 제한은 4.5 MB이므로 앱의 4 MiB 이미지 제한을 유지합니다.
5. Gemini 키는 서버 환경변수로 등록하지 않습니다. 사용자가 본인 키를 브라우저에서 입력해 요청 때만 사용합니다. 다만 사용자 입력은 브라우저에서 앱 서버를 거쳐 Google로 전송되므로, 민감정보 제출을 피하고 무료 티어의 데이터 처리 안내를 읽도록 합니다.

공식 문서상 Vercel Python 함수의 비압축 번들 기본 한도는 500 MB이며, 의존성과 모델을 포함한 실제 배포 빌드에서 한도를 확인해야 합니다. Vercel 배포에는 사용자 계정과 저장소 연결 권한이 필요하므로 이 저장소에서는 실제 배포를 수행하지 않았습니다.

## 외부 서비스 및 배포 문서 확인

2026-12-04에 공식 문서를 확인했습니다.

- [Gemini 3.5 Flash-Lite 모델 및 가격](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite): 안정 모델, 무료 입력·출력, 입력의 제품 개선 사용 안내.
- [Gemini GenerateContent API](https://aistudio.google.com/api-reference/generate-content): `POST /v1beta/models/{model}:generateContent` 요청 규격.
- [Gemini 요금제](https://aistudio.google.com/docs/pricing) 및 [요청 한도](https://aistudio.google.com/docs/rate-limits): 한도는 프로젝트·사용 등급별로 달라 AI Studio에서 확인.
- [Google GenAI SDK](https://aistudio.google.com/docs/libraries): Google 권장 SDK.
- [Vercel Python Runtime](https://vercel.com/docs/functions/runtimes/python): Python 3.13, FastAPI 및 Python 함수 지원.
- [Vercel FastAPI 배포](https://vercel.com/docs/frameworks/backend/fastapi): `main.py`의 FastAPI `app` 진입점과 `public/` 정적 파일 지원.
- [Vercel 함수 한도](https://vercel.com/docs/functions/limitations): Python 번들 기본 500 MB, 요청 본문 기본 4.5 MB.

## 검사

```powershell
python -m pytest
```
