# 호텔 리뷰 케어 에이전트 (Local MVP)

[데이콘 프로젝트 소개 링크](https://dacon.io/competitions/official/236553/codeshare/12904?page=1&dtype=random)

로컬에서 돌아가는 “리뷰 수집 + 관리자 콘솔 + AI 초안 생성” MVP입니다.
고객이 남긴 리뷰는 CSV에 저장되고, 관리자는 콘솔에서 감성/긴급도와 가이드라인 근거(RAG)를 보면서 답변 초안을 만들고 저장할 수 있습니다.

## 구성

- `user/`: 고객용 페이지 (리뷰 작성/열람)
- `admin/`: 관리자 콘솔 (대시보드, 긴급 리뷰 우선 정렬, AI 초안 생성/저장)
- `scripts/`: Flask 백엔드 + 에이전트
- `data/reviews.csv`: 리뷰 저장소(CSV)
- `docs/RAG_DEBUG.md`: RAG 디버그 엔드포인트 가이드

## 빠른 시작

### 1) 설치

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

### 2) 로컬 LLM 실행 (LM Studio 기준)

이 프로젝트는 기본 설정으로 **LM Studio의 OpenAI 호환 서버**를 사용합니다.

1. LM Studio에서 모델 `google/gemma-3-4b`를 선택
2. “OpenAI Compatible Server”를 켜고 주소가 `http://localhost:1234/v1`인지 확인

다른 OpenAI 호환 엔드포인트를 써도 됩니다. (기본값은 아래 “환경변수” 참고)

### 3) 백엔드 서버 실행

권장:

```powershell
python -m scripts.backend_server
```

직접 실행:

```powershell
python scripts\\backend_server.py
```

### 4) 화면 접속

- 관리자 콘솔: `http://localhost:5001/`
- 고객 페이지: `http://localhost:5001/user`

## 사용 방법

1. 고객 페이지(`/user`)에서 리뷰를 하나 등록합니다.
2. 관리자 콘솔(`/`)을 열면 방금 등록한 리뷰가 목록에 보입니다.
3. (선택) “전체 리뷰 재분석”을 누르면 CSV 전체에 대해 감성/긴급도를 다시 계산합니다.
4. 각 리뷰 카드에서 “AI 초안 생성”을 누르면:
   - 가이드라인 검색 결과(근거)
   - 리뷰 분석 계획(설명)
   - 5문장 구조
   - 최종 초안
     이 한 번에 생성됩니다.
5. “초안 저장”을 누르면 CSV의 `saved_draft` 컬럼에 저장되고, 고객 페이지에도 “호텔 답변”으로 표시됩니다.

## 주요 기능

- 리뷰 저장: `/submit_review` → `data/reviews.csv`에 append
- 실시간 목록: `/get_reviews` (timestamp 내림차순 반환)
- 감성/긴급도
  - 리뷰 등록 시 1건 분류: `classify_review()`
  - 전체 재분석: 관리자 콘솔 버튼 → `/run_sentiment_analysis`
- 초안 생성: `/generate_draft`
  - 가이드라인 검색(RAG) → 설명가능한 계획(plan) → 5문장 구조(structure) → 초안(draft)
  - 기존 저장 초안과의 **유사도 점검** 후 필요 시 표현 다양화 재시도
- 저장: `/save_draft` (CSV의 `saved_draft` 컬럼 갱신)

## 환경변수

### LLM

- `LLM_BASE_URL` (기본 `http://localhost:1234/v1`)
- `LLM_MODEL` (기본 `google/gemma-3-4b` <- 원하는 모델로 변경 가능하지만 Gemma 계열 모델이 가장 우수)
- `DRAFT_TEMPERATURE` (기본 `0.7`)
- 모델을 “한 군데에서만” 바꾸려면 `scripts/settings.py`의 `LLM_MODEL`만 수정하면 됩니다. (`LLM_MODEL` 환경변수를 설정하면 그 값이 우선합니다.)

### RAG (가이드라인 검색)

기본은 **TF‑IDF(lexical)만 사용**합니다. 임베딩 검색을 켜면(처음 실행 시 모델 다운로드가 필요할 수 있음) 하이브리드 점수로 랭킹합니다.

- `RAG_ENABLE_SEMANTIC` (기본 `0`, `1`이면 semantic 활성화)
- `RAG_LEXICAL_WEIGHT` (기본 `0.35`, 0~1)
- `RAG_EMBEDDING_MODEL` (기본 `jhgan/ko-sroberta-multitask`)

## 데이터 스키마 (`data/reviews.csv`)

기본 컬럼:

- `timestamp` (ISO 8601, UTC)
- `name`
- `rating` (1~5)
- `review`
- `saved_draft`
- `sentiment` (예: `긍정|부정|중립`)
- `urgency` (예: `낮음|중간|높음`)

## 운영 메모 (MVP)

- 관리자 인증/권한 처리는 없습니다. 로컬 환경에서만 사용하세요.
- CSV는 동시 쓰기에 취약할 수 있습니다(프로덕션이면 DB/락 도입 권장).
