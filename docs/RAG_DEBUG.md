RAG 디버그 엔드포인트 사용법

개요
- 답변 초안 생성에 사용된 RAG 컨텍스트를 확인할 수 있는 디버그 엔드포인트를 제공합니다.
- 검색기는 기본적으로 문자 n‑그램 TF‑IDF(lexical)를 사용합니다.
- `RAG_ENABLE_SEMANTIC=1`로 설정하면 SentenceTransformer 임베딩(semantic)을 함께 계산해 하이브리드 점수로 랭킹합니다.

엔드포인트
- `POST /retrieval_debug`

요청 예시

```
POST http://localhost:5001/retrieval_debug
Content-Type: application/json

{
  "review_text": "리뷰 본문을 여기에 입력",
  "top_k": 3
}
```

응답 예시

```json
{
  "success": true,
  "items": [
    {"rank": 1, "index": 3, "score": 0.183221, "lexical_score": 0.120114, "semantic_score": 0.000000, "content": "..."},
    {"rank": 2, "index": 2, "score": 0.162004, "lexical_score": 0.098220, "semantic_score": 0.000000, "content": "..."},
    {"rank": 3, "index": 4, "score": 0.151990, "lexical_score": 0.090002, "semantic_score": 0.000000, "content": "..."}
  ],
  "context": "..."
}
```

비고
- 유사도 기준으로 상위 `top_k` 청크를 반환합니다. `top_k` 기본값은 3입니다.
- 검색 점수가 0인 청크는 반환하지 않으므로 무관한 질의에는 `items`가 비어 있을 수 있습니다.
- 지침 파일(`scripts/reaction_instruction.txt`)이 없거나 색인이 실패하면 빈 결과가 반환됩니다.
- 하이브리드 점수는 `score = (lexical_weight * lexical_score) + (semantic_weight * semantic_score)` 형태로 결합됩니다.
- 환경변수
  - `RAG_ENABLE_SEMANTIC=1` : 임베딩 기반 검색 활성화 (기본값 0)
  - `RAG_LEXICAL_WEIGHT=0.35` : lexical 가중치 (0~1, 기본값 0.35)
  - `RAG_EMBEDDING_MODEL=jhgan/ko-sroberta-multitask` : 임베딩 모델 이름
