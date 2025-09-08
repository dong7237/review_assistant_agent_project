RAG 디버그 엔드포인트 사용법

개요
- 답변 초안 생성에 사용된 RAG 컨텍스트를 확인할 수 있는 디버그 엔드포인트를 제공합니다.
- 검색기는 문자 n‑그램 기반 TF‑IDF를 사용하며, 상위 매칭 청크와 유사도 점수를 반환합니다.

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
    {"rank": 1, "index": 3, "score": 0.183221, "content": "..."},
    {"rank": 2, "index": 2, "score": 0.162004, "content": "..."},
    {"rank": 3, "index": 4, "score": 0.151990, "content": "..."}
  ],
  "context": "..."
}
```

비고
- 유사도 기준으로 상위 `top_k` 청크를 반환합니다. `top_k` 기본값은 3입니다.
- 지침 파일(`scripts/reaction_instruction.txt`)이 없거나 색인이 실패하면 빈 결과가 반환됩니다.
