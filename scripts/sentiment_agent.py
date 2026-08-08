import json
from typing import List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
try:
    from .draft_agent import retrieve_guidelines
    from .review_store import locked_reviews, read_reviews, write_reviews
except ImportError:
    from draft_agent import retrieve_guidelines
    from review_store import locked_reviews, read_reviews, write_reviews

# Strictly use LM Studio local model (no fallback)
try:
    try:
        from .settings import LLM_BASE_URL, LLM_MODEL, SENTIMENT_TEMPERATURE
    except ImportError:
        from settings import LLM_BASE_URL, LLM_MODEL, SENTIMENT_TEMPERATURE
    sentiment_agent_llm = ChatOpenAI(
        base_url=LLM_BASE_URL,  # LM Studio OpenAI-compatible endpoint
        api_key="not-needed",
        model=LLM_MODEL,
        temperature=SENTIMENT_TEMPERATURE,
    )
except Exception as e:
    print(f"감성 분석 LLM 연결 오류: {e}")
    sentiment_agent_llm = None

SENTIMENT_PROMPT = PromptTemplate(
    template=(
        "당신은 호텔 리뷰의 감성과 긴급도를 분류합니다.\n"
        "아래 [참고 가이드라인]을 참고하여 반드시 JSON 형식만 출력하세요. 다른 텍스트는 출력하지 마세요.\n"
        "형식: {{\"sentiment\": \"긍정|부정|중립\", \"urgency\": \"낮음|중간|높음\"}}\n\n"
        "긴급도 기준(요약):\n"
        "- 높음: 안전/위생/법적 문제, 차별/폭언, 심각한 운영 장애, 즉시 조치 필요.\n"
        "- 중간: 서비스 불만/품질 이슈, 예약 문제 등 개선 필요.\n"
        "- 낮음: 일반/경미 불만, 칭찬, 정보 문의.\n\n"
        "[참고 가이드라인]:\n{context}\n\n[리뷰]:\n{review_text}\n출력:"
    ),
    input_variables=["review_text", "context"]
)

ALLOWED_SENTIMENTS = {"긍정", "부정", "중립"}
ALLOWED_URGENCIES = {"낮음", "중간", "높음"}


def _extract_json_block(text: str) -> dict:
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.endswith("```"):
            s = s.rsplit("```", 1)[0]
    s = s.strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("모델 출력에서 JSON 블록을 찾지 못했습니다.")
    obj_str = s[start:end+1]
    return json.loads(obj_str)


def _validated_labels(data: dict) -> dict:
    sentiment = str(data.get("sentiment", "")).strip()
    urgency = str(data.get("urgency", "")).strip()
    if sentiment not in ALLOWED_SENTIMENTS or urgency not in ALLOWED_URGENCIES:
        raise ValueError("감성 또는 긴급도 라벨이 허용된 값이 아닙니다.")
    return {"sentiment": sentiment, "urgency": urgency}


def classify_review(review_text: str) -> dict:
    """Classify a single review's sentiment and urgency using the same LLM+prompt.

    Returns a dict: {"sentiment": str, "urgency": str}
    If the LLM is unavailable or parsing fails, returns empty strings.
    """
    try:
        if not sentiment_agent_llm:
            return {"sentiment": "", "urgency": ""}
        context = retrieve_guidelines(review_text)
        prompt = SENTIMENT_PROMPT.format(review_text=review_text, context=context)
        resp = sentiment_agent_llm.invoke(prompt)
        raw = (getattr(resp, 'content', None) or '').strip()
        data = _extract_json_block(raw)
        return _validated_labels(data)
    except Exception:
        # Fail open: do not block storing reviews
        return {"sentiment": "", "urgency": ""}


def analyze_sentiments(csv_path: str) -> int:
    if not sentiment_agent_llm:
        raise RuntimeError("감성 분석 에이전트를 사용할 수 없습니다.")
    with locked_reviews():
        df = read_reviews(csv_path)
        # Normalize potential quoted header names
        df.rename(columns=lambda c: str(c).strip().strip('"').strip("'"), inplace=True)
        sentiments: List[str] = []
        urgencies: List[str] = []
        for _, row in df.iterrows():
            review_text = str(row.get('review', ''))
            context = retrieve_guidelines(review_text)
            prompt = SENTIMENT_PROMPT.format(review_text=review_text, context=context)
            resp = sentiment_agent_llm.invoke(prompt)
            raw = (getattr(resp, 'content', None) or '').strip()
            labels = _validated_labels(_extract_json_block(raw))
            sentiments.append(labels["sentiment"])
            urgencies.append(labels["urgency"])
        df['sentiment'] = sentiments
        df['urgency'] = urgencies
        write_reviews(csv_path, df)
        return len(df)
