import os
from typing import List, Dict, Any, Callable

import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
try:
    from .rag_pipeline import guideline_retriever
except ImportError:
    from rag_pipeline import guideline_retriever


# ------------------------------- LLM 초기화 -----------------------------------
try:
    try:
        from .settings import LLM_BASE_URL, LLM_MODEL, DRAFT_TEMPERATURE
    except ImportError:
        from settings import LLM_BASE_URL, LLM_MODEL, DRAFT_TEMPERATURE
    draft_agent_llm = ChatOpenAI(
        base_url=LLM_BASE_URL,  # LM Studio OpenAI-compatible endpoint
        api_key="not-needed",
        model=LLM_MODEL,
        temperature=DRAFT_TEMPERATURE,
    )
except Exception as e:
    print(f"초안 생성 LLM 연결 오류: {e}")
    draft_agent_llm = None


def _retrieve_with_scores(text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    if not guideline_retriever:
        return []
    results = guideline_retriever.retrieve(text, top_k=top_k)
    return [r.to_dict() for r in results]

def retrieve_guidelines(text: str, top_k: int = 2) -> str:
    items = _retrieve_with_scores(text, top_k=top_k)
    if not items:
        return ""
    return "\n\n---\n\n".join([r["content"] for r in items])


def retrieve_guidelines_with_scores(text: str, top_k: int = 3) -> Dict[str, Any]:
    items = _retrieve_with_scores(text, top_k=top_k)
    context = "\n\n---\n\n".join([r["content"] for r in items]) if items else ""
    return {"items": items, "context": context}


def _strip_code_fences(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.endswith("```"):
            s = s.rsplit("```", 1)[0]
    return (s or "").strip()


def _sanitize_public_reply(text: str, review_text: str) -> str:
    """Best-effort cleanup in case the model outputs markdown or labels."""
    import re

    s = _strip_code_fences(text)
    s = s.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not s:
        return ""

    # Cut off if the model echoes labels or the original review.
    cut_markers = [
        "[고객 리뷰]",
        "[고객리뷰]",
        "고객 리뷰",
        "고객리뷰",
        "[응답 초안]",
        "응답 초안",
    ]
    for marker in cut_markers:
        idx = s.find(marker)
        if idx != -1:
            s = s[:idx].strip()
            break

    # Remove markdown headings and formatting.
    lines: List[str] = []
    for line in s.split("\n"):
        raw = line.strip()
        if not raw:
            continue
        if raw.startswith("#"):
            continue
        if re.fullmatch(r"\[.+\]", raw):
            continue
        raw = raw.replace("**", "").replace("__", "").strip()
        raw = re.sub(r"^#{1,6}\s+", "", raw).strip()
        # Remove section-like prefixes such as "1) 감사/인사: ..."
        raw = re.sub(r"^\s*\d+\)\s*[^:]{0,30}:\s*", "", raw)
        raw = re.sub(r"^\s*[-*]\s+", "", raw)
        if raw:
            lines.append(raw)

    cleaned = " ".join(lines).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    # Drop unknown placeholders like [호텔 이름] etc, but keep [연락처].
    cleaned = re.sub(r"\[(?!연락처\])[^\]]+\]", "", cleaned).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    # If the model pasted the full review, try to drop it.
    review_norm = re.sub(r"\s+", " ", (review_text or "").strip())
    if review_norm and review_norm in cleaned:
        cleaned = cleaned.replace(review_norm, "").strip()
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    return cleaned

# ------------------------------- 2.2 생성(단일) ------------------------------
DRAFT_PROMPT = PromptTemplate(template="...", input_variables=["context", "review"])
DRAFT_PROMPT.template = """
당신은 호텔 리뷰에 응답하는 호텔 매니저입니다. 아래 [참고 가이드라인]을 근거로 [고객 리뷰]에 대해
공손하고 명확한 초안을 작성하세요.

규칙:
- [참고 가이드라인]의 원칙과 표현을 우선 적용합니다.
- 가이드라인에 없는 사실을 과장하거나 단정하지 마세요.
- 고객의 구체 경험 1~2개를 언급하고, 공감/사실/조치/후속 채널 구조를 따르세요.

[참고 가이드라인]
{context}

[고객 리뷰]
{review}

[응답 초안]
"""


def generate_draft(review_text: str) -> str:
    if not draft_agent_llm:
        raise RuntimeError("초안 에이전트를 사용할 수 없습니다.")
    relevant_guidelines = retrieve_guidelines(review_text)
    formatted_prompt = DRAFT_PROMPT.format(context=relevant_guidelines, review=review_text)
    response = draft_agent_llm.invoke(formatted_prompt)
    return response.content.strip()


# --------------------------- Guide (for non-experts) --------------------------
GUIDE_PROMPT = PromptTemplate(template="...", input_variables=["context", "review"])
GUIDE_PROMPT.template = """
당신은 호텔 공식 계정 담당자를 돕는 코치입니다.
독자는 '일반인'입니다. 어려운 용어/학술 용어는 절대 쓰지 마세요.
아래 [참고 가이드라인]을 참고해, [고객 리뷰]에 대한 '답변 작성 가이드'를 짧고 쉽게 작성하세요.

규칙:
- 최대 12줄, 짧은 문장 위주
- 확인되지 않은 사실을 단정하지 말고 "확인하겠습니다/점검하겠습니다"로 표현
- 외부 탓/변명/책임 전가 금지
- 환불/보상은 확정 전 약속하지 말고, 필요하면 "[연락처]로 도와드리겠다" 수준으로만 언급
- 고객이 쓴 거친 표현(예: '쓰레기')은 그대로 따라 쓰지 말 것

출력 형식(그대로):
[한 줄 요약]
...

[꼭 해야 할 말]
- ...
- ...
- ...

[피해야 할 말]
- ...
- ...

[바로 쓸 수 있는 문장(예시)]
- ...
- ...

[참고 가이드라인]
{context}

[고객 리뷰]
{review}

[답변 작성 가이드]
"""


def generate_guide(review_text: str, context: str = "", top_k: int = 3) -> str:
    if not draft_agent_llm:
        raise RuntimeError("초안 에이전트를 사용할 수 없습니다.")
    ctx = context
    if not ctx:
        debug = retrieve_guidelines_with_scores(review_text, top_k=top_k)
        ctx = debug.get("context", "")
    prompt = GUIDE_PROMPT.format(context=ctx, review=review_text)
    resp = draft_agent_llm.invoke(prompt)
    return (getattr(resp, "content", "") or "").strip()


# ----------------------- RAG rationale (for managers) ------------------------
RAG_EXPLANATION_PROMPT = PromptTemplate(
    template="...",
    input_variables=["evidence", "review", "guide", "draft"],
)
RAG_EXPLANATION_PROMPT.template = """
당신은 호텔 관리자에게 AI 답변 작성 판단을 설명하는 도우미입니다.
아래 검색 근거와 결과물을 비교하여, 관리자가 "왜 이런 판단을 했을까?"를 쉽게 이해하도록 짧게 설명하세요.

규칙:
- 내부 추론 과정을 장황하게 쓰지 말고, 확인 가능한 리뷰 표현과 검색 근거를 연결한 판단 요약만 제공합니다.
- 검색 근거에 없는 사실이나 실제 조치 완료 여부를 만들어내지 마세요.
- 벡터, 임베딩, TF-IDF 같은 기술 용어는 사용하지 마세요.
- 근거를 언급할 때는 반드시 `[근거 1]`처럼 번호를 표시하세요.
- 최대 15줄, 쉬운 한국어와 짧은 문장으로 작성하세요.

출력 형식:
[판단 요약]
...

[리뷰에서 중요하게 본 신호]
- ...

[이 가이드를 선택한 이유]
- ... [근거 1]

[초안에 반영한 방식]
- ...

[검색 근거]
{evidence}

[고객 리뷰]
{review}

[작성 가이드]
{guide}

[최종 초안]
{draft}

[관리자용 판단 설명]
"""


def generate_rag_explanation(
    review_text: str,
    evidence: str,
    guide: str,
    draft: str,
) -> str:
    if not draft_agent_llm:
        raise RuntimeError("초안 에이전트를 사용할 수 없습니다.")
    if not evidence.strip():
        return ""
    prompt = RAG_EXPLANATION_PROMPT.format(
        evidence=evidence,
        review=review_text,
        guide=guide,
        draft=draft,
    )
    resp = draft_agent_llm.invoke(prompt)
    return (getattr(resp, "content", "") or "").strip()


# ------------------------ Public reply (final draft) --------------------------
PUBLIC_REPLY_PROMPT = PromptTemplate(template="...", input_variables=["context", "review", "variant_hint"])
PUBLIC_REPLY_PROMPT.template = """
당신은 호텔 공식 계정 담당자입니다.
아래 [참고 가이드라인]을 바탕으로 [리뷰]에 대한 '공개 답변'을 작성하세요.

필수 규칙:
- 한국어, 존댓말, 공손하지만 담백하게
- 4~6문장, 한 문단(줄바꿈은 가능하지만 제목/번호/불릿 금지)
- 고객이 언급한 구체 문제 2~3개를 반영(예: 담배 냄새, 벌레, 직원 응대)
- 확인되지 않은 사실은 단정하지 말고 "확인/점검/개선하겠다"로 표현
- 외부 탓/변명/책임 전가 금지
- 환불/보상 약속 금지(정책 확인 전). 필요 시 "[연락처]"로 안내만
- 호텔 이름/직원 이름 등 모르는 고유명사는 쓰지 말 것. 대괄호 placeholder 금지(단, [연락처]는 예외)
- 고객이 쓴 거친 표현(예: '쓰레기')은 그대로 따라 쓰지 말 것
- 마크다운/제목/라벨([고객 리뷰] 등) 없이, 최종 답변 문장만 출력

권장 구성(순서):
1) 사과 + 고객이 겪은 문제를 구체적으로 언급(2~3개)
2) 바로 확인/점검하겠다는 약속(확인 전 단정 금지)
3) 재발 방지/서비스 개선 의지(과장 금지)
4) 추가 안내를 위해 [연락처]로 연락 요청(강요하지 말 것)
{variant_hint}

[참고 가이드라인]
{context}

[리뷰]
{review}

[공개 답변]
"""


def generate_public_reply(review_text: str, context: str = "", variant_hint: bool = False) -> str:
    if not draft_agent_llm:
        raise RuntimeError("초안 에이전트를 사용할 수 없습니다.")
    vh = "추가 지침: 이전 답변과 유사하지 않도록 어휘와 표현을 바꿔 주세요." if variant_hint else ""
    prompt = PUBLIC_REPLY_PROMPT.format(context=context, review=review_text, variant_hint=vh)
    resp = draft_agent_llm.invoke(prompt)
    raw = (getattr(resp, "content", "") or "").strip()
    cleaned = _sanitize_public_reply(raw, review_text)
    return cleaned or raw

# ------------------------------- 2.1 분석(XAI) -------------------------------
PLAN_PROMPT = PromptTemplate(template="...", input_variables=["context", "review"])
PLAN_PROMPT.template = """
당신은 호텔 리뷰 응답 설계자입니다. [고객 리뷰]를 분석하고 [참고 가이드라인]을 참고하여,
아래 형식을 간결하게 채우세요.

형식(간단히):
1) 리뷰 분석 요약: 핵심 이슈/감정/사실 2~3개
2) 가이드라인 근거: 적용할 원칙/액션 2~3개
3) 응답 구성: [공감/사과 → 책임/사실 → 조치/개선 → 후속 채널] 구조로 한 줄 요약

[참고 가이드라인]
{context}

[고객 리뷰]
{review}

[설명 가능한 계획]
"""


def generate_plan(review_text: str, top_k: int = 3) -> str:
    if not draft_agent_llm:
        raise RuntimeError("초안 에이전트를 사용할 수 없습니다.")
    debug = retrieve_guidelines_with_scores(review_text, top_k=top_k)
    formatted = PLAN_PROMPT.format(context=debug.get("context", ""), review=review_text)
    response = draft_agent_llm.invoke(formatted)
    return response.content.strip()


# --------------------- 2.2 확장: 구조 생성 → 초안 생성 ---------------------
STRUCTURE_PROMPT = PromptTemplate(template="...", input_variables=["context", "review"])
STRUCTURE_PROMPT.template = """
당신은 호텔 리뷰 응답 전략가입니다. 아래 [참고 가이드라인]과 [고객 리뷰]를 근거로,
'5문장 구조'에 맞춰 응답의 구조(문장별 의도와 핵심 내용)를 한국어로 간단히 작성하세요.

형식 예시:
1) 감사/인사: ...
2) 공감/사과: ...
3) 사실/설명: ...
4) 조치/개선: ...
5) 후속 채널: ...

[참고 가이드라인]
{context}

[고객 리뷰]
{review}

[응답 구조]
"""


def generate_structure(review_text: str, top_k: int = 3) -> str:
    if not draft_agent_llm:
        raise RuntimeError("초안 에이전트를 사용할 수 없습니다.")
    debug = retrieve_guidelines_with_scores(review_text, top_k=top_k)
    formatted = STRUCTURE_PROMPT.format(context=debug.get("context", ""), review=review_text)
    resp = draft_agent_llm.invoke(formatted)
    return (getattr(resp, 'content', '') or '').strip()


DRAFT_FROM_STRUCTURE_PROMPT = PromptTemplate(template="...", input_variables=["context", "structure", "review", "variant_hint"])
DRAFT_FROM_STRUCTURE_PROMPT.template = """
호텔 매니저로서 [응답 구조]를 충실히 따르되, [참고 가이드라인]의 원칙을 우선 적용하여
공개 맥락에 적합한 공손하고 명확한 한국어 초안을 작성하세요.

지침:
- 구조의 각 항목을 엮어서 완벽한 문단으로 작성
- 고객이 겪은 구체 경험을 1~2개 인용
- 방어적/책임 전가 금지, 복붙 느낌 없이 자연스럽게
- 아래 출력 규칙을 반드시 지키세요.

출력 규칙(중요):
- 최종 고객 공개용 '응답 초안'만 출력하세요.
- 구조/분석/근거/제목/머리말/불릿/코드블록/JSON 등은 출력하지 마세요.
{variant_hint}

[참고 가이드라인]
{context}

[응답 구조]
{structure}

[고객 리뷰]
{review}

[응답 초안]
"""


def generate_draft_from_structure(review_text: str, structure: str, context: str = "", variant_hint: bool = False) -> str:
    if not draft_agent_llm:
        raise RuntimeError("초안 에이전트를 사용할 수 없습니다.")
    vh = "- 이전 응답과 유사하지 않도록 표현과 어휘를 다양화하세요." if variant_hint else ""
    prompt = DRAFT_FROM_STRUCTURE_PROMPT.format(context=context, structure=structure, review=review_text, variant_hint=vh)
    resp = draft_agent_llm.invoke(prompt)
    return (getattr(resp, 'content', '') or '').strip()


# ------------------------------ 2.3 유사도 점검 ------------------------------
def _max_similarity_to_saved(csv_path: str, text: str) -> float:
    try:
        if not os.path.exists(csv_path):
            return 0.0
        df = pd.read_csv(csv_path)
        if 'saved_draft' not in df.columns:
            return 0.0
        corpus = [str(x) for x in df['saved_draft'].dropna() if str(x).strip()]
        if not corpus:
            return 0.0
        vec = TfidfVectorizer(analyzer='char', ngram_range=(3, 6))
        m = vec.fit_transform(corpus + [text])
        sims = cosine_similarity(m[-1], m[:-1]).flatten()
        return float(sims.max()) if sims.size else 0.0
    except Exception:
        return 0.0


def ensure_original_draft(draft_text: str, csv_path: str, threshold: float = 0.9, retry_fn: Callable[[], str] | None = None) -> Dict[str, Any]:
    """Check similarity vs. previously saved drafts; regenerate up to 2 times if needed.

    Returns: {draft, max_similarity, regenerated}
    """
    max_sim = _max_similarity_to_saved(csv_path, draft_text)
    if max_sim < threshold:
        return {"draft": draft_text, "max_similarity": max_sim, "regenerated": False}

    attempt = 0
    regenerated_text = draft_text
    regenerated = False
    while retry_fn and attempt < 2 and max_sim >= threshold:
        attempt += 1
        regenerated_text = retry_fn() or regenerated_text
        max_sim = _max_similarity_to_saved(csv_path, regenerated_text)

        regenerated = True

    return {"draft": regenerated_text, "max_similarity": max_sim, "regenerated": regenerated and (max_sim < threshold)}




