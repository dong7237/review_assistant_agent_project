import os
from typing import List, Dict, Any, Callable

import numpy as np
import pandas as pd
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------- LLM 초기화 -----------------------------------
try:
    draft_agent_llm = ChatOpenAI(
        base_url="http://localhost:1234/v1",  # LM Studio OpenAI-compatible endpoint
        api_key="not-needed",
        model="midm-2.0-base-instruct",
        temperature=0.7,
    )
except Exception as e:
    print(f"초안 생성 LLM 연결 오류: {e}")
    draft_agent_llm = None


# --------------------------- 지침 로딩 및 인덱스 ----------------------------
try:
    instruction_path = os.path.join(os.path.dirname(__file__), 'reaction_instruction.txt')
    loader = TextLoader(instruction_path, encoding='utf-8')
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = text_splitter.split_documents(documents)
    doc_texts = [d.page_content for d in docs]
    # 한국어에 강인한 문자 n-그램 TF-IDF(간단한 RAG 대체)
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 5))
    tfidf_matrix = vectorizer.fit_transform(doc_texts)
except FileNotFoundError:
    docs, vectorizer, tfidf_matrix = [], None, None
except Exception as e:
    print(f"지침 인덱스 초기화 오류: {e}")
    docs, vectorizer, tfidf_matrix = [], None, None


def _retrieve_with_scores(text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    if not vectorizer or not docs or tfidf_matrix is None:
        return []
    query_vector = vectorizer.transform([text])
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
    top_k = max(1, int(top_k))
    top_k_indices = np.argsort(similarities)[-top_k:][::-1]
    results: List[Dict[str, Any]] = []
    for rank, idx in enumerate(top_k_indices):
        results.append({
            "rank": rank + 1,
            "index": int(idx),
            "score": round(float(similarities[idx]), 6),
            "content": docs[idx].page_content,
        })
    return results


def retrieve_guidelines(text: str, top_k: int = 2) -> str:
    items = _retrieve_with_scores(text, top_k=top_k)
    if not items:
        return ""
    return "\n\n---\n\n".join([r["content"] for r in items])


def retrieve_guidelines_with_scores(text: str, top_k: int = 3) -> Dict[str, Any]:
    items = _retrieve_with_scores(text, top_k=top_k)
    context = "\n\n---\n\n".join([r["content"] for r in items]) if items else ""
    return {"items": items, "context": context}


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
- 구조의 각 항목을 1~2문장으로 간결히 작성
- 고객이 겪은 구체 경험을 1~2개 인용
- 방어적/책임 전가 금지, 복붙 느낌 없이 자연스럽게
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
    while retry_fn and attempt < 2 and max_sim >= threshold:
        attempt += 1
        regenerated_text = retry_fn() or regenerated_text
        max_sim = _max_similarity_to_saved(csv_path, regenerated_text)

    return {"draft": regenerated_text, "max_similarity": max_sim, "regenerated": max_sim < threshold}

