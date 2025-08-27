import os
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import sys

# --- 0. 기본 설정 ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
app = Flask(
    __name__,
    template_folder=os.path.join(project_root, 'admin'),
    static_folder=os.path.join(project_root, 'admin')
)

# --- 1. LLM 에이전트 초기화 ---

# 에이전트 1: 답변 초안 생성용
try:
    draft_agent_llm = ChatOpenAI(
        base_url="http://localhost:1234/v1", api_key="not-needed",
        model="midm-2.0-base-instruct", temperature=0.7
    )
except Exception as e:
    print(f"초안 생성 LLM 연결 오류: {e}")
    draft_agent_llm = None

# 에이전트 2: 감성 분석용 (더 빠르고 간단한 작업을 위해 분리)
try:
    sentiment_agent_llm = ChatOpenAI(
        base_url="http://localhost:1234/v1", api_key="not-needed",
        model="k-intelligence.midm-2.0-mini-instruct", temperature=0.0
    )
except Exception as e:
    print(f"감성 분석 LLM 연결 오류: {e}")
    sentiment_agent_llm = None

# --- RAG 로직 (초안 생성 에이전트용) ---
try:
    instruction_path = os.path.join(os.path.dirname(__file__), 'reaction_instruction.txt')
    loader = TextLoader(instruction_path, encoding='utf-8')
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = text_splitter.split_documents(documents)
    doc_texts = [d.page_content for d in docs]
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    tfidf_matrix = vectorizer.fit_transform(doc_texts)
except FileNotFoundError:
    docs, vectorizer = [], None

def retrieve_guidelines(text, top_k=2):
    if not vectorizer or not docs: return ""
    query_vector = vectorizer.transform([text])
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
    top_k_indices = np.argsort(similarities)[-top_k:][::-1]
    return "\n\n---\n\n".join([docs[i].page_content for i in top_k_indices])

DRAFT_PROMPT = PromptTemplate(
    template="... (이전과 동일한 초안 생성 프롬프트) ...",
    input_variables=["context", "review"]
)
# (실제 코드에서는 이전 프롬프트 내용을 여기에 포함시켜야 합니다)
DRAFT_PROMPT.template = """당신은 온라인 호텔 리뷰에 답변하는 숙련된 호텔 지배인입니다. 당신의 임무는 아래 [고객 리뷰]를 분석하고, [참고 가이드라인]을 철저히 준수하여 전문적이고 효과적인 답변 초안을 작성하는 것입니다.\n\n[참고 가이드라인]:\n{context}\n\n[고객 리뷰]:\n{review}\n\n[답변 초안]:"""


# --- 감성 분석 프롬프트 (감성 분석 에이전트용) ---
SENTIMENT_PROMPT = PromptTemplate(
    template="다음 리뷰를 '긍정', '부정', '중립' 중 하나로만 분류해. 다른 설명은 절대 추가하지 마.\n리뷰: {review_text}\n분류:",
    input_variables=["review_text"]
)

# --- 2. API 엔드포인트 정의 ---

@app.route('/run_sentiment_analysis', methods=['POST'])
def run_sentiment_analysis():
    if not sentiment_agent_llm:
        return jsonify({"error": "감성 분석 에이전트를 사용할 수 없습니다."}), 503
    try:
        csv_path = os.path.join(project_root, 'data', 'reviews.csv')
        df = pd.read_csv(csv_path)
        
        sentiments = []
        for index, row in df.iterrows():
            # 이미 분석된 리뷰는 건너뛰기 (선택적)
            # if 'sentiment' in df.columns and pd.notna(row.get('sentiment')):
            #     sentiments.append(row['sentiment'])
            #     continue
            
            prompt = SENTIMENT_PROMPT.format(review_text=row['review'])
            response = sentiment_agent_llm.invoke(prompt)
            # LLM 응답에서 '긍정', '부정', '중립'만 추출
            sentiment = response.content.strip().replace("'", "").replace('"', '')
            sentiments.append(sentiment)

        df['sentiment'] = sentiments
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        return jsonify({"success": True, "message": f"{len(df)}개 리뷰의 감성 분석을 완료했습니다."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/analysis_data')
def get_analysis_data():
    try:
        csv_path = os.path.join(project_root, 'data', 'reviews.csv')
        df = pd.read_csv(csv_path)
        
        recent_ratings = df['rating'].head(10).tolist()
        
        all_reviews = " ".join(df['review'].dropna())
        words = [word for word in all_reviews.split() if len(word) > 1 and not word.isnumeric()]
        top_keywords = Counter(words).most_common(5)
        issue_keywords = [{"keyword": kw, "count": count} for kw, count in top_keywords]
        
        sentiment_ratio = {"positive": 0, "negative": 0, "neutral": 0}
        if 'sentiment' in df.columns:
            total_reviews = len(df)
            counts = df['sentiment'].value_counts()
            sentiment_ratio["positive"] = round((counts.get('긍정', 0) / total_reviews) * 100, 1)
            sentiment_ratio["negative"] = round((counts.get('부정', 0) / total_reviews) * 100, 1)
            sentiment_ratio["neutral"] = round((counts.get('중립', 0) / total_reviews) * 100, 1)

        return jsonify({"recent_ratings": recent_ratings, "issue_keywords": issue_keywords, "sentiment_ratio": sentiment_ratio})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/get_reviews')
def get_reviews():
    try:
        csv_path = os.path.join(project_root, 'data', 'reviews.csv')
        df = pd.read_csv(csv_path)
        df['id'] = df.index
        for col in ['saved_draft', 'sentiment']:
            if col not in df.columns: df[col] = ''
        df = df.fillna('')
        return jsonify(df.to_dict(orient='records'))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/generate_draft', methods=['POST'])
def generate_draft():
    if not draft_agent_llm: return jsonify({"error": "초안 생성 에이전트를 사용할 수 없습니다."}), 503
    review_text = request.json.get('review_text')
    if not review_text: return jsonify({"error": "리뷰 텍스트가 없습니다."}), 400
    try:
        relevant_guidelines = retrieve_guidelines(review_text)
        formatted_prompt = DRAFT_PROMPT.format(context=relevant_guidelines, review=review_text)
        response = draft_agent_llm.invoke(formatted_prompt)
        return jsonify({"draft": response.content.strip()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/save_draft', methods=['POST'])
def save_draft():
    try:
        data = request.get_json()
        review_id, draft_text = data.get('review_id'), data.get('draft_text')
        csv_path = os.path.join(project_root, 'data', 'reviews.csv')
        df = pd.read_csv(csv_path)
        if 'saved_draft' not in df.columns: df['saved_draft'] = np.nan
        df.loc[review_id, 'saved_draft'] = draft_text
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- 프론트엔드 라우팅 ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/<path:filename>')
def serve_static_files(filename):
    return app.send_static_file(filename)

# --- 서버 실행 ---
if __name__ == '__main__':
    app.run(debug=True, port=5001)

'''
아직 미구현 된 것
1. 유저 페이지 테스트 안해봄
2. rag 내역 확인 기능
3. 시급한 순으로 정렬, 답변 할 필요 있는지 없는지 분류 기능
4. 이슈 키워드 추출 고도화
5. 프롬프트 개선
'''
