import os
import traceback
from collections import Counter
import re

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

try:
    from .sentiment_agent import sentiment_agent_llm, analyze_sentiments, classify_review
    from .draft_agent import (
        draft_agent_llm,
        retrieve_guidelines_with_scores,
        generate_guide,
        generate_public_reply,
        ensure_original_draft,
    )
except ImportError:
    from sentiment_agent import sentiment_agent_llm, analyze_sentiments, classify_review
    from draft_agent import (
        draft_agent_llm,
        retrieve_guidelines_with_scores,
        generate_guide,
        generate_public_reply,
        ensure_original_draft,
    )


project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

app = Flask(
    __name__,
    template_folder=os.path.join(project_root, 'admin'),
    static_folder=os.path.join(project_root, 'admin')
)


# --------------------------- Admin: Sentiment batch ---------------------------
@app.route('/run_sentiment_analysis', methods=['POST'])
def run_sentiment_analysis():
    if not sentiment_agent_llm:
        return jsonify({"error": "감성 분석 에이전트를 사용할 수 없습니다."}), 503
    try:
        csv_path = os.path.join(project_root, 'data', 'reviews.csv')
        count = analyze_sentiments(csv_path)
        return jsonify({"success": True, "message": f"{count}개 리뷰의 감성/긴급도 분석이 완료되었습니다."})
    except FileNotFoundError:
        return jsonify({"error": "data/reviews.csv 파일이 없습니다."}), 400
    except ValueError as ve:
        return jsonify({"error": f"모델 출력/파싱 형식 오류: {ve}"}), 422
    except ConnectionError as ce:
        return jsonify({"error": f"LLM 연결 오류: {ce}"}), 503
    except Exception as e:
        return jsonify({
            "error": f"예상치 못한 서버 오류: {type(e).__name__}: {e}",
            "traceback": traceback.format_exc()
        }), 500


# ------------------------------- Dashboard data ------------------------------
@app.route('/analysis_data')
def get_analysis_data():
    try:
        csv_path = os.path.join(project_root, 'data', 'reviews.csv')
        df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame()

        # Recent ratings histogram (simple count of last 10)
        recent_ratings = df['rating'].tail(10).tolist() if 'rating' in df.columns else []

        # Simple keyword extraction (Korean/English token filter + small stoplist)
        all_reviews = " ".join(df['review'].dropna()) if 'review' in df.columns else ""
        tokens = re.findall(r"[A-Za-z]{2,}|[가-힣]{2,}", all_reviews)
        stop = {
            "그리고", "그런데", "하지만", "또한", "정말", "너무", "진짜", "저희", "이번", "정도", "때문",
            "호텔", "객실", "조식", "위치", "서비스", "직원", "응대",
        }
        words = [t for t in tokens if t not in stop]
        top_keywords = Counter(words).most_common(6)
        issue_keywords = [{"keyword": kw, "count": cnt} for kw, cnt in top_keywords]

        # Sentiment distribution
        sentiment_ratio = {"positive": 0, "negative": 0, "neutral": 0}
        if 'sentiment' in df.columns and len(df) > 0:
            total = len(df)
            vc = df['sentiment'].value_counts()
            pos = vc.get('긍정', 0) + vc.get('positive', 0)
            neg = vc.get('부정', 0) + vc.get('negative', 0)
            neu = vc.get('중립', 0) + vc.get('neutral', 0)
            if total:
                sentiment_ratio = {
                    "positive": round((pos / total) * 100, 1),
                    "negative": round((neg / total) * 100, 1),
                    "neutral": round((neu / total) * 100, 1),
                }

        return jsonify({
            "recent_ratings": recent_ratings,
            "issue_keywords": issue_keywords,
            "sentiment_ratio": sentiment_ratio,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --------------------------------- Admin list --------------------------------
@app.route('/get_reviews')
def get_reviews():
    try:
        csv_path = os.path.join(project_root, 'data', 'reviews.csv')
        if not os.path.exists(csv_path):
            return jsonify([])
        df = pd.read_csv(csv_path)
        df['id'] = df.index
        for col in ['saved_draft', 'sentiment', 'urgency']:
            if col not in df.columns:
                df[col] = ''
        if 'timestamp' in df.columns:
            df = df.sort_values(by='timestamp', ascending=False, kind='stable')
        df = df.fillna('')
        return jsonify(df.to_dict(orient='records'))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ------------------------------- Draft pipeline ------------------------------
@app.route('/generate_draft', methods=['POST'])
def generate_draft():
    if not draft_agent_llm:
        return jsonify({"error": "초안 생성 에이전트를 사용할 수 없습니다."}), 503
    data = request.get_json() or {}
    review_text = (data.get('review_text') or '').strip()
    if not review_text:
        return jsonify({"error": "review_text가 필요합니다"}), 400
    try:
        debug = retrieve_guidelines_with_scores(review_text, top_k=3)
        context = debug.get('context', '')
        guide = generate_guide(review_text, context=context, top_k=3)

        # 초안 생성 (공개 답변)
        draft_raw = generate_public_reply(review_text, context=context, variant_hint=False)

        # 2.3 점검: 유사도 검사 후 필요 시 재생성
        csv_path = os.path.join(project_root, 'data', 'reviews.csv')
        checked = ensure_original_draft(
            draft_raw,
            csv_path,
            threshold=0.88,
            retry_fn=lambda: generate_public_reply(review_text, context=context, variant_hint=True),
        )

        return jsonify({
            "draft": checked.get('draft', draft_raw),
            "guide": guide,
            "similarity": checked.get('max_similarity', 0.0),
            "regenerated": checked.get('regenerated', False),
            "guideline_items": debug.get("items", []),
            "guideline_context": debug.get("context", ""),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/retrieval_debug', methods=['POST'])
def retrieval_debug():
    try:
        data = request.get_json() or {}
        review_text = (data.get('review_text') or '').strip()
        top_k = int(data.get('top_k', 3))
        if not review_text:
            return jsonify({"error": "review_text가 필요합니다"}), 400
        debug = retrieve_guidelines_with_scores(review_text, top_k=top_k)
        return jsonify({"success": True, **debug})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/save_draft', methods=['POST'])
def save_draft():
    try:
        data = request.get_json() or {}
        review_id, draft_text = data.get('review_id'), data.get('draft_text')
        if review_id is None:
            return jsonify({"error": "review_id가 필요합니다"}), 400
        csv_path = os.path.join(project_root, 'data', 'reviews.csv')
        if not os.path.exists(csv_path):
            return jsonify({"error": "data/reviews.csv 파일이 없습니다."}), 400
        df = pd.read_csv(csv_path)
        if 'saved_draft' not in df.columns:
            df['saved_draft'] = np.nan
        rid = int(review_id)
        if rid < 0 or rid >= len(df):
            return jsonify({"error": "review_id가 유효하지 않습니다"}), 400
        df.loc[rid, 'saved_draft'] = draft_text
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ----------------------------------- Admin UI --------------------------------
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/<path:filename>')
def serve_static_files(filename):
    return app.send_static_file(filename)


# ---------------------------------- User site --------------------------------
@app.route('/user')
def serve_user_index():
    return send_from_directory(os.path.join(project_root, 'user'), 'index.html')


@app.route('/user/<path:filename>')
def serve_user_static(filename):
    return send_from_directory(os.path.join(project_root, 'user'), filename)


@app.route('/submit_review', methods=['POST'])
def submit_review():
    try:
        data = request.get_json() or {}
        name = (data.get('name') or '').strip() or '익명'
        try:
            rating = int(data.get('rating'))
        except Exception:
            rating = 0
        review = (data.get('review') or '').strip()
        if not (1 <= rating <= 5) or not review:
            return jsonify({"error": "유효한 평점(1~5)과 리뷰 본문이 필요합니다"}), 400

        csv_path = os.path.join(project_root, 'data', 'reviews.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
        else:
            df = pd.DataFrame(columns=['timestamp', 'name', 'rating', 'review', 'saved_draft', 'sentiment', 'urgency'])

        # 1. 감성/시급도 라벨링 후 저장
        from datetime import datetime, timezone
        ts = datetime.now(timezone.utc).isoformat()
        labels = classify_review(review)
        new_row = {
            'timestamp': ts,
            'name': name,
            'rating': rating,
            'review': review,
            'saved_draft': '',
            'sentiment': labels.get('sentiment', ''),
            'urgency': labels.get('urgency', ''),
        }

        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        return jsonify({"success": True, "message": "리뷰가 등록되었습니다"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    debug = os.getenv("FLASK_DEBUG", "0").strip() in {"1", "true", "True", "yes", "Y"}
    host = os.getenv("FLASK_HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.getenv("PORT", "5001"))
    except Exception:
        port = 5001
    app.run(debug=debug, host=host, port=port)
