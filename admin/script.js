document.addEventListener('DOMContentLoaded', () => {
    loadDashboardData();
    loadReviewList();

    const analysisBtn = document.getElementById('run-analysis-btn');
    analysisBtn.addEventListener('click', runSentimentAnalysis);
});

function loadDashboardData() {
    fetch('/analysis_data')
        .then(response => response.json())
        .then(data => {
            if (data.error) throw new Error(data.error);
            populateDashboard(data);
        })
        .catch(error => console.error('분석 데이터 로딩 실패:', error));
}

function loadReviewList() {
    fetch('/get_reviews')
        .then(response => response.json())
        .then(reviews => {
            if (reviews.error) throw new Error(reviews.error);
            populateReviewList(reviews);
        })
        .catch(error => {
            console.error('리뷰 목록 로딩 실패:', error);
            document.getElementById('review-list-section').innerHTML = '<p>리뷰 목록 로딩에 실패했습니다.</p>';
        });
}

function runSentimentAnalysis() {
    const btn = document.getElementById('run-analysis-btn');
    const status = document.getElementById('analysis-status');

    btn.disabled = true;
    btn.textContent = '분석 중...';
    status.textContent = '모든 리뷰에 대한 감성 분석을 시작합니다. 잠시만 기다려주세요...';

    fetch('/run_sentiment_analysis', { method: 'POST' })
        .then(response => response.json())
        .then(data => {
            if (data.error) throw new Error(data.error);
            status.textContent = data.message;
            status.style.color = 'green';
            // 분석 완료 후 데이터 새로고침
            loadDashboardData();
            loadReviewList();
        })
        .catch(error => {
            status.textContent = `분석 실패: ${error.message}`;
            status.style.color = 'red';
        })
        .finally(() => {
            btn.disabled = false;
            btn.textContent = '리뷰 감성 분석 실행';
            setTimeout(() => { status.textContent = ''; }, 5000);
        });
}

function populateDashboard(data) {
    const ratingsContainer = document.getElementById('ratings-chart');
    ratingsContainer.innerHTML = '';
    const ratingCounts = (data.recent_ratings || []).reduce((acc, rating) => {
        acc[rating] = (acc[rating] || 0) + 1;
        return acc;
    }, {});
    for (let i = 5; i >= 1; i--) {
        const count = ratingCounts[i] || 0;
        ratingsContainer.innerHTML += `<div>★ ${i} <span style="font-weight:bold;">(${count}개)</span></div>`;
    }

    const keywordsList = document.getElementById('keywords-list');
    keywordsList.innerHTML = (data.issue_keywords || []).map(kw => `<li><span>${kw.keyword}</span> <strong>${kw.count}회</strong></li>`).join('');

    const sentiment = data.sentiment_ratio || { positive: 0, negative: 0, neutral: 0 };
    document.getElementById('sentiment-chart').innerHTML = `
        <p>긍정: <strong style="color: #28a745;">${sentiment.positive}%</strong></p>
        <p>부정: <strong style="color: #dc3545;">${sentiment.negative}%</strong></p>
        <p>중립: <strong style="color: #6c757d;">${sentiment.neutral}%</strong></p>`;
}

function populateReviewList(reviews) {
    const reviewListSection = document.getElementById('review-list-section');
    reviewListSection.innerHTML = '';

    if (!reviews || reviews.length === 0) {
        reviewListSection.innerHTML = '<p>표시할 리뷰가 없습니다.</p>';
        return;
    }

    reviews.forEach(review => {
        const sentimentClass = review.sentiment === '긍정' ? 'positive' : review.sentiment === '부정' ? 'negative' : 'neutral';
        const sentimentTag = review.sentiment ? `<span class="sentiment-tag ${sentimentClass}">${review.sentiment}</span>` : '';

        const reviewItem = document.createElement('div');
        reviewItem.className = 'review-item';
        reviewItem.innerHTML = `
            <div class="review-header">
                <div>
                    <strong>${review.name}</strong> (평점: ${'★'.repeat(review.rating)}${'☆'.repeat(5 - review.rating)})
                    ${sentimentTag}
                </div>
                <small>${new Date(review.timestamp).toLocaleString()}</small>
            </div>
            <p class="review-text">${review.review}</p>
            <div class="draft-section">
                <textarea id="draft-editor-${review.id}" rows="8" placeholder="AI 응답 초안이 여기에 표시됩니다...">${review.saved_draft || ''}</textarea>
                <div class="button-group">
                    <button class="generate-draft-btn" data-review-id="${review.id}">AI 초안 생성</button>
                    <button class="save-draft-btn" data-review-id="${review.id}">초안 저장</button>
                    <span id="status-${review.id}" class="save-status"></span>
                </div>
            </div>
        `;
        reviewListSection.appendChild(reviewItem);
    });

    reviewListSection.addEventListener('click', function(event) {
        const target = event.target;
        const reviewId = target.dataset.reviewId;
        if (!reviewId) return;

        if (target.classList.contains('generate-draft-btn')) {
            handleGenerateDraft(reviewId, reviews, target);
        } else if (target.classList.contains('save-draft-btn')) {
            handleSaveDraft(reviewId, target);
        }
    });
}

function handleGenerateDraft(reviewId, reviews, button) {
    const reviewText = reviews.find(r => r.id == reviewId).review;
    const draftEditor = document.getElementById(`draft-editor-${reviewId}`);
    draftEditor.value = 'AI가 응답 초안을 생성 중입니다...';
    button.disabled = true;
    button.textContent = '생성 중...';

    fetch('/generate_draft', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ review_text: reviewText })
    })
    .then(response => response.json())
    .then(data => {
        if (data.error) throw new Error(data.error);
        draftEditor.value = data.draft;
    })
    .catch(error => {
        draftEditor.value = `오류: 초안 생성에 실패했습니다. (${error.message})`;
    })
    .finally(() => {
        button.disabled = false;
        button.textContent = 'AI 초안 생성';
    });
}

function handleSaveDraft(reviewId, button) {
    const draftEditor = document.getElementById(`draft-editor-${reviewId}`);
    const draftText = draftEditor.value;
    const statusSpan = document.getElementById(`status-${reviewId}`);

    button.disabled = true;
    statusSpan.textContent = '저장 중...';

    fetch('/save_draft', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ review_id: parseInt(reviewId), draft_text: draftText })
    })
    .then(response => response.json())
    .then(data => {
        if (data.error) throw new Error(data.error);
        statusSpan.textContent = '저장 완료!';
        statusSpan.style.color = 'green';
    })
    .catch(error => {
        statusSpan.textContent = '저장 실패';
        statusSpan.style.color = 'red';
    })
    .finally(() => {
        button.disabled = false;
        setTimeout(() => { statusSpan.textContent = ''; }, 3000);
    });
}
