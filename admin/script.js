document.addEventListener('DOMContentLoaded', () => {
  const isAdminPage = !!(document.getElementById('ratings-chart') || document.getElementById('review-list-section') || document.getElementById('run-analysis-btn'));
  if (!isAdminPage) return;
  loadDashboardData();
  loadReviewList();
  const analysisBtn = document.getElementById('run-analysis-btn');
  if (analysisBtn) analysisBtn.addEventListener('click', runSentimentAnalysis);

  const section = document.getElementById('review-list-section');
  if (section && !section.dataset.boundClick) {
    section.dataset.boundClick = '1';
    section.addEventListener('click', (ev) => {
      const target = ev.target;
      const id = target?.dataset?.reviewId;
      if (!id) return;
      if (target.classList.contains('generate-draft-btn')) handleGenerateDraft(id, target);
      if (target.classList.contains('save-draft-btn')) handleSaveDraft(id, target);
    });
  }
});

let latestReviews = [];

function loadDashboardData() {
  fetch('/analysis_data')
    .then(r => r.json())
    .then(data => { if (data.error) throw new Error(data.error); populateDashboard(data); })
    .catch(err => console.error('분석 데이터를 불러오지 못했습니다:', err));
}

function loadReviewList() {
  fetch('/get_reviews')
    .then(r => r.json())
    .then(reviews => { if (reviews.error) throw new Error(reviews.error); populateReviewList(reviews); })
    .catch(err => {
      console.error('리뷰 목록을 불러오지 못했습니다:', err);
      const sec = document.getElementById('review-list-section');
      if (sec) sec.innerHTML = '<p>리뷰 목록 로딩에 실패했습니다.</p>';
    });
}

function runSentimentAnalysis() {
  const btn = document.getElementById('run-analysis-btn');
  const status = document.getElementById('analysis-status');
  if (!btn || !status) return;
  btn.disabled = true;
  btn.textContent = '분석 중...';
  status.textContent = '잠시만 기다려 주세요.';
  fetch('/run_sentiment_analysis', { method: 'POST' })
    .then(r => r.json())
    .then(data => {
      if (data.error) throw new Error(data.error);
      status.textContent = data.message;
      status.classList.add('ok');
      loadDashboardData();
      loadReviewList();
    })
    .catch(err => {
      status.textContent = `분석 실패: ${err.message}`;
      status.classList.add('err');
    })
    .finally(() => {
      btn.disabled = false;
      btn.textContent = '전체 리뷰 재분석';
      setTimeout(() => { status.textContent=''; status.className='status'; }, 4000);
    });
}

function populateDashboard(data) {
  const ratingsContainer = document.getElementById('ratings-chart');
  if (ratingsContainer) {
    ratingsContainer.innerHTML = '';
    const counts = (data.recent_ratings || []).reduce((acc, rating) => {
      acc[rating] = (acc[rating] || 0) + 1;
      return acc;
    }, {});
    for (let i = 5; i >= 1; i--) {
      const count = counts[i] || 0;
      ratingsContainer.innerHTML += `<div class="rating-row"><span class="stars">${'★'.repeat(i)}${'☆'.repeat(5-i)}</span><b>${count}</b></div>`;
    }
  }

  const keywordsList = document.getElementById('keywords-list');
  if (keywordsList) {
    keywordsList.innerHTML = (data.issue_keywords || [])
      .map(kw => `<li><span>${kw.keyword}</span><strong>${kw.count}</strong></li>`)
      .join('');
  }

  const s = data.sentiment_ratio || { positive: 0, negative: 0, neutral: 0 };
  const sentimentChart = document.getElementById('sentiment-chart');
  if (sentimentChart) {
    sentimentChart.innerHTML = `
      <div class="sentiment-row pos">긍정 <b>${s.positive}%</b></div>
      <div class="sentiment-row neg">부정 <b>${s.negative}%</b></div>
      <div class="sentiment-row neu">중립 <b>${s.neutral}%</b></div>`;
  }
}

function populateReviewList(reviews) {
  const section = document.getElementById('review-list-section');
  if (!section) return;
  section.innerHTML = '';
  if (!reviews || !reviews.length) {
    section.innerHTML = '<p>아직 저장된 리뷰가 없습니다.</p>';
    return;
  }
  latestReviews = reviews;

  const urgencyWeight = (u) => {
    const s = String(u || '').toLowerCase();
    if (/(high|높)/.test(s)) return 0;
    if (/(med|중)/.test(s)) return 1;
    if (/(low|낮)/.test(s)) return 2;
    return 3;
  };
  const ts = (value) => {
    try { return value ? new Date(value).getTime() : 0; }
    catch { return 0; }
  };

  const sorted = [...reviews].sort((a, b) => {
    const ua = urgencyWeight(a.urgency);
    const ub = urgencyWeight(b.urgency);
    if (ua !== ub) return ua - ub;
    return ts(b.timestamp) - ts(a.timestamp);
  });

  sorted.forEach(r => {
    const sentiment = (r.sentiment || '').trim();
    const sentimentClass = sentiment === '긍정' ? 'positive' : (sentiment === '부정' ? 'negative' : 'neutral');
    const sentimentTag = sentiment ? `<span class="sentiment-tag ${sentimentClass}">${escapeHtml(sentiment)}</span>` : '';
    const urgencyTag = r.urgency ? `<span class="urgency-tag">${escapeHtml(r.urgency)}</span>` : '';
    const rating = Number(r.rating) || 0;

    const el = document.createElement('article');
    el.className = 'review-item';
    el.innerHTML = `
      <div class="review-header">
        <div class="who">
          <strong>${escapeHtml(r.name || '익명')}</strong>
          <span class="stars">${'★'.repeat(rating)}${'☆'.repeat(5 - rating)}</span>
          ${sentimentTag}${urgencyTag}
        </div>
        <small>${r.timestamp ? new Date(r.timestamp).toLocaleString() : ''}</small>
      </div>
      <p class="review-text">${escapeHtml(r.review || '')}</p>
      <div class="draft-section">
        <div class="draft-grid">
          <div class="draft-col">
            <span class="field-label">답변 초안 (편집/저장)</span>
            <textarea id="draft-editor-${r.id}" rows="7" placeholder="AI 초안을 생성하거나 직접 작성하세요.">${r.saved_draft ? escapeHtml(r.saved_draft) : ''}</textarea>
            <div class="button-group">
              <button class="btn secondary generate-draft-btn" data-review-id="${r.id}">AI 초안 생성</button>
              <button class="btn save-draft-btn" data-review-id="${r.id}">초안 저장</button>
              <span id="status-${r.id}" class="save-status"></span>
            </div>
          </div>
          <div class="guide-col">
            <span class="field-label">답변 작성 가이드 (AI)</span>
            <div id="guide-editor-${r.id}" class="guide-render" role="region" aria-label="답변 작성 가이드">
              <p class="guide-placeholder">“AI 초안 생성”을 누르면 왜/어떻게 답해야 하는지 가이드가 보기 좋게 표시됩니다.</p>
            </div>
          </div>
        </div>
        <details id="rag-details-${r.id}" class="guidelines-box xai-details">
          <summary>
            <span>왜 이런 판단을 했을까?</span>
            <span id="rag-count-${r.id}" class="rag-count">AI 초안 생성 후 확인</span>
          </summary>
          <div id="rag-explanation-${r.id}" class="xai-explanation" aria-live="polite">
            <p class="guide-placeholder">AI 초안을 생성하면 리뷰에서 중요하게 본 내용과 가이드 적용 이유를 설명합니다.</p>
          </div>
        </details>
      </div>`;
    section.appendChild(el);
  });
}

function handleGenerateDraft(reviewId, btn) {
  const reviewText = (latestReviews.find(x => String(x.id) === String(reviewId)) || {}).review || '';
  const editor = document.getElementById(`draft-editor-${reviewId}`);
  const guideEditor = document.getElementById(`guide-editor-${reviewId}`);
  const ragExplanation = document.getElementById(`rag-explanation-${reviewId}`);
  const ragCount = document.getElementById(`rag-count-${reviewId}`);
  if (guideEditor) guideEditor.innerHTML = '<p class="guide-placeholder">AI가 작성 가이드를 생성하는 중입니다...</p>';
  if (ragExplanation) ragExplanation.innerHTML = '<p class="guide-placeholder">AI가 판단 이유를 정리하는 중입니다...</p>';
  if (ragCount) ragCount.textContent = '판단 중';
  btn.disabled = true;
  btn.textContent = '생성 중...';
  fetch('/generate_draft', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ review_text: reviewText }) })
    .then(r => r.json())
    .then(data => {
      if (data.error) throw new Error(data.error);
      editor.value = data.draft || '';
      if (guideEditor) {
        const guideText = String(data?.guide || '').trim();
        guideEditor.innerHTML = guideText ? markdownToSafeHtml(guideText) : markdownToSafeHtml(formatGuideText(data));
      }
      renderRagExplanation(reviewId, data?.rag_explanation, data?.guideline_count);
    })
    .catch(err => {
      if (guideEditor) guideEditor.innerHTML = `<p class="guide-error">오류: 가이드/초안 생성에 실패했습니다. (${escapeHtml(err.message)})</p>`;
      if (ragExplanation) ragExplanation.innerHTML = '<p class="guide-error">판단 설명을 불러오지 못했습니다.</p>';
      if (ragCount) ragCount.textContent = '불러오기 실패';
    })
    .finally(() => {
      btn.disabled = false;
      btn.textContent = 'AI 초안 생성';
    });
}

function renderRagExplanation(reviewId, explanation, rawCount) {
  const explanationContainer = document.getElementById(`rag-explanation-${reviewId}`);
  const count = document.getElementById(`rag-count-${reviewId}`);
  if (!explanationContainer || !count) return;

  const evidenceCount = Number.isInteger(Number(rawCount)) ? Math.max(0, Number(rawCount)) : 0;
  const explanationText = String(explanation || '').trim();
  count.textContent = evidenceCount ? `${evidenceCount}개 근거 반영` : '관련 근거 없음';
  explanationContainer.innerHTML = explanationText
    ? `<p class="xai-note">검색 근거와 생성 결과를 비교해 AI가 요약한 설명입니다. 관리자가 최종 내용을 검토해 주세요.</p>${markdownToSafeHtml(explanationText)}`
    : '<p class="guide-placeholder">판단 설명을 생성하지 못했습니다.</p>';
}

function formatGuideText(data) {
  // Fallback for older servers that don't return `guide`.
  const lines = [];
  lines.push('한 줄 요약: 답변 가이드가 아직 준비되지 않았습니다.');
  lines.push('');
  lines.push('꼭 해야 할 말');
  lines.push('- 고객 불편에 먼저 사과하기');
  lines.push('- 확인되지 않은 내용은 단정하지 않고 “확인/점검하겠다”로 말하기');
  lines.push('- [연락처]로 상황을 듣고 안내하겠다고 말하기');
  lines.push('');
  return lines.join('\n');
}

function markdownToSafeHtml(markdown) {
  const src = String(markdown || '').replace(/\r\n/g, '\n');
  const lines = src.split('\n');
  const out = [];
  let inCode = false;
  let codeBuf = [];
  let listType = null; // 'ul' | 'ol'

  const closeList = () => {
    if (!listType) return;
    out.push(listType === 'ol' ? '</ol>' : '</ul>');
    listType = null;
  };

  const inline = (text) => {
    const parts = String(text).split('`');
    const rebuilt = parts.map((p, idx) => {
      const escaped = escapeHtml(p);
      if (idx % 2 === 1) return `<code>${escaped}</code>`;
      return escaped.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    });
    return rebuilt.join('');
  };

  for (const rawLine of lines) {
    const line = String(rawLine ?? '');

    if (line.trim().startsWith('```')) {
      if (!inCode) {
        closeList();
        inCode = true;
        codeBuf = [];
      } else {
        inCode = false;
        const code = escapeHtml(codeBuf.join('\n'));
        out.push(`<pre><code>${code}</code></pre>`);
        codeBuf = [];
      }
      continue;
    }

    if (inCode) {
      codeBuf.push(line);
      continue;
    }

    const trimmed = line.trim();
    if (!trimmed) {
      closeList();
      out.push('<div class="md-spacer"></div>');
      continue;
    }

    const bracketHeading = /^\[(.+?)\]\s*$/.exec(trimmed);
    if (bracketHeading) {
      closeList();
      out.push(`<h4>${inline(bracketHeading[1].trim())}</h4>`);
      continue;
    }

    const heading = /^(#{1,6})\s+(.+)$/.exec(trimmed);
    if (heading) {
      closeList();
      const level = Math.min(6, Math.max(3, heading[1].length + 2)); // render as h3~h6
      out.push(`<h${level}>${inline(heading[2].trim())}</h${level}>`);
      continue;
    }

    const ol = /^(\d+)[\.\)]\s+(.+)$/.exec(trimmed);
    if (ol) {
      if (listType !== 'ol') {
        closeList();
        out.push('<ol>');
        listType = 'ol';
      }
      out.push(`<li>${inline(ol[2])}</li>`);
      continue;
    }

    const ul = /^[-*]\s+(.+)$/.exec(trimmed);
    if (ul) {
      if (listType !== 'ul') {
        closeList();
        out.push('<ul>');
        listType = 'ul';
      }
      out.push(`<li>${inline(ul[1])}</li>`);
      continue;
    }

    closeList();
    out.push(`<p>${inline(line)}</p>`);
  }

  closeList();
  if (inCode && codeBuf.length) {
    out.push(`<pre><code>${escapeHtml(codeBuf.join('\n'))}</code></pre>`);
  }

  return out.join('\n');
}

function handleSaveDraft(reviewId, btn) {
  const editor = document.getElementById(`draft-editor-${reviewId}`);
  const status = document.getElementById(`status-${reviewId}`);
  btn.disabled = true;
  status.textContent = '저장 중...';
  fetch('/save_draft', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ review_id: parseInt(reviewId, 10), draft_text: editor.value }) })
    .then(r => r.json())
    .then(data => {
      if (data.error) throw new Error(data.error);
      status.textContent = '저장 완료';
      status.classList.add('ok');
    })
    .catch(err => {
      status.textContent = '저장 실패';
      status.classList.add('err');
    })
    .finally(() => {
      btn.disabled = false;
      setTimeout(() => { status.textContent=''; status.className='save-status'; }, 2500);
    });
}

function escapeHtml(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  }[c]));
}
