document.addEventListener('DOMContentLoaded', () => {
  const isAdminPage = !!(document.getElementById('ratings-chart') || document.getElementById('review-list-section') || document.getElementById('run-analysis-btn'));
  if (!isAdminPage) return;
  loadDashboardData();
  loadReviewList();
  const analysisBtn = document.getElementById('run-analysis-btn');
  if (analysisBtn) analysisBtn.addEventListener('click', runSentimentAnalysis);
});

function loadDashboardData() {
  fetch('/analysis_data')
    .then(r => r.json())
    .then(data => { if (data.error) throw new Error(data.error); populateDashboard(data); })
    .catch(err => console.error('분석 데이터 로딩 실패:', err));
}

function loadReviewList() {
  fetch('/get_reviews')
    .then(r => r.json())
    .then(reviews => { if (reviews.error) throw new Error(reviews.error); populateReviewList(reviews); })
    .catch(err => {
      console.error('리뷰 목록 로딩 실패:', err);
      const sec = document.getElementById('review-list-section');
      if (sec) sec.innerHTML = '<p>리뷰 목록 로딩에 실패했습니다.</p>';
    });
}

function runSentimentAnalysis() {
  const btn = document.getElementById('run-analysis-btn');
  const status = document.getElementById('analysis-status');
  btn.disabled = true; btn.textContent = '분석 중...'; status.textContent = '잠시만 기다려주세요...';
  fetch('/run_sentiment_analysis', { method: 'POST' })
    .then(r => r.json())
    .then(data => {
      if (data.error) throw new Error(data.error);
      status.textContent = data.message; status.classList.add('ok');
      loadDashboardData(); loadReviewList();
    })
    .catch(err => { status.textContent = `분석 실패: ${err.message}`; status.classList.add('err'); })
    .finally(() => { btn.disabled = false; btn.textContent = '감성 분석 실행'; setTimeout(()=>{ status.textContent=''; status.className='status'; }, 4000); });
}

function populateDashboard(data) {
  const ratingsContainer = document.getElementById('ratings-chart');
  if (!ratingsContainer) return;
  ratingsContainer.innerHTML = '';
  const ratingCounts = (data.recent_ratings || []).reduce((acc, rating) => { acc[rating] = (acc[rating]||0)+1; return acc; }, {});
  for (let i=5; i>=1; i--) {
    const count = ratingCounts[i] || 0;
    ratingsContainer.innerHTML += `<div class="rating-row"><span>${'★'.repeat(i)}${'☆'.repeat(5-i)}</span><b>${count}</b></div>`;
  }
  const keywordsList = document.getElementById('keywords-list');
  if (keywordsList) {
    keywordsList.innerHTML = (data.issue_keywords || []).map(kw => `<li><span>${kw.keyword}</span> <strong>${kw.count}</strong></li>`).join('');
  }
  const s = data.sentiment_ratio || {positive:0,negative:0,neutral:0};
  const sentimentChart = document.getElementById('sentiment-chart');
  if (sentimentChart) sentimentChart.innerHTML = `
    <div class="sentiment-row pos">긍정 <b>${s.positive}%</b></div>
    <div class="sentiment-row neg">부정 <b>${s.negative}%</b></div>
    <div class="sentiment-row neu">중립 <b>${s.neutral}%</b></div>`;
}

function populateReviewList(reviews) {
  const section = document.getElementById('review-list-section');
  if (!section) return;
  section.innerHTML='';
  if (!reviews || !reviews.length) { section.innerHTML = '<p>아직 리뷰가 없습니다.</p>'; return; }
  function urgencyWeight(u){
    const s = String(u||'').toLowerCase();
    if (/(높|high)/.test(s)) return 0;
    if (/(중|med)/.test(s)) return 1;
    if (/(낮|low)/.test(s)) return 2;
    return 3;
  }
  function ts(v){
    try{ return v ? new Date(v).getTime() : 0; }catch(e){ return 0; }
  }
  const sorted = [...reviews].sort((a,b)=>{
    const ua = urgencyWeight(a.urgency), ub = urgencyWeight(b.urgency);
    if (ua !== ub) return ua - ub; // 높음 우선
    // 같은 시급도면 오래된 순으로 정렬하여 먼저 처리
    return ts(a.timestamp) - ts(b.timestamp);
  });
  sorted.forEach(r => {
    const sentimentClass = (r.sentiment === '긍정') ? 'positive' : ((r.sentiment === '부정') ? 'negative' : 'neutral');
    const sentimentTag = r.sentiment ? `<span class="sentiment-tag ${sentimentClass}">${r.sentiment}</span>` : '';
    const urgencyTag = r.urgency ? `<span class="urgency-tag">${r.urgency}</span>` : '';
    const el = document.createElement('article');
    el.className = 'review-item';
    el.innerHTML = `
      <div class="review-header">
        <div class="who">
          <strong>${escapeHtml(r.name || '익명')}</strong>
          <span class="stars">${'★'.repeat(Number(r.rating)||0)}${'☆'.repeat(5-(Number(r.rating)||0))}</span>
          ${sentimentTag}${urgencyTag}
        </div>
        <small>${r.timestamp ? new Date(r.timestamp).toLocaleString() : ''}</small>
      </div>
      <p class="review-text">${escapeHtml(r.review || '')}</p>
      <div class="draft-section">
        <textarea id="draft-editor-${r.id}" rows="7" placeholder="AI 응답 초안을 생성해보세요">${r.saved_draft ? escapeHtml(r.saved_draft) : ''}</textarea>
        <div class="button-group">
          <button class="btn secondary generate-draft-btn" data-review-id="${r.id}">AI 초안 생성</button>
          <button class="btn save-draft-btn" data-review-id="${r.id}">초안 저장</button>
          <span id="status-${r.id}" class="save-status"></span>
        </div>
        <details class="guidelines-box" id="guidelines-${r.id}">
          <summary>가이드라인 근거/계획 보기</summary>
          <div class="xai-plan"></div>
          <div class="structure"></div>
          <div class="guidelines-items"></div>
        </details>
      </div>`;
    section.appendChild(el);
  });

  section.addEventListener('click', (ev)=>{
    const t = ev.target;
    const id = t?.dataset?.reviewId; if (!id) return;
    if (t.classList.contains('generate-draft-btn')) handleGenerateDraft(id, reviews, t);
    if (t.classList.contains('save-draft-btn')) handleSaveDraft(id, t);
  });
}

function handleGenerateDraft(reviewId, reviews, btn) {
  const reviewText = (reviews.find(x=> String(x.id)===String(reviewId))||{}).review || '';
  const editor = document.getElementById(`draft-editor-${reviewId}`);
  const box = document.getElementById(`guidelines-${reviewId}`);
  const itemsDiv = box?.querySelector('.guidelines-items');
  const planDiv = box?.querySelector('.xai-plan');
  const structureDiv = box?.querySelector('.structure');
  editor.value = 'AI가 응답 초안을 생성 중입니다...';
  btn.disabled = true; btn.textContent = '생성 중...';
  fetch('/generate_draft', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ review_text: reviewText }) })
    .then(r=>r.json())
    .then(data=>{
      if (data.error) throw new Error(data.error);
      editor.value = data.draft || '';
      if (planDiv) {
        const plan = data.plan || '';
        planDiv.innerHTML = plan ? `<div class="plan"><pre>${escapeHtml(plan)}</pre></div>` : '';
      }
      if (structureDiv) {
        const structure = data.structure || '';
        structureDiv.innerHTML = structure ? `<div class="structure"><pre>${escapeHtml(structure)}</pre></div>` : '';
      }
      if (itemsDiv) {
        const items = data.guideline_items || [];
        if (items.length) {
          itemsDiv.innerHTML = '<ol>' + items.map(it=> `<li><div class=\"score\">score: ${it.score}</div><pre>${escapeHtml(it.content||'')}</pre></li>`).join('') + '</ol>';
          box.open = true;
        } else {
          itemsDiv.innerHTML = '<p class="muted">선택된 가이드라인이 없습니다.</p>';
        }
      }
    })
    .catch(err=>{ editor.value = `오류: 초안 생성에 실패했습니다. (${err.message})`; })
    .finally(()=>{ btn.disabled=false; btn.textContent='AI 초안 생성'; });
}

function handleSaveDraft(reviewId, btn) {
  const editor = document.getElementById(`draft-editor-${reviewId}`);
  const status = document.getElementById(`status-${reviewId}`);
  btn.disabled = true; status.textContent = '저장 중..';
  fetch('/save_draft', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ review_id: parseInt(reviewId,10), draft_text: editor.value }) })
    .then(r=>r.json())
    .then(data=>{ if (data.error) throw new Error(data.error); status.textContent='저장 완료'; status.classList.add('ok'); })
    .catch(err=>{ status.textContent='저장 실패'; status.classList.add('err'); })
    .finally(()=>{ btn.disabled=false; setTimeout(()=>{ status.textContent=''; status.className='save-status'; }, 2500); });
}

function escapeHtml(s){ return String(s||'').replace(/[&<>\"]/g, c=> ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }

