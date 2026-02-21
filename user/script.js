document.addEventListener('DOMContentLoaded', () => {
  bindForm();
  loadPublicReviews();
});

function bindForm() {
  const form = document.getElementById('reviewForm');
  if (!form) return;
  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const name = document.getElementById('name').value;
    const rating = document.getElementById('rating').value;
    const review = document.getElementById('review').value;
    const btn = form.querySelector('button');
    const msg = document.getElementById('msg');
    btn.disabled = true;
    btn.textContent = '등록 중...';
    msg.textContent = '';
    try {
      const res = await fetch('/submit_review', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name, rating, review }) });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      msg.textContent = '등록 완료! 감사합니다.';
      form.reset();
      loadPublicReviews();
    } catch (err) {
      msg.textContent = '등록 실패: ' + err.message;
    } finally {
      btn.disabled = false;
      btn.textContent = '리뷰 등록';
      setTimeout(() => { msg.textContent = ''; }, 3000);
    }
  });
}

function loadPublicReviews() {
  fetch('/get_reviews')
    .then(r => r.json())
    .then(rows => { if (rows.error) throw new Error(rows.error); renderReviews(rows); })
    .catch(err => {
      document.getElementById('reviews').innerHTML = '<p class="error">리뷰를 불러오지 못했습니다.</p>';
      console.error(err);
    });
}

function renderReviews(rows) {
  const wrap = document.getElementById('reviews');
  wrap.innerHTML = '';
  rows.forEach(r => {
    const rating = Number(r.rating) || 0;
    const el = document.createElement('article');
    el.className = 'review';
    el.innerHTML = `
      <div class="head">
        <strong>${escapeHtml(r.name || '익명')}</strong>
        <span class="stars">${'★'.repeat(rating)}${'☆'.repeat(5 - rating)}</span>
        <small>${r.timestamp ? new Date(r.timestamp).toLocaleDateString() : ''}</small>
      </div>
      <p class="body">${escapeHtml(r.review || '')}</p>
      ${r.saved_draft ? `<div class="reply"><div class="content">${escapeHtml(r.saved_draft)}</div></div>` : ''}
    `;
    wrap.appendChild(el);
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
