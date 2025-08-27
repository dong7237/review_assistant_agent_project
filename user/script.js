document.getElementById('reviewForm').addEventListener('submit', async function(event) {
    event.preventDefault();

    const form = event.target;
    const name = form.name.value;
    const rating = form.rating.value;
    const review = form.review.value;
    const messageDiv = document.getElementById('message');
    const submitButton = form.querySelector('button');

    submitButton.disabled = true;
    submitButton.textContent = '제출 중...';

    try {
        const response = await fetch('http://localhost:5000/submit', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ name, rating, review }),
        });

        if (response.ok) {
            const result = await response.json();
            messageDiv.textContent = result.message;
            messageDiv.className = 'success';
            form.reset();
        } else {
            throw new Error('서버 응답이 올바르지 않습니다.');
        }
    } catch (error) {
        console.error('Error:', error);
        messageDiv.textContent = '리뷰 제출에 실패했습니다. 서버가 실행 중인지 확인하세요.';
        messageDiv.className = 'error';
    } finally {
        submitButton.disabled = false;
        submitButton.textContent = '리뷰 제출하기';
        
        setTimeout(() => {
            messageDiv.className = 'hidden';
        }, 5000);
    }
});
