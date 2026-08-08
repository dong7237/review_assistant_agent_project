from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from scripts.review_store import locked_reviews, read_reviews, write_reviews


def test_concurrent_updates_are_not_lost(tmp_path):
    csv_path = str(tmp_path / "reviews.csv")

    def append_review(index: int) -> None:
        with locked_reviews():
            df = read_reviews(csv_path)
            row = pd.DataFrame([{
                "timestamp": str(index),
                "name": f"user-{index}",
                "rating": 5,
                "review": f"review-{index}",
                "saved_draft": "",
                "sentiment": "긍정",
                "urgency": "낮음",
            }])
            write_reviews(csv_path, pd.concat([df, row], ignore_index=True))

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(append_review, range(20)))

    saved = read_reviews(csv_path)
    assert len(saved) == 20
    assert set(saved["review"]) == {f"review-{i}" for i in range(20)}
    assert list(tmp_path.glob("*.tmp")) == []
