from types import SimpleNamespace

import pytest

from scripts import sentiment_agent


class FakeLlm:
    def __init__(self, content: str) -> None:
        self.content = content

    def invoke(self, _prompt: str) -> SimpleNamespace:
        return SimpleNamespace(content=self.content)


def test_validated_labels_accepts_only_supported_values():
    assert sentiment_agent._validated_labels(
        {"sentiment": "부정", "urgency": "높음"}
    ) == {"sentiment": "부정", "urgency": "높음"}

    with pytest.raises(ValueError):
        sentiment_agent._validated_labels(
            {"sentiment": "<img onerror=alert(1)>", "urgency": "높음"}
        )


def test_classify_review_fails_open_for_invalid_model_labels(monkeypatch):
    monkeypatch.setattr(sentiment_agent, "sentiment_agent_llm", FakeLlm(
        '{"sentiment":"잘못된 값","urgency":"높음"}'
    ))
    monkeypatch.setattr(sentiment_agent, "retrieve_guidelines", lambda _text: "")

    assert sentiment_agent.classify_review("테스트 리뷰") == {
        "sentiment": "",
        "urgency": "",
    }
