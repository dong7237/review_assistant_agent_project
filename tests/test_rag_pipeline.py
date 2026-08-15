from scripts.rag_pipeline import HybridGuidelineRetriever


def test_retriever_does_not_return_zero_score_results(tmp_path):
    instruction = tmp_path / "guide.txt"
    instruction.write_text("객실 청결 문제가 있으면 먼저 사과하고 점검합니다.", encoding="utf-8")
    retriever = HybridGuidelineRetriever(str(instruction), enable_semantic=False)

    assert retriever.retrieve("zzzzzzzzzzzz", top_k=3) == []
    assert retriever.retrieve("객실 청결 문제", top_k=3)
