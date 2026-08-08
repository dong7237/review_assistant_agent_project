import os
import re
from dataclasses import asdict, dataclass
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def _chunk_guideline_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    if not paragraphs:
        return []

    chunk_size = max(200, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size - 1))

    chunks: List[str] = []
    buf = ""
    for para in paragraphs:
        if not buf:
            buf = para
            continue

        candidate = f"{buf}\n\n{para}"
        if len(candidate) <= chunk_size:
            buf = candidate
            continue

        chunks.append(buf)
        if chunk_overlap:
            overlap = buf[-chunk_overlap:]
            buf = f"{overlap}\n\n{para}"
        else:
            buf = para

    if buf:
        chunks.append(buf)

    final: List[str] = []
    for c in chunks:
        c = c.strip()
        if not c:
            continue
        if len(c) <= chunk_size:
            final.append(c)
            continue

        start = 0
        while start < len(c):
            end = min(len(c), start + chunk_size)
            piece = c[start:end].strip()
            if piece:
                final.append(piece)
            if end >= len(c):
                break
            start = max(0, end - chunk_overlap)

    return final


@dataclass
class RetrievalResult:
    rank: int
    index: int
    content: str
    score: float
    lexical_score: float
    semantic_score: float

    def to_dict(self) -> dict:
        return asdict(self)


class HybridGuidelineRetriever:
    """Hybrid lexical + semantic retriever for Korean reaction instructions."""

    def __init__(
        self,
        instruction_path: str,
        chunk_size: int = 900,
        chunk_overlap: int = 120,
        lexical_weight: float = 0.35,
        embedding_model_name: str = "jhgan/ko-sroberta-multitask",
        enable_semantic: bool = False,
    ) -> None:
        self.instruction_path = instruction_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.lexical_weight = max(0.0, min(1.0, float(lexical_weight)))
        self.semantic_weight = 1.0 - self.lexical_weight
        self.embedding_model_name = embedding_model_name
        self.enable_semantic = enable_semantic

        self.documents: List[str] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.embedding_model = None
        self.embedding_matrix = None
        self.embedding_error: Optional[str] = None

        self._load_corpus()
        self._build_indices()

    # ------------------------------------------------------------------ #
    # Corpus + indices
    def _load_corpus(self) -> None:
        if not os.path.exists(self.instruction_path):
            self.documents = []
            return

        text = ""
        for enc in ("utf-8", "utf-8-sig"):
            try:
                with open(self.instruction_path, "r", encoding=enc) as f:
                    text = f.read()
                break
            except Exception:
                continue

        if not text.strip():
            self.documents = []
            return

        self.documents = _chunk_guideline_text(
            text=text,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    def _build_indices(self) -> None:
        if not self.documents:
            return

        # Lexical TF-IDF baseline (char-level n-gram to stay robust for Korean)
        try:
            self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
            self.tfidf_matrix = normalize(self.vectorizer.fit_transform(self.documents))
        except Exception as exc:
            self.vectorizer = None
            self.tfidf_matrix = None
            print(f"[RAG] TF-IDF 인덱스 생성 실패: {exc}")

        # Semantic embedding index (SentenceTransformer) - optional
        if self.enable_semantic:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self.embedding_model = SentenceTransformer(self.embedding_model_name)
                embeddings = self.embedding_model.encode(
                    self.documents,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                self.embedding_matrix = normalize(embeddings)
            except Exception as exc:
                self.embedding_model = None
                self.embedding_matrix = None
                self.embedding_error = str(exc)
                print(f"[RAG] 임베딩 로딩 실패, TF-IDF만 사용: {exc}")

    # ------------------------------------------------------------------ #
    # Retrieval
    def _lexical_scores(self, query: str) -> np.ndarray:
        if not self.vectorizer or self.tfidf_matrix is None:
            return np.zeros(len(self.documents))
        query_vec = self.vectorizer.transform([query])
        query_vec = normalize(query_vec)
        scores = query_vec @ self.tfidf_matrix.T
        return scores.toarray().flatten()

    def _semantic_scores(self, query: str) -> np.ndarray:
        if not self.embedding_model or self.embedding_matrix is None:
            return np.zeros(len(self.documents))
        query_emb = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        query_emb = normalize(query_emb)
        return (self.embedding_matrix @ query_emb.T).flatten()

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        query = (query or "").strip()
        if not query or not self.documents:
            return []
        k = max(1, int(top_k))
        lexical = self._lexical_scores(query)
        semantic = self._semantic_scores(query)
        combined = self.lexical_weight * lexical + self.semantic_weight * semantic

        ranked_indices = np.argsort(combined)[::-1]
        top_indices = [idx for idx in ranked_indices if combined[idx] > 0][:k]
        results: List[RetrievalResult] = []
        for rank, idx in enumerate(top_indices, start=1):
            results.append(
                RetrievalResult(
                    rank=rank,
                    index=int(idx),
                    content=self.documents[idx],
                    score=float(combined[idx]),
                    lexical_score=float(lexical[idx]),
                    semantic_score=float(semantic[idx]),
                )
            )
        return results


def _build_guideline_retriever() -> Optional[HybridGuidelineRetriever]:
    instruction_path = os.path.join(os.path.dirname(__file__), "reaction_instruction.txt")
    enable_semantic = os.getenv("RAG_ENABLE_SEMANTIC", "0").strip() in {"1", "true", "True", "yes", "Y"}
    embedding_model_name = os.getenv("RAG_EMBEDDING_MODEL", "jhgan/ko-sroberta-multitask").strip() or "jhgan/ko-sroberta-multitask"
    try:
        lexical_weight = float(os.getenv("RAG_LEXICAL_WEIGHT", "0.35"))
    except Exception:
        lexical_weight = 0.35

    try:
        return HybridGuidelineRetriever(
            instruction_path=instruction_path,
            lexical_weight=lexical_weight,
            embedding_model_name=embedding_model_name,
            enable_semantic=enable_semantic,
        )
    except Exception as exc:
        print(f"[RAG] 가이드라인 로드 실패: {exc}")
        return None


guideline_retriever = _build_guideline_retriever()
__all__ = ["RetrievalResult", "HybridGuidelineRetriever", "guideline_retriever"]
