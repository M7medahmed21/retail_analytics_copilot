"""Document retrieval system using TF-IDF."""

from pathlib import Path
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re


class DocumentChunk:
    """Represents a chunk of document text."""

    def __init__(self, content: str, source: str, chunk_id: str):
        self.content = content
        self.source = source
        self.chunk_id = chunk_id

    def __repr__(self):
        return f"DocumentChunk(id={self.chunk_id}, source={self.source})"


class DocumentRetriever:
    """TF-IDF based document retriever."""

    def __init__(self, docs_dir: str = "docs"):
        self.docs_dir = Path(docs_dir)
        self.chunks: List[DocumentChunk] = []
        self.vectorizer = TfidfVectorizer(
            max_features=1000, stop_words="english", ngram_range=(1, 2)
        )
        self.chunk_vectors = None
        self._load_documents()

    def _load_documents(self):
        """Load and chunk all markdown documents."""
        for doc_path in self.docs_dir.glob("*.md"):
            self._chunk_document(doc_path)

        if self.chunks:
            # Fit vectorizer on all chunks
            chunk_texts = [chunk.content for chunk in self.chunks]
            self.chunk_vectors = self.vectorizer.fit_transform(chunk_texts)

    def _chunk_document(self, doc_path: Path):
        """Split document into chunks (paragraphs or sections)."""
        with open(doc_path, "r", encoding="utf-8") as f:
            content = f.read()

        source = doc_path.stem  # filename without extension

        # Split by double newlines (paragraphs) or headers
        sections = re.split(r"\n\n+|\n(?=##?\s)", content)

        chunk_idx = 0
        for section in sections:
            section = section.strip()
            if len(section) > 20:  # Skip very short chunks
                chunk_id = f"{source}::chunk{chunk_idx}"
                self.chunks.append(
                    DocumentChunk(content=section, source=source, chunk_id=chunk_id)
                )
                chunk_idx += 1

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve top-k most relevant document chunks.

        Returns:
            List of dicts with keys: chunk_id, content, source, score
        """
        if not self.chunks:
            return []

        # Vectorize query
        query_vector = self.vectorizer.transform([query])

        # Compute similarities
        similarities = cosine_similarity(query_vector, self.chunk_vectors)[0]

        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            score = float(similarities[idx])

            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "content": chunk.content,
                    "source": chunk.source,
                    "score": score,
                }
            )

        return results

    def get_all_chunks(self) -> List[DocumentChunk]:
        """Get all document chunks."""
        return self.chunks
