from typing import List

from openai import OpenAI

from app.config import settings

# Instruction prefix for qwen3-embedding and other instruction-tuned models.
# Applied only to query embeddings, not document embeddings, because
# asymmetric instruction-following improves retrieval precision significantly.
_QUERY_INSTRUCTION = (
    "Instruct: Given a user question, retrieve the most relevant document passages "
    "that directly answer or address the question.\nQuery: "
)


class OpenAIEmbedder:
    """Explicit embedding adapter keeps vector storage independent from framework magic."""

    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url or None)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(model=settings.embedding_model, input=texts)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> List[float]:
        """Embed a retrieval query with a task instruction for better recall."""
        instructed = f"{_QUERY_INSTRUCTION}{text}"
        try:
            response = self.client.embeddings.create(model=settings.embedding_model, input=instructed)
            return response.data[0].embedding
        except Exception:
            # If the API rejects the long input, fall back to plain query
            response = self.client.embeddings.create(model=settings.embedding_model, input=text)
            return response.data[0].embedding
