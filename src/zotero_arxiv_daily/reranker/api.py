from .base import BaseReranker, register_reranker
from openai import OpenAI
from tenacity import retry, wait_exponential, stop_after_attempt
import numpy as np
@register_reranker("api")
class ApiReranker(BaseReranker):

    @retry(wait=wait_exponential(multiplier=1, min=4, max=30), stop=stop_after_attempt(3), reraise=True)
    def _fetch_embeddings_batch(self, client, texts_batch: list[str]) -> list[list[float]]:
        response = client.embeddings.create(
            input=texts_batch,
            model=self.config.reranker.api.model
        )
        return [res.embedding for res in response.data]

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        client = OpenAI(
            api_key=self.config.reranker.api.key,
            base_url=self.config.reranker.api.base_url,
        )
        batch_size = self.config.reranker.api.get("batch_size") or 64
        all_embeddings: list[list[list[float]] | None] = []
        batch_sizes: list[int] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_sizes.append(len(batch))
            try:
                embeddings = self._fetch_embeddings_batch(client, batch)
                all_embeddings.append(embeddings)
            except Exception:
                self.has_failures = True
                all_embeddings.append(None)

        dimension = next(
            (len(b[0]) for b in all_embeddings if b is not None and len(b) > 0),
            None,
        )
        if dimension is None:
            return np.zeros((len(texts), 0), dtype=np.float32)

        final_embeddings: list[list[float]] = []
        for batch, size in zip(all_embeddings, batch_sizes):
            if batch is None:
                final_embeddings.extend(np.zeros((size, dimension), dtype=np.float32).tolist())
            else:
                final_embeddings.extend(batch)

        arr = np.asarray(final_embeddings, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return np.divide(arr, norms, out=np.zeros_like(arr), where=norms != 0)

    def get_similarity_score(self, s1: list[str], s2: list[str]) -> np.ndarray:
        if not s1 or not s2:
            return np.zeros((len(s1), len(s2)), dtype=np.float64)
        all_embs = self.encode_texts(s1 + s2)
        if all_embs.ndim != 2 or all_embs.shape[1] == 0:
            return np.zeros((len(s1), len(s2)), dtype=np.float64)
        s1_embs = all_embs[: len(s1)]
        s2_embs = all_embs[len(s1) :]
        return np.asarray(np.dot(s1_embs, s2_embs.T), dtype=np.float64)

    _default_get_similarity_score = get_similarity_score
