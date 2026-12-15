from .base import BaseReranker, register_reranker
import logging
import warnings
import numpy as np
@register_reranker("local")
class LocalReranker(BaseReranker):
    def __init__(self, config):
        super().__init__(config)
        self._encoder = None
        self._encoder_cache_key: tuple[str, str | None] | None = None

    def _get_encoder(self):
        local_cfg = self.config.reranker.local
        model_name = local_cfg.model
        configured_device = (
            local_cfg.get("device", None)
            if hasattr(local_cfg, "get")
            else getattr(local_cfg, "device", None)
        )
        cache_key = (model_name, configured_device)
        if getattr(self, "_encoder", None) is not None and getattr(self, "_encoder_cache_key", None) == cache_key:
            return self._encoder

        from sentence_transformers import SentenceTransformer

        if not self.config.executor.debug:
            from transformers.utils import logging as transformers_logging
            from huggingface_hub.utils import logging as hf_logging

            transformers_logging.set_verbosity_error()
            hf_logging.set_verbosity_error()
            logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
            logging.getLogger("sentence_transformers.SentenceTransformer").setLevel(logging.ERROR)
            logging.getLogger("transformers").setLevel(logging.ERROR)
            logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
            logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
            warnings.filterwarnings("ignore", category=FutureWarning)

        st_kwargs: dict[str, object] = {"trust_remote_code": True}
        if configured_device is not None:
            st_kwargs["device"] = configured_device
        encoder = SentenceTransformer(model_name, **st_kwargs)
        if getattr(getattr(encoder, "device", None), "type", None) == "cpu":
            import torch

            encoder = encoder.to(torch.float32)

        self._encoder = encoder
        self._encoder_cache_key = cache_key
        return encoder

    def get_similarity_score(self, s1: list[str], s2: list[str]) -> np.ndarray:
        encoder = self._get_encoder()
        if self.config.reranker.local.encode_kwargs:
            encode_kwargs = self.config.reranker.local.encode_kwargs
        else:
            encode_kwargs = {}
        s1_feature = encoder.encode(s1, **encode_kwargs, show_progress_bar=True)
        s2_feature = encoder.encode(s2, **encode_kwargs, show_progress_bar=True)
        sim = encoder.similarity(s1_feature, s2_feature)
        return sim.numpy()