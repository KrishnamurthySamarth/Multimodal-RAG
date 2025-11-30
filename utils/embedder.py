import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer
from PIL import Image
import torch


class Embedder:
    """
    Unified embedder for:
    - Text (BGE or any SBERT model)
    - Images (CLIP or SigLIP)

    Provides:
        embed_text(list[str])
        embed_image(list[PIL.Image])
    """

    def __init__(
        self,
        text_model_name: str,
        image_model_name: str,
        normalize: bool = True,
        device: str = None
    ):
        self.text_model_name = text_model_name
        self.image_model_name = image_model_name
        self.normalize = normalize
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._text_model = None
        self._image_model = None

    @property
    def text_model(self):
        if self._text_model is None:
            print(f"[Embedder] Loading text model: {self.text_model_name}")
            self._text_model = SentenceTransformer(self.text_model_name, device=self.device)
        return self._text_model

    @property
    def image_model(self):
        if self._image_model is None:
            print(f"[Embedder] Loading image model: {self.image_model_name}")
            self._image_model = SentenceTransformer(self.image_model_name, device=self.device)
        return self._image_model

    def embed_text(self, texts: List[str]) -> np.ndarray:
        """
        Input: list of strings
        Output: np.ndarray shape (N, dim)
        """
        emb = self.text_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        if self.normalize:
            emb = self._normalize(emb)

        return emb


    def embed_image(self, images: List[Image.Image]) -> np.ndarray:
        """
        Input: list of PIL Images
        Output: np.ndarray shape (N, dim)
        """
        emb = self.image_model.encode(
            images,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        if self.normalize:
            emb = self._normalize(emb)

        return emb
