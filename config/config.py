from dataclasses import dataclass
import os

@dataclass
class Configs:
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TEXT_EMBEDDER: str = "BAAI/bge-base-en-v1.5"
    IMAGE_EMBEDDER: str = "clip-ViT-B-32"
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    IMAGE_INDEX: str = "output/image_index"
    TEXT_INDEX: str = "output/text_index"
    TEXT_EMBED_DIM: int = 768
    IMAGE_EMBED_DIM: int = 512  
    BATCH_SIZE_EMBEDDINGS: int = 32
    GEMINI_MODEL: str = "gemini-2.5-flash-lite"
    CROSS_ENCODER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
