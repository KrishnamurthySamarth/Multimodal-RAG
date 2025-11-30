import faiss
import os
import json
import numpy as np
from typing import List, Dict, Any


class FaissStore:
    """
    FAISS store with:
    - Two indices: text + image
    - Metadata stored in Python dicts
    - Metadata persisted as JSON in /output
    """

    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        text_index_path: str,
        image_index_path: str,
        metadata_path: str = "output/vector_metadata.json",
    ):
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.text_index_path = text_index_path
        self.image_index_path = image_index_path
        self.metadata_path = metadata_path

        self.text_index = self._load_or_create_index(self.text_dim, self.text_index_path)
        self.image_index = self._load_or_create_index(self.image_dim, self.image_index_path)

        self.text_metadata: Dict[int, Dict[str, Any]] = {}
        self.image_metadata: Dict[int, Dict[str, Any]] = {}

        self._load_metadata()


    def _load_or_create_index(self, dim: int, path: str):
        if os.path.exists(path):
            print(f"[FAISS] Loading index: {path}")
            return faiss.read_index(path)
        else:
            print(f"[FAISS] Creating new index (dim={dim}) → {path}")
            return faiss.IndexFlatL2(dim)


    def _load_metadata(self):
        if not os.path.exists(self.metadata_path):
            return

        with open(self.metadata_path, "r") as f:
            data = json.load(f)
            self.text_metadata = {int(k): v for k, v in data.get("text", {}).items()}
            self.image_metadata = {int(k): v for k, v in data.get("image", {}).items()}

    def _save_metadata(self):
        os.makedirs(os.path.dirname(self.metadata_path), exist_ok=True)

        data = {
            "text": self.text_metadata,
            "image": self.image_metadata,
        }

        with open(self.metadata_path, "w") as f:
            json.dump(data, f, indent=2)


    def add_text_vectors(self, embeddings: np.ndarray, sources: List[str], chunks: List[str]):
        embeddings = embeddings.astype("float32")

        start_id = self.text_index.ntotal
        self.text_index.add(embeddings)

        for i, (src, chunk_id) in enumerate(zip(sources, chunks)):
            self.text_metadata[start_id + i] = {
                "type": "text",
                "source": src,
                "chunk_id": chunk_id,
            }

        self._save_index(self.text_index, self.text_index_path)
        self._save_metadata()

    def add_image_vectors(self, embeddings: np.ndarray, sources: List[str], extras: List[str] = None):
        embeddings = embeddings.astype("float32")
        extras = extras or [""] * len(sources)

        start_id = self.image_index.ntotal
        self.image_index.add(embeddings)

        for i, (src, extra) in enumerate(zip(sources, extras)):
            self.image_metadata[start_id + i] = {
                "type": "image",
                "source": src,
                "extra": extra,
            }

        self._save_index(self.image_index, self.image_index_path)
        self._save_metadata()


    def search_text(self, query: np.ndarray, k: int = 5):
        query = query.reshape(1, -1).astype("float32")

        distances, ids = self.text_index.search(query, k)
        results = []

        for dist, idx in zip(distances[0], ids[0]):
            if idx in self.text_metadata:
                results.append({
                    "distance": float(dist),
                    "id": int(idx),
                    "metadata": self.text_metadata[idx],
                })

        return results

    def search_image(self, query: np.ndarray, k: int = 5, min_similarity: float = 0.8):
        query = query.reshape(1, -1).astype("float32")

        distances, ids = self.image_index.search(query, k)
        results = []

        for dist, idx in zip(distances[0], ids[0]):
            if idx == -1:
                continue

            sim = 1.0 / (1.0 + dist)

            if sim < min_similarity:
                continue  

            if idx in self.image_metadata:
                results.append({
                    "distance": float(dist),
                    "similarity": float(sim),
                    "id": int(idx),
                    "metadata": self.image_metadata[idx]
                })

        return results


    def _save_index(self, index, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(index, path)
        print(f"[FAISS] Saved index → {path}")
