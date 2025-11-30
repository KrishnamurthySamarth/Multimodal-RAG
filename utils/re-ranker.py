from typing import List, Dict, Any, Optional
from sentence_transformers import CrossEncoder


class ReRanker:
    """
    ReRanker with two modes:
    
    mode=1: Weighted Fusion (0.7 CE + 0.3 FAISS) for TEXT ONLY
    mode=2: FAISS-first → Cross-Encoder ONLY for text results
    
    Image results are passed  without re-rank.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        mode: int = 1,
        fusion_alpha: float = 0.7,
        fusion_beta: float = 0.3
    ):
        print(f"[ReRanker] Loading cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name)
        self.mode = mode
        self.alpha = fusion_alpha
        self.beta = fusion_beta

    def rerank(
        self,
        query: str,
        retrieved: List[Dict[str, Any]],
        top_k: Optional[int] = None,
        faiss_top_n: int = 50
    ):
        if self.mode == 1:
            return self._fusion_rerank(query, retrieved, top_k)
        elif self.mode == 2:
            return self._faiss_first_rerank(query, retrieved, top_k, faiss_top_n)
        else:
            raise ValueError("Invalid mode. Use 1 or 2.")


    def _fusion_rerank(self, query, retrieved, top_k):
        ce_pairs = []
        ce_indices = [] 

        for idx, item in enumerate(retrieved):
            meta = item["metadata"]

            if meta["type"] == "text":
                text_to_compare = meta.get("content") or meta.get("source")
                ce_pairs.append([query, text_to_compare])
                ce_indices.append(idx)
            else:
                item["ce_score"] = None

        if ce_pairs:
            ce_scores = self.model.predict(ce_pairs)
        else:
            ce_scores = []

        ce_counter = 0
        for idx, item in enumerate(retrieved):
            if item["metadata"]["type"] == "text":
                item["ce_score"] = float(ce_scores[ce_counter])
                ce_counter += 1

                faiss_sim = 1.0 / (1.0 + item["distance"])
                item["faiss_score"] = faiss_sim

                item["final_score"] = (
                    self.alpha * item["ce_score"] +
                    self.beta * item["faiss_score"]
                )
            else:
                item["faiss_score"] = 1.0 / (1.0 + item["distance"])
                item["final_score"] = item["faiss_score"]

        # Sort by final_score
        sorted_items = sorted(retrieved, key=lambda x: x["final_score"], reverse=True)

        return sorted_items[:top_k] if top_k else sorted_items

    def _faiss_first_rerank(self, query, retrieved, top_k, faiss_top_n):

        for item in retrieved:
            item["faiss_score"] = 1.0 / (1.0 + item["distance"])

        retrieved_sorted = sorted(retrieved, key=lambda x: x["faiss_score"], reverse=True)

        pool = retrieved_sorted[:faiss_top_n]

        ce_pairs = []
        ce_indices = []

        for idx, item in enumerate(pool):
            meta = item["metadata"]
            if meta["type"] == "text":
                text_to_compare = meta.get("content") or meta.get("source")
                ce_pairs.append([query, text_to_compare])
                ce_indices.append(idx)

        if ce_pairs:
            ce_scores = self.model.predict(ce_pairs)
        else:
            ce_scores = []

        ce_counter = 0
        for idx, item in enumerate(pool):
            if item["metadata"]["type"] == "text":
                item["ce_score"] = float(ce_scores[ce_counter])
                ce_counter += 1
            else:
                item["ce_score"] = None

        pool_sorted = sorted(
            pool,
            key=lambda x: (
                x["ce_score"] if x["ce_score"] is not None else -1,
                x["faiss_score"]
            ),
            reverse=True
        )

        return pool_sorted[:top_k] if top_k else pool_sorted
