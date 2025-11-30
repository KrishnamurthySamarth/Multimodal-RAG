from __future__ import annotations
import logging
import re
from typing import List, Tuple

logger = logging.getLogger(__name__)


class TextChunker:
    """Chunks text into overlapping segments for entity extraction."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        """
        Initialize text chunker.

        Args:
            chunk_size: Target size of each chunk in characters
            overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> List[Tuple[str, int, int]]:
        """
        Split text into overlapping chunks with sentence boundary alignment.

        Args:
            text: Input text to chunk

        Returns:
            List of tuples (chunk_text, start_position, end_position)
        """
        if not text or len(text) == 0:
            return []

        chunks = []
        position = 0
        text_length = len(text)

        while position < text_length:
            chunk_end = min(position + self.chunk_size, text_length)

            if chunk_end < text_length:
                search_start = max(position, chunk_end - 100)
                search_text = text[search_start:chunk_end]

                sentence_boundaries = [
                    m.end() for m in re.finditer(r'[.!?]\s+', search_text)
                ]

                if sentence_boundaries:
                    chunk_end = search_start + sentence_boundaries[-1]

            chunk_text = text[position:chunk_end].strip()

            if chunk_text: 
                chunks.append((chunk_text, position, chunk_end))

            position = chunk_end - self.overlap

            if position <= chunks[-1][1] if chunks else 0:
                position = chunk_end

        logger.info(f"Created {len(chunks)} chunks from text of length {text_length}")
        return chunks

    def get_chunk_with_context(
        self,
        text: str,
        chunk_index: int,
        chunks: List[Tuple[str, int, int]]
    ) -> str:
        """
        Get a chunk with additional context from neighboring chunks.

        Args:
            text: Full text
            chunk_index: Index of the chunk
            chunks: List of all chunks

        Returns:
            Chunk text with context
        """
        if chunk_index < 0 or chunk_index >= len(chunks):
            return ""

        chunk_text, start, end = chunks[chunk_index]
        
        if chunk_index > 0:
            prev_chunk = chunks[chunk_index - 1]
            context_start = max(0, prev_chunk[2] - 100)
            prefix = text[context_start:start].strip()
            if prefix:
                chunk_text = f"[Context: {prefix}] {chunk_text}"

        if chunk_index < len(chunks) - 1:
            next_chunk = chunks[chunk_index + 1]
            context_end = min(len(text), next_chunk[1] + 100)
            suffix = text[end:context_end].strip()
            if suffix:
                chunk_text = f"{chunk_text} [Context: {suffix}]"

        return chunk_text
