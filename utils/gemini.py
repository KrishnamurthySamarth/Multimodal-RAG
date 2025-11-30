from __future__ import annotations
import logging
from google.genai import Client
from google.genai import types

logger = logging.getLogger(__name__)


class GeminiClient:
    """Client for interacting with Google Gemini API."""

    def __init__(self, api_key: str, model: str = "gemini-1.5-flash", temperature: float = 0):
        """
        Initialize Gemini client.

        Args:
            api_key: Google API key for Gemini
            model: Gemini model name
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative)
        """
        if not api_key:
            raise ValueError("GEMINI_API_KEY must be set in environment or config")

        self.client = Client(api_key=api_key)
        self.model_name = model
        self.temperature = temperature


    def generate_answer(self, query: str, context: str) -> str:
        """
        Generate answer to query based on knowledge graph context.

        Args:
            query: User's query
            context: Formatted knowledge graph context

        Returns:
            Generated answer string
        """
        prompt = f"""You are an AI assistant answering questions based on a knowledge graph.

Query: {query}

{context}

Instructions:
- Provide a detailed answer to the query based on the knowledge graph evidence above
- Structure your response clearly with bullet points or sections as appropriate
- Include supporting details and cite specific entities where relevant
- If the evidence doesn't fully answer the query, acknowledge what you can and cannot determine from the graph
- Be comprehensive but accurate - only use information present in the provided evidence
"""

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    max_output_tokens=2000,
                )
            )

            answer = response.text.strip()
            logger.info(f"Generated answer: {answer[:100]}...")
            return answer

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"I encountered an error while generating an answer: {str(e)}"
