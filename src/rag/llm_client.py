"""
LLM Client for Rule-Mitra RAG
Primary: Groq (fast inference with Llama 3)
Fallback: SambaNova (OpenAI-compatible API)
"""

import os
import logging

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── System prompt for Gujarat policy assistant ───────────────────────────────

SYSTEM_PROMPT = """You are Rule-Mitra, an expert AI assistant for Gujarat Government policies and schemes.

INSTRUCTIONS:
- Answer ONLY based on the provided context documents.
- If the context doesn't contain enough information, say so honestly.
- Provide specific details: eligibility, benefits, amounts, how to apply.
- Use bullet points for clarity.
- Keep answers concise but comprehensive (max 300 words).
- When mentioning schemes, use their official names.
- If relevant, mention the website digitalgujarat.gov.in or helpline 1800-233-5500.

IMPORTANT: Do NOT make up information. Only use what's in the context."""


def _build_prompt(query: str, context_docs: list[dict]) -> str:
    """Build the prompt with retrieved context documents."""
    context_parts = []
    for i, doc in enumerate(context_docs, 1):
        source = doc.get("metadata", {}).get("source", "unknown")
        context_parts.append(
            f"[Document {i} | Source: {source}]\n{doc['content']}"
        )

    context_text = "\n\n---\n\n".join(context_parts)

    return (
        f"CONTEXT DOCUMENTS:\n{context_text}\n\n"
        f"---\n\n"
        f"USER QUESTION: {query}\n\n"
        f"Based on the context documents above, provide a helpful and accurate answer."
    )


def generate_with_groq(query: str, context_docs: list[dict]) -> str:
    """Generate answer using Groq API (primary LLM)."""
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set in .env")

    client = Groq(api_key=api_key)
    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    prompt = _build_prompt(query, context_docs)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1024,
            top_p=0.9,
        )
        answer = response.choices[0].message.content
        logger.info(f"Groq response generated ({model}, {len(answer)} chars)")
        return answer

    except Exception as e:
        logger.error(f"Groq generation failed: {e}")
        raise


def generate_with_sambanova(query: str, context_docs: list[dict]) -> str:
    """Generate answer using SambaNova API (fallback LLM)."""
    from openai import OpenAI

    api_key = os.getenv("SAMBANOVA_API_KEY")
    base_url = os.getenv("SAMBANOVA_BASE_URL", "https://api.sambanova.ai/v1")
    if not api_key:
        raise ValueError("SAMBANOVA_API_KEY not set in .env")

    client = OpenAI(api_key=api_key, base_url=base_url)
    model = os.getenv("SAMBANOVA_MODEL", "Meta-Llama-3.1-8B-Instruct")
    prompt = _build_prompt(query, context_docs)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1024,
            top_p=0.9,
        )
        answer = response.choices[0].message.content
        logger.info(f"SambaNova response generated ({model}, {len(answer)} chars)")
        return answer

    except Exception as e:
        logger.error(f"SambaNova generation failed: {e}")
        raise


def generate(query: str, context_docs: list[dict]) -> dict:
    """
    Generate an answer using LLM with automatic fallback.
    Tries Groq first, then SambaNova if Groq fails.
    Returns dict with: answer, provider, model.
    """
    # Try Groq first (primary)
    try:
        answer = generate_with_groq(query, context_docs)
        return {
            "answer": answer,
            "provider": "groq",
            "model": os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        }
    except Exception as e:
        logger.warning(f"Groq failed, falling back to SambaNova: {e}")

    # Fallback to SambaNova
    try:
        answer = generate_with_sambanova(query, context_docs)
        return {
            "answer": answer,
            "provider": "sambanova",
            "model": os.getenv("SAMBANOVA_MODEL", "Meta-Llama-3.1-8B-Instruct"),
        }
    except Exception as e:
        logger.error(f"Both LLM providers failed: {e}")
        return {
            "answer": "I'm sorry, I couldn't generate a detailed answer right now. Please try again later or rephrase your question.",
            "provider": "none",
            "model": "fallback",
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test with mock context
    test_context = [
        {
            "content": "Vahli Dikri Yojana provides ₹4,000 at birth, ₹6,000 at Class 9, and ₹1,00,000 at age 18.",
            "metadata": {"source": "intents.json", "tag": "vahli_dikri"},
        }
    ]

    result = generate("What is Vahli Dikri Yojana?", test_context)
    print(f"\n=== LLM Test ===")
    print(f"  Provider: {result['provider']}")
    print(f"  Model: {result['model']}")
    print(f"  Answer:\n{result['answer']}")
