import os

from langchain_google_genai import ChatGoogleGenerativeAI

from app.constants import GEMINI_CHAT_MODEL

_llm: ChatGoogleGenerativeAI | None = None


def get_gemini_client() -> ChatGoogleGenerativeAI:
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(
            model=GEMINI_CHAT_MODEL,
            temperature=0.1,
            max_output_tokens=1024,
            google_api_key=os.environ["GEMINI_API_KEY"],
        )
    return _llm
